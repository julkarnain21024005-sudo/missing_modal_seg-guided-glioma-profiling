"""
═══════════════════════════════════════════════════════════════════════════════
run_ablation.py — the whole grid, resumable, one stage at a time
═══════════════════════════════════════════════════════════════════════════════

    fine-tuning fraction  x  {0%, 10%, 30%, 50%, 100%}
    MCFL                  x  {off, on}
    repeats               (support resampling, small fractions only)

Every stage writes its artefact and is skipped if that artefact exists, so a
12-hour Kaggle session that dies mid-sweep resumes where it stopped. Run order:

    python run_ablation.py --stage split
    python run_ablation.py --stage run --fractions 0 0.10
    python run_ablation.py --stage run --fractions 0.30 0.50
    python run_ablation.py --stage run --fractions 1.00
    python run_ablation.py --stage segeval        # optional
    python run_ablation.py --stage report
    python run_ablation.py --stage robustness     # optional, see below
    python run_ablation.py --stage report         # re-run: picks up the
                                                   # extra seeds automatically

`--stage all` does the split/run/segeval/report sequence in one process if
you have the budget. `robustness` is never part of `all` — see its own
docstring on stage_robustness for why it is meant to be a deliberate,
separate call once the base results are in.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc
import json
import shutil
import argparse

import numpy as np
import pandas as pd
import torch

import ab_config as C
from ab_common import (build_split, load_labels, build_cache, load_cache,
                       cache_drift, paired_mean15_delta, paired_pooled_delta,
                       calibration_summary, fast_auc, holm, confound_audit,
                       free, log, COMBO_KEYS, load_oof_csvs)
from ab_finetune import finetune, load_finetuned, val_dice
from ab_radiomics import run_cv, summarize
from mmtseg_multitask_heads import load_backbone, usable_tasks

MAIN_LOG = os.path.join(C.LOG_DIR, "ablation.log")


# ═════════════════════════════════════════════════════════════════════════════
# JOB PLANNING
# ═════════════════════════════════════════════════════════════════════════════
def job_tag(frac, repeat, fold=None):
    base = "f000" if frac == 0 else f"f{int(round(frac*100)):03d}"
    tag = f"{base}_r{repeat}"
    return tag if fold is None else f"{tag}_k{fold}"


def plan_jobs(split, fractions=None):
    """One job == one backbone == one feature cache == len(MCFL) CV runs."""
    fractions = fractions if fractions is not None else C.FRACTIONS
    jobs = []
    for frac in fractions:
        if frac == 0:
            jobs.append({"frac": 0.0, "repeat": 0, "fold": None,
                         "tag": job_tag(0.0, 0), "zeroshot": True})
            continue
        n_rep = C.FT_REPEATS.get(frac, 1)
        folds = ([None] if C.ADAPT_POLICY != "fold_nested"
                 else list(range(1, len(split["folds"]) + 1)))
        for rep in range(n_rep):
            for fold in folds:
                jobs.append({"frac": float(frac), "repeat": rep, "fold": fold,
                             "tag": job_tag(frac, rep, fold),
                             "zeroshot": False})
    return jobs


def support_for(job, split, rng):
    """Which patients this job fine-tunes on, and which it validates on.

    disjoint      support ⊂ adaptation pool; the classification cohort is
                  never touched. ft-val is a fixed slice of the pool.
    transductive  support ⊂ classification cohort. Disclosed, not defended.
    fold_nested   support ⊂ this fold's TRAINING patients only, so the fold's
                  validation patients are unseen by the backbone as well as by
                  the head.
    """
    if C.ADAPT_POLICY == "fold_nested":
        f = split["folds"][job["fold"] - 1]
        pool = list(f["train"])
        rng.shuffle(pool)
        n_val = min(C.FT_VAL_N, max(1, len(pool) // 10))
        val_ids = sorted(pool[:n_val])
        train_pool = sorted(pool[n_val:])
    else:
        train_pool = list(split["ft_train_pool_ids"])
        val_ids = list(split["ft_val_ids"])

    n_take = (len(train_pool) if job["frac"] >= 0.999
              else max(1, int(round(len(train_pool) * job["frac"]))))
    support = (sorted(train_pool) if job["frac"] >= 0.999
               else sorted(rng.choice(train_pool, n_take,
                                      replace=False).tolist()))
    assert not (set(support) & set(val_ids)), "support/ft-val overlap"
    if C.ADAPT_POLICY == "disjoint":
        assert not (set(support) & set(split["cls_ids"])), (
            "LEAKAGE GUARD FAILED: a fine-tuning patient is also in the "
            "classification cohort under ADAPT_POLICY='disjoint'.")
    if C.ADAPT_POLICY == "fold_nested":
        vset = set(split["folds"][job["fold"] - 1]["val"])
        assert not (set(support) & vset), (
            "LEAKAGE GUARD FAILED: fine-tuning patient in this fold's "
            "validation set.")
    return support, val_ids


# ═════════════════════════════════════════════════════════════════════════════
# STAGE: RUN (finetune → cache → CV)
# ═════════════════════════════════════════════════════════════════════════════
def stage_run(split, fractions=None):
    labels = load_labels()
    labels_cls = labels[labels.patient_id.isin(split["cls_ids"])]
    labels_cls = labels_cls.set_index("patient_id").loc[
        split["cls_ids"]].reset_index()
    ids = split["cls_ids"]
    tasks_cfg = usable_tasks(labels_cls)
    assert tasks_cfg, "no viable task on the classification cohort"

    jobs = plan_jobs(split, fractions)
    zs_cache = os.path.join(C.CACHE_ROOT, job_tag(0.0, 0))

    for job in jobs:
        tag = job["tag"]
        log("\n" + "=" * 78, MAIN_LOG)
        log(f"  JOB {tag}   fraction={job['frac']:.2f}  repeat={job['repeat']}"
            f"  fold={job['fold']}", MAIN_LOG)
        log("=" * 78, MAIN_LOG)

        # ── 1. backbone ──────────────────────────────────────────────────
        if job["zeroshot"]:
            ckpt = None
            ft_meta = {"best_val_dice": float("nan"),
                       "pre_val_dice": float("nan"), "n_support": 0}
        else:
            ckpt = os.path.join(C.CKPT_DIR, f"{tag}.pt")
            rng = np.random.default_rng(
                C.SEED + 1000 * job["repeat"] + int(job["frac"] * 100)
                + 7 * (job["fold"] or 0))
            support, val_ids = support_for(job, split, rng)
            log(f"  support n={len(support)}  ft-val n={len(val_ids)}",
                MAIN_LOG)
            ft_meta = finetune(support, val_ids, ckpt,
                               seed=C.SEED + 13 * job["repeat"],
                               log_path=MAIN_LOG)

        # ── 2. feature cache ─────────────────────────────────────────────
        cache_dir = os.path.join(C.CACHE_ROOT, tag)
        # the cache always covers the whole classification cohort: even a
        # fold-nested backbone needs features for that fold's TRAINING
        # patients in order to fit the head
        cache_ids = ids
        if not os.path.exists(os.path.join(cache_dir, "meta.json")):
            model = (load_backbone(C.BASE_CKPT) if job["zeroshot"]
                     else load_finetuned(ckpt)[0])
            build_cache(model, cache_ids, cache_dir, res=C.CACHE_RES,
                        verify=(C.VERIFY_FAST_CACHE and job["zeroshot"]))
            del model
            free()

        # ── 3. how far did the features actually move? ───────────────────
        drift_p = os.path.join(C.RESULT_DIR, f"drift_{tag}.json")
        if not job["zeroshot"] and not os.path.exists(drift_p) \
                and os.path.exists(os.path.join(zs_cache, "meta.json")):
            d = cache_drift(zs_cache, cache_dir)
            d["_meta"] = {"tag": tag, "frac": job["frac"],
                          "repeat": job["repeat"],
                          "best_val_dice": ft_meta.get("best_val_dice"),
                          "pre_val_dice": ft_meta.get("pre_val_dice"),
                          "n_support": ft_meta.get("n_support")}
            with open(drift_p, "w") as f:
                json.dump(d, f, indent=2)
            log(f"  feature drift vs zero-shot: "
                + "  ".join(f"{k} cos={v['cosine']:.4f}"
                            for k, v in d.items() if k != "_meta"), MAIN_LOG)
            if d["f_en"]["cosine"] > 0.9999:
                log("  [!] f_en is unchanged to 4 decimal places. With "
                    "USE_MCFL=False this variant cannot differ meaningfully "
                    "from zero-shot — check FT_MODE.", MAIN_LOG)

        # ── 4. CV for each MCFL setting ──────────────────────────────────
        cache = load_cache(cache_dir, cache_ids)
        folds = (split["folds"] if job["fold"] is None
                 else [split["folds"][job["fold"] - 1]])
        for mcfl in C.MCFL_SETTINGS:
            out_p = os.path.join(
                C.RESULT_DIR, f"oof_{tag}_mcfl{int(mcfl)}.csv")
            gate_p = os.path.join(
                C.RESULT_DIR, f"mcflgate_{tag}_mcfl{int(mcfl)}.csv")
            if os.path.exists(out_p):
                log(f"  [skip] {os.path.basename(out_p)} exists", MAIN_LOG)
                continue
            log(f"  CV  MCFL={mcfl}", MAIN_LOG)
            oof, gate_df = run_cv(cache, labels_cls, tasks_cfg, ids, folds,
                                  use_mcfl=mcfl, fraction=job["frac"],
                                  repeat=job["repeat"], seed=C.SEED)
            oof["fold_id"] = job["fold"] if job["fold"] is not None else 0
            oof["tag"] = tag
            oof.to_csv(out_p, index=False)
            if mcfl and not gate_df.empty:
                gate_df["tag"] = tag
                gate_df.to_csv(gate_p, index=False)
            log(f"  → {os.path.basename(out_p)}  ({len(oof)} rows)", MAIN_LOG)
            free()

        del cache
        free()

        # ── 5. reclaim disk ──────────────────────────────────────────────
        if not C.KEEP_CACHES and not job["zeroshot"]:
            shutil.rmtree(cache_dir, ignore_errors=True)
            log(f"  cache removed ({tag}); set KEEP_CACHES=True to retain",
                MAIN_LOG)


# ═════════════════════════════════════════════════════════════════════════════
# STAGE: SEGEVAL  (optional — the cross-task half of the story)
# ═════════════════════════════════════════════════════════════════════════════
def stage_segeval(split):
    """15-subset WT Dice on a held-out query set for every backbone.

    Reporting segmentation and classification gains side by side is what turns
    'we fine-tuned the backbone' into a cross-task claim: does adaptation that
    helps the segmentation task also move molecular discrimination, or do the
    two curves separate?
    """
    out_p = os.path.join(C.RESULT_DIR, "segeval.csv")
    done = (pd.read_csv(out_p) if os.path.exists(out_p)
            else pd.DataFrame(columns=["tag"]))
    rows = done.to_dict("records")
    flags = {"enc": False, "ufe": False, "cmf": False, "dec": False}
    query = split["seg_query_ids"]

    for job in plan_jobs(split):
        tag = job["tag"]
        if tag in set(done.get("tag", [])):
            continue
        ckpt = os.path.join(C.CKPT_DIR, f"{tag}.pt")
        if job["zeroshot"]:
            model = load_backbone(C.BASE_CKPT)
        elif os.path.exists(ckpt):
            model, _ = load_finetuned(ckpt)
        else:
            continue
        mean_d, per = val_dice(model, query, flags, combos=COMBO_KEYS)
        row = {"tag": tag, "frac": job["frac"], "repeat": job["repeat"],
               "mean15_dice": mean_d, "n_query": len(query)}
        row.update({f"dice_{k}": v for k, v in per.items()})
        rows.append(row)
        log(f"  {tag}: MEAN15 WT Dice = {mean_d*100:.2f}% "
            f"on {len(query)} held-out patients", MAIN_LOG)
        pd.DataFrame(rows).to_csv(out_p, index=False)
        del model
        free()
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# STAGE: ROBUSTNESS  (repeated head-training seeds at a fixed, cached backbone)
# ═════════════════════════════════════════════════════════════════════════════
# Guaranteed above any repeat index plan_jobs()/FT_REPEATS ever assigns (those
# top out in the single digits), so a robustness run can never collide with —
# or silently duplicate — the tag's own original result. Both end up in the
# same pooled analysis as independent draws once stage_report globs every
# oof_*.csv; no other code needs to know this stage exists.
_ROBUSTNESS_REPEAT_BASE = 1000


def stage_robustness(split):
    """Re-run the classification CV several times at a FIXED, already-cached
    backbone, varying only the head's own training seed (init, minibatch
    order, and the inner threshold-fitting split all derive from it).

    Cheap by design: the feature cache for a given backbone tag depends only
    on the backbone, not on how the classification head is trained on top of
    it, so this reuses whatever cache is already on disk (or rebuilds it once
    from the matching checkpoint — checkpoints are never deleted) rather than
    repeating fine-tuning or feature extraction. This is where statistical
    power should be bought once the fraction sweep has told you which
    backbone(s) are worth a closer look: ROBUSTNESS_TAGS defaults to just the
    zero-shot backbone, which doubles as the cleanest anchor (no fine-tuning
    seed variance mixed into the question of whether MCFL itself helps).

    Run this AFTER `--stage run` has produced each tag's own result — that
    original run counts as one more seed for free and is never re-run here.
    """
    labels = load_labels()
    labels_cls = labels[labels.patient_id.isin(split["cls_ids"])]
    labels_cls = labels_cls.set_index("patient_id").loc[
        split["cls_ids"]].reset_index()
    ids = split["cls_ids"]
    tasks_cfg = usable_tasks(labels_cls)
    assert tasks_cfg, "no viable task on the classification cohort"

    jobs_by_tag = {j["tag"]: j for j in plan_jobs(split)}
    assert C.SEED not in C.ROBUSTNESS_HEAD_SEEDS, (
        f"ROBUSTNESS_HEAD_SEEDS contains C.SEED ({C.SEED}) — run_cv derives "
        f"its head-training init, minibatch order, and inner threshold "
        f"split purely from `seed` given identical cache/folds/tasks_cfg, "
        f"so this entry would reproduce a tag's own original run bit-for-"
        f"bit instead of contributing a new independent draw.")

    for tag in C.ROBUSTNESS_TAGS:
        job = jobs_by_tag.get(tag)
        assert job is not None, (
            f"'{tag}' in ROBUSTNESS_TAGS is not a tag plan_jobs() would ever "
            f"produce under the current FRACTIONS/FT_REPEATS — check for a "
            f"typo or a stale config.")

        log("\n" + "=" * 78, MAIN_LOG)
        log(f"  ROBUSTNESS  tag={tag}  fraction={job['frac']:.2f}  "
            f"{len(C.ROBUSTNESS_HEAD_SEEDS)} head-seeds x "
            f"{len(C.MCFL_SETTINGS)} MCFL settings", MAIN_LOG)
        log("=" * 78, MAIN_LOG)

        cache_dir = os.path.join(C.CACHE_ROOT, tag)
        if not os.path.exists(os.path.join(cache_dir, "meta.json")):
            ckpt = os.path.join(C.CKPT_DIR, f"{tag}.pt")
            assert job["zeroshot"] or os.path.exists(ckpt), (
                f"No cache and no checkpoint for '{tag}' — run `--stage "
                f"run` for this fraction first.")
            log(f"  rebuilding cache for {tag} (KEEP_CACHES=False deleted "
                f"it after the base run finished)", MAIN_LOG)
            model = (load_backbone(C.BASE_CKPT) if job["zeroshot"]
                     else load_finetuned(ckpt)[0])
            build_cache(model, ids, cache_dir, res=C.CACHE_RES)
            del model
            free()

        cache = load_cache(cache_dir, ids)
        folds = (split["folds"] if job["fold"] is None
                 else [split["folds"][job["fold"] - 1]])

        for i, seed_val in enumerate(C.ROBUSTNESS_HEAD_SEEDS):
            rep = _ROBUSTNESS_REPEAT_BASE + i
            for mcfl in C.MCFL_SETTINGS:
                out_p = os.path.join(
                    C.RESULT_DIR, f"oof_{tag}_hs{i}_mcfl{int(mcfl)}.csv")
                gate_p = os.path.join(
                    C.RESULT_DIR, f"mcflgate_{tag}_hs{i}_mcfl{int(mcfl)}.csv")
                if os.path.exists(out_p):
                    log(f"  [skip] {os.path.basename(out_p)} exists",
                        MAIN_LOG)
                    continue
                log(f"  head-seed {i} (torch seed={seed_val})  MCFL={mcfl}",
                    MAIN_LOG)
                oof, gate_df = run_cv(cache, labels_cls, tasks_cfg, ids,
                                      folds, use_mcfl=mcfl,
                                      fraction=job["frac"], repeat=rep,
                                      seed=seed_val)
                oof["fold_id"] = job["fold"] if job["fold"] is not None else 0
                oof["tag"] = tag
                oof.to_csv(out_p, index=False)
                if mcfl and not gate_df.empty:
                    gate_df["tag"] = tag
                    gate_df.to_csv(gate_p, index=False)
                log(f"  → {os.path.basename(out_p)}  ({len(oof)} rows)",
                    MAIN_LOG)
                free()

        del cache
        free()
        if not C.KEEP_CACHES and not job["zeroshot"]:
            shutil.rmtree(cache_dir, ignore_errors=True)
            log(f"  cache removed ({tag}); set KEEP_CACHES=True to retain",
                MAIN_LOG)


# ═════════════════════════════════════════════════════════════════════════════
# STAGE: REPORT
# ═════════════════════════════════════════════════════════════════════════════
def _load_oof():
    """oof_*.csv → one dtype-repaired DataFrame. See ab_common.normalize_oof
    for why a bare pd.read_csv on these files silently corrupts the "combo"
    column (leading zeros parsed away as an integer) and produces empty
    tables with no error — that bug previously broke this exact stage."""
    return load_oof_csvs(C.RESULT_DIR)


def _load_gate_diagnostics():
    """mcflgate_*.csv → one frame, one row per (backbone, fold). Written only
    for MCFL=on variants (see stage_run) — empty when nothing has an MCFL=on
    run yet."""
    frames = []
    for fn in sorted(os.listdir(C.RESULT_DIR)):
        if fn.startswith("mcflgate_") and fn.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(C.RESULT_DIR, fn)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def stage_report(split):
    labels = load_labels()
    labels_cls = labels[labels.patient_id.isin(split["cls_ids"])]
    tasks_cfg = usable_tasks(labels_cls)
    oof = _load_oof()
    outer = oof[oof.split == "outer"]

    # ── per-variant metric tables (saved in full, printed for anchors) ────
    per_variant = []
    for (frac, mcfl), grp in oof.groupby(["fraction", "mcfl"]):
        show = (frac == 0.0)
        d = summarize(grp, tasks_cfg,
                      title=f"fraction={frac:.0%}  MCFL={'on' if mcfl else 'off'}",
                      print_table=show)
        d["fraction"], d["mcfl"] = frac, mcfl
        per_variant.append(d)
    per_variant = pd.concat(per_variant, ignore_index=True)
    per_variant.to_csv(os.path.join(C.RESULT_DIR, "per_combo_all.csv"),
                       index=False)

    # ── headline: fraction sweep, per task, per MCFL setting ─────────────
    print("\n" + "=" * 100)
    print("  FRACTION SWEEP — MEAN15 AUC, paired against the 0% (zero-shot) "
          "backbone")
    print("=" * 100)
    summary, pvals, keys = [], [], []
    for task in tasks_cfg:
        for mcfl in sorted(outer.mcfl.unique()):
            base_mask = (outer.fraction == 0.0) & (outer.mcfl == mcfl) & \
                        (outer.split == "outer")
            for frac in sorted(outer.fraction.unique()):
                mask = (outer.fraction == frac) & (outer.mcfl == mcfl) & \
                       (outer.split == "outer")
                sub = per_variant[(per_variant.task == task) &
                                  (per_variant.fraction == frac) &
                                  (per_variant.mcfl == mcfl)]
                if sub.empty:
                    continue
                row = {"task": task, "mcfl": bool(mcfl), "fraction": frac,
                       "n_repeats": int(outer[mask].repeat.nunique()),
                       "mean15_auc": sub.auc.mean(),
                       "mean15_bacc": sub.bacc.mean(),
                       "mean15_sens": sub.sens.mean(),
                       "mean15_spec": sub.spec.mean(),
                       "auc_with_t1ce": sub[sub.has_t1ce].auc.mean(),
                       "auc_without_t1ce": sub[~sub.has_t1ce].auc.mean()}
                if frac > 0:
                    st = paired_mean15_delta(outer, task, mask, base_mask)
                    row.update({"delta_vs_0": st.get("delta"),
                                "delta_lo": st.get("lo"),
                                "delta_hi": st.get("hi"),
                                "p_raw": st.get("p")})
                    pvals.append(st.get("p", np.nan))
                    keys.append((task, bool(mcfl), frac))
                summary.append(row)

    summary = pd.DataFrame(summary)
    if pvals:
        adj = holm(pvals)
        amap = {k: a for k, a in zip(keys, adj)}
        summary["p_holm"] = [
            amap.get((r.task, r.mcfl, r.fraction), np.nan)
            for r in summary.itertuples()]
    summary.to_csv(os.path.join(C.RESULT_DIR, "fraction_summary.csv"),
                   index=False)

    for task in tasks_cfg:
        for mcfl in sorted(summary.mcfl.unique()):
            s = summary[(summary.task == task) & (summary.mcfl == mcfl)]
            if s.empty:
                continue
            print(f"\n  {task.upper()}   MCFL={'on' if mcfl else 'off'}")
            print(f"  {'frac':<8}{'rep':>4}{'MEAN15 AUC':>12}{'bAcc':>8}"
                  f"{'Sens':>8}{'Spec':>8}{'+T1ce':>8}{'-T1ce':>8}"
                  f"{'Δ vs 0%':>10}{'95% CI':>18}{'p(Holm)':>10}")
            print("  " + "-" * 100)
            for _, r in s.sort_values("fraction").iterrows():
                if r.fraction == 0:
                    dcol, cicol, pcol = "  (anchor)", "", ""
                else:
                    dcol = f"{r['delta_vs_0']:+.4f}"
                    cicol = (f"[{r['delta_lo']:+.4f},{r['delta_hi']:+.4f}]"
                             if pd.notna(r.get("delta_lo")) else "[ --, -- ]")
                    pcol = (f"{r['p_holm']:.3f}"
                            if pd.notna(r.get("p_holm")) else "--")
                print(f"  {r.fraction:<8.0%}{int(r.n_repeats):>4}"
                      f"{r.mean15_auc:>12.4f}{r.mean15_bacc*100:>7.1f}%"
                      f"{r.mean15_sens*100:>7.1f}%{r.mean15_spec*100:>7.1f}%"
                      f"{r.auc_with_t1ce:>8.3f}{r.auc_without_t1ce:>8.3f}"
                      f"{dcol:>10}{cicol:>18}{pcol:>10}")

    # ── PRIMARY ENDPOINT: pooled across tasks, MCFL on vs off ──────────────
    # Pre-specified, ONE test per fraction (not tasks x fractions = 15 the
    # way the per-cell table below runs it). fraction=0% is the LEAST
    # CONFOUNDED comparison -- no backbone fine-tuning choice enters it at
    # all -- and should be read as the headline result; the other fractions
    # are secondary context, not additional independent evidence for the
    # same claim.
    tasks_primary = [t for t in C.PRIMARY_ENDPOINT_TASKS if t in tasks_cfg]
    print("\n" + "=" * 100)
    print("  PRIMARY ENDPOINT — MCFL on vs off, pooled across "
          f"{', '.join(tasks_primary)}, one test per fraction")
    print("=" * 100)
    print("  fraction=0% (zero-shot backbone) is the pre-specified primary")
    print("  comparison -- no backbone fine-tuning choice enters it. The")
    print("  other fractions are reported for completeness, not as")
    print("  additional independent evidence for the same claim.")
    prows = []
    for frac in sorted(outer.fraction.unique()):
        on = (outer.fraction == frac) & (outer.mcfl == True)    # noqa: E712
        off = (outer.fraction == frac) & (outer.mcfl == False)  # noqa: E712
        st = paired_pooled_delta(outer, tasks_primary, on, off)
        if not st:
            continue
        prows.append({"fraction": frac, "pooled_delta": st["pooled_delta"],
                      "lo": st["lo"], "hi": st["hi"], "p": st["p"],
                      **{f"delta_{t}": d
                         for t, d in st["per_task_delta"].items()}})
    pdf = pd.DataFrame(prows)
    if not pdf.empty:
        pdf["p_holm"] = holm(pdf["p"].values)
        pdf.to_csv(os.path.join(C.RESULT_DIR, "primary_endpoint.csv"),
                   index=False)
        print(f"\n  {'fraction':<10}{'pooled Δ(on-off)':>18}{'95% CI':>20}"
              f"{'p(Holm)':>10}")
        print("  " + "-" * 58)
        for _, r in pdf.sort_values("fraction").iterrows():
            tag = "  <-- PRIMARY" if r.fraction == 0.0 else ""
            print(f"  {r.fraction:<10.0%}{r.pooled_delta:>+18.4f}"
                  f"{f'[{r.lo:+.4f},{r.hi:+.4f}]':>20}{r.p_holm:>10.3f}{tag}")

    # ── PER-TASK PRIMARY: same fraction=0% comparison, NOT pooled ──────────
    # Co-primary with the pooled test above, not a subset of the 15-cell
    # exploratory table below. Pooling across tasks assumes a roughly
    # common-direction effect; it is the wrong summary once tasks are
    # allowed to diverge (which per-task mixing in RadiomicsHead exists
    # specifically to permit), and a real per-task split of the same
    # magnitude in opposite directions is exactly what pooling would hide.
    # Holm here corrects across only these tasks (typically 3), not folded
    # into the 15 fraction x task cells below -- that correction is
    # appropriate for the fraction sweep's breadth, not for this one
    # pre-specified fraction. Reruns `--stage robustness` seeds land here
    # automatically the same way they do everywhere else in this file.
    on0 = (outer.fraction == 0.0) & (outer.mcfl == True)     # noqa: E712
    off0 = (outer.fraction == 0.0) & (outer.mcfl == False)   # noqa: E712
    print("\n" + "=" * 100)
    print("  PER-TASK PRIMARY — MCFL on vs off, fraction=0% only, "
          f"Holm x {len(tasks_primary)} (tasks only, not fractions)")
    print("=" * 100)
    trows = []
    for task in tasks_primary:
        st = paired_mean15_delta(outer, task, on0, off0)
        if not st:
            continue
        trows.append({"task": task, "mean15_on": st["mean15_a"],
                      "mean15_off": st["mean15_b"], "delta": st["delta"],
                      "lo": st["lo"], "hi": st["hi"], "p": st["p"],
                      "n": st["n"]})
    tdf = pd.DataFrame(trows)
    if not tdf.empty:
        tdf["p_holm"] = holm(tdf["p"].values)
        tdf.to_csv(os.path.join(C.RESULT_DIR, "per_task_primary.csv"),
                   index=False)
        header_p = f"p(Holm x{len(tasks_primary)})"
        print(f"\n  {'task':<8}{'n':>5}{'MCFL on':>10}{'MCFL off':>10}"
              f"{'Δ(on-off)':>12}{'95% CI':>20}{header_p:>12}")
        print("  " + "-" * 78)
        for _, r in tdf.sort_values("task").iterrows():
            flag = " *" if r.p_holm < 0.05 else ""
            print(f"  {r.task:<8}{int(r.n):>5}{r.mean15_on:>10.4f}"
                  f"{r.mean15_off:>10.4f}{r.delta:>+12.4f}"
                  f"{f'[{r.lo:+.4f},{r.hi:+.4f}]':>20}{r.p_holm:>12.3f}{flag}")
        print("\n  This is the table to read per task, not the 'SECONDARY")
        print("  (exploratory)' one further below -- that one corrects across")
        print("  all 5 fractions too, which is the right thing to do for a")
        print("  sweep but needlessly conservative for a single pre-specified")
        print("  comparison. If a task's CI is still wide here, `--stage")
        print("  robustness` adds seeds and lands in this exact table on the")
        print("  next `--stage report`, no other command needed.")

    # ── SECONDARY: missing-modality subgroup, at the primary backbone ──────
    # This is the actual novel claim (cross-task fusion under missing
    # modality) tested directly, rather than read off the "without T1ce"
    # column of the per-cell table by eye.
    print("\n" + "=" * 100)
    print("  SECONDARY — does MCFL's effect concentrate where T1ce is "
          "absent? (fraction=0%)")
    print("=" * 100)
    srows = []
    for label, cmask in [("T1ce present (8 subsets)",
                          outer["has_t1ce"].values),
                         ("T1ce absent (7 subsets)",
                          ~outer["has_t1ce"].values)]:
        st = paired_pooled_delta(outer, tasks_primary, on0, off0,
                                 combo_mask=cmask)
        if not st:
            continue
        srows.append({"subgroup": label, "pooled_delta": st["pooled_delta"],
                      "lo": st["lo"], "hi": st["hi"], "p": st["p"]})
    sdf = pd.DataFrame(srows)
    if not sdf.empty:
        sdf.to_csv(
            os.path.join(C.RESULT_DIR, "missing_modality_subgroup.csv"),
            index=False)
        for _, r in sdf.iterrows():
            print(f"    {r.subgroup:<28} Δ(on-off)={r.pooled_delta:+.4f}  "
                  f"95% CI=[{r.lo:+.4f},{r.hi:+.4f}]  p={r.p:.4f}")
        print("\n    (2 pre-specified subgroups; read alongside CI width,")
        print("    not as a standalone significance claim on its own.)")

    # ── Calibration: MCFL on vs off, per task, at the primary backbone ─────
    print("\n" + "=" * 100)
    print("  CALIBRATION — Brier / ECE, MCFL on vs off (fraction=0%)")
    print("=" * 100)
    crows = []
    for task in tasks_primary:
        for label, mask in [("off", off0), ("on", on0)]:
            cal = calibration_summary(outer, task, mask,
                                      n_bins=C.CALIBRATION_N_BINS)
            if not cal:
                continue
            crows.append({"task": task, "mcfl": label, **cal})
    cdf = pd.DataFrame(crows)
    if not cdf.empty:
        cdf.to_csv(os.path.join(C.RESULT_DIR, "calibration.csv"),
                  index=False)
        print(f"  {'task':<8}{'mcfl':>6}{'n':>6}{'Brier':>9}{'ECE':>9}"
              f"{'ECE 95% CI':>20}")
        print("  " + "-" * 58)
        for _, r in cdf.sort_values(["task", "mcfl"]).iterrows():
            print(f"  {r.task:<8}{r.mcfl:>6}{int(r.n):>6}{r.brier:>9.4f}"
                  f"{r.ece:>9.4f}"
                  f"{f'[{r.ece_lo:.4f},{r.ece_hi:.4f}]':>20}")
        print("\n  Lower is better for both. AUC alone does not say whether")
        print("  a stated probability is trustworthy -- a clinical-decision")
        print("  -support claim needs this reported alongside it.")

    # ── SECONDARY (exploratory): per-task, per-fraction breakdown ──────────
    # 15 simultaneous cells (tasks x fractions), Holm-corrected across all of
    # them. Legitimate as exploratory context for the primary endpoint
    # above, but a claim should never be built by reading the best-looking
    # cell off this table -- that is exactly what Holm here is guarding
    # against, and why the pooled test above exists as its own thing.
    print("\n" + "=" * 100)
    print("  SECONDARY (exploratory) — MCFL on vs off, per task per "
          "fraction, Holm-corrected across all cells")
    print("=" * 100)
    mrows = []
    for task in tasks_cfg:
        for frac in sorted(outer.fraction.unique()):
            on = (outer.fraction == frac) & (outer.mcfl == True)   # noqa: E712
            off = (outer.fraction == frac) & (outer.mcfl == False)  # noqa: E712
            st = paired_mean15_delta(outer, task, on, off)
            if not st:
                continue
            mrows.append({"task": task, "fraction": frac,
                          "mean15_on": st["mean15_a"],
                          "mean15_off": st["mean15_b"], "delta": st["delta"],
                          "lo": st["lo"], "hi": st["hi"], "p": st["p"]})
    mdf = pd.DataFrame(mrows)
    if not mdf.empty:
        mdf["p_holm"] = holm(mdf["p"].values)
        mdf.to_csv(os.path.join(C.RESULT_DIR, "mcfl_ablation.csv"),
                   index=False)
        print(f"  {'task':<8}{'frac':>8}{'MCFL on':>10}{'MCFL off':>10}"
              f"{'Δ(on-off)':>12}{'95% CI':>20}{'p(Holm)':>10}")
        print("  " + "-" * 78)
        for _, r in mdf.iterrows():
            print(f"  {r.task:<8}{r.fraction:>8.0%}{r.mean15_on:>10.4f}"
                  f"{r.mean15_off:>10.4f}{r.delta:>+12.4f}"
                  f"{f'[{r.lo:+.4f},{r.hi:+.4f}]':>20}{r.p_holm:>10.3f}")

    # ── feature drift + segmentation gain, side by side ──────────────────
    drifts = []
    for fn in sorted(os.listdir(C.RESULT_DIR)):
        if fn.startswith("drift_") and fn.endswith(".json"):
            with open(os.path.join(C.RESULT_DIR, fn)) as f:
                d = json.load(f)
            m = d.pop("_meta", {})
            drifts.append({**m, **{f"{k}_cos": v["cosine"] for k, v in d.items()},
                           **{f"{k}_relL2": v["rel_l2"] for k, v in d.items()}})
    if drifts:
        ddf = pd.DataFrame(drifts).sort_values(["frac", "repeat"])
        ddf.to_csv(os.path.join(C.RESULT_DIR, "feature_drift.csv"),
                   index=False)
        print("\n" + "=" * 100)
        print("  FEATURE DRIFT vs ZERO-SHOT  (cosine 1.000 = the fine-tuning "
              "did not move that stream)")
        print("=" * 100)
        print(f"  {'tag':<12}{'frac':>7}{'n_sup':>7}{'valDice pre→best':>20}"
              f"{'f_en cos':>11}{'seg_feat cos':>14}{'seg_pred cos':>14}")
        print("  " + "-" * 86)
        for _, r in ddf.iterrows():
            pre = r.get("pre_val_dice", float("nan"))
            best = r.get("best_val_dice", float("nan"))
            print(f"  {r['tag']:<12}{r['frac']:>7.0%}{int(r['n_support']):>7}"
                  f"{f'{pre*100:.1f}% → {best*100:.1f}%':>20}"
                  f"{r['f_en_cos']:>11.5f}{r['seg_feat_cos']:>14.5f}"
                  f"{r['seg_pred_cos']:>14.5f}")

    seg_p = os.path.join(C.RESULT_DIR, "segeval.csv")
    if os.path.exists(seg_p):
        sdf = pd.read_csv(seg_p).sort_values(["frac", "repeat"])
        print("\n  Held-out 15-subset WT Dice per backbone "
              f"({int(sdf['n_query'].iloc[0])} patients):")
        for _, r in sdf.iterrows():
            print(f"    {r['tag']:<12}{r['frac']:>7.0%}"
                  f"{r['mean15_dice']*100:>10.2f}%")

    # ── MCFL gate diagnostic ─────────────────────────────────────────────
    gate_df = _load_gate_diagnostics()
    if not gate_df.empty:
        g = gate_df.groupby("fraction").agg(
            mean_abs_gate=("mean_abs_gate", "mean"),
            max_abs_gate=("max_abs_gate", "max"),
            frac_open=("frac_open", "mean"),
            n_folds=("fold", "count")).reset_index()
        g.to_csv(os.path.join(C.RESULT_DIR, "mcfl_gate_summary.csv"),
                 index=False)
        print("\n" + "=" * 100)
        print("  MCFL GATE DIAGNOSTIC — did the optimiser actually turn "
              "MCFL on?")
        print("=" * 100)
        print("  Gate starts at 1e-3 (near-zero contribution) and is free "
              "to grow if the training")
        print("  loss rewards using MCFL. This is a direct read on the "
              "module, independent of")
        print("  whatever noise is in the AUC comparison.")
        print(f"\n  {'fraction':<10}{'mean|gate|':>12}{'max|gate|':>12}"
              f"{'frac channels open':>22}{'n folds':>10}")
        print("  " + "-" * 66)
        for _, r in g.sort_values("fraction").iterrows():
            note = ("" if r.mean_abs_gate > 0.01 else
                    "  <-- stayed at ~init; optimiser did not choose to "
                    "use MCFL")
            print(f"  {r.fraction:<10.0%}{r.mean_abs_gate:>12.4f}"
                  f"{r.max_abs_gate:>12.4f}{r.frac_open:>21.1%}"
                  f"{int(r.n_folds):>10}{note}")

    # ── confound audit ───────────────────────────────────────────────────
    if C.RUN_CONFOUND_AUDIT:
        ca = confound_audit(labels_cls, tasks_cfg)
        if not ca.empty:
            ca.to_csv(os.path.join(C.RESULT_DIR, "confound_audit.csv"),
                      index=False)
            print("\n" + "=" * 100)
            print("  CONFOUND AUDIT — scanner/age/sex metadata ONLY, no imaging")
            print("=" * 100)
            for _, r in ca.iterrows():
                flag = ("  <-- non-trivial; part of the imaging AUC may be "
                        "acquisition signature"
                        if r["metadata_only_auc"] == r["metadata_only_auc"]
                        and r["metadata_only_auc"] > 0.65 else "")
                print(f"    {r['task']:<8} n={int(r['n']):>4}   "
                      f"metadata-only AUC = {r['metadata_only_auc']:.3f}{flag}")

    print("\n" + "=" * 100)
    print("  HOW TO READ THIS")
    print("=" * 100)
    print("  The fraction column is a data-efficiency curve for BACKBONE")
    print("  adaptation, not for the classifier: the head always sees the")
    print("  full classification cohort and the same folds. A flat curve with")
    print("  f_en cosine near 1.000 means the chosen FT_MODE never moved the")
    print("  classification stream. A flat curve with real drift is the more")
    print("  interesting result: segmentation-optimised adaptation does not")
    print("  transfer to molecular discrimination, which is itself the")
    print("  cross-task argument this paper is making.")
    print("  Δ intervals are paired patient-level bootstraps that also")
    print("  resample across repeats, so an interval spanning 0 means the")
    print("  fraction is not distinguishable from zero-shot on this cohort.")
    print("  The MCFL gate diagnostic is the tiebreaker for the MCFL-on-vs-")
    print("  off comparison specifically: a gate that stayed near its 1e-3")
    print("  init means the optimiser itself chose not to use MCFL on this")
    print("  data -- a stronger, more direct statement than an AUC delta")
    print("  alone. A gate that opened but AUC still didn't improve means")
    print("  MCFL moved the representation without moving the decision,")
    print("  which is a different and also worth-reporting outcome.")
    print("  The PRIMARY ENDPOINT table (pooled across tasks, one test per")
    print("  fraction) is the headline number -- report that CI and its")
    print("  Holm-adjusted p, not whichever cell of the per-task/per-")
    print("  fraction table looks best. That table, and the missing-")
    print("  modality subgroup below it, are pre-specified secondary /")
    print("  exploratory context, not additional independent confirmations")
    print("  of the same claim.")
    print(f"\n  Artefacts → {C.RESULT_DIR}/")
    return summary


# ═════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["split", "run", "segeval", "robustness",
                            "report", "all"])
    ap.add_argument("--fractions", nargs="*", type=float, default=None,
                    help="subset of FRACTIONS to process in this session")
    ap.add_argument("--rebuild-split", action="store_true")
    args = ap.parse_args()

    print("=" * 78)
    print(f"  MMTSeg fine-tuning x MCFL ablation")
    print(f"  policy={C.ADAPT_POLICY}  FT_MODE={C.FT_MODE}  "
          f"budget={C.FT_BUDGET_MODE}  device="
          f"{'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("=" * 78)

    split = build_split(force=args.rebuild_split)
    if args.stage == "split":
        return
    if args.stage in ("run", "all"):
        stage_run(split, args.fractions)
    if args.stage in ("segeval", "all"):
        stage_segeval(split)
    # "robustness" is deliberately NOT part of "all": it is meant to be run
    # once the fraction sweep has told you which backbone(s) are worth the
    # extra seeds, and its cost (len(ROBUSTNESS_HEAD_SEEDS) x len(MCFL_
    # SETTINGS) extra CV passes per tag) is easy to underestimate if it
    # fires silently inside a monolithic run.
    if args.stage == "robustness":
        stage_robustness(split)
    if args.stage in ("report", "all"):
        stage_report(split)


if __name__ == "__main__":
    main()
