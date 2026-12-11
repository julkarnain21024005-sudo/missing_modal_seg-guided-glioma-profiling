"""
═══════════════════════════════════════════════════════════════════════════════
ab_radiomics.py — three-task CV on cached features from ONE backbone
═══════════════════════════════════════════════════════════════════════════════

The head, MCFL block, gate, logit-adjusted loss and training schedule are
IMPORTED from rsmtmamba_radiomics.py rather than reimplemented, so a change
in the architecture cannot silently diverge between the ablation and the
model you plan to publish. Three things differ from
rsmtmamba_radiomics.run_cv():

  * folds come from the frozen split JSON instead of being re-derived, so
    every fraction and every MCFL setting is scored on identical patients in
    identical folds. That is what licenses the paired statistics.

  * each out-of-fold row is tagged with (fraction, repeat, mcfl) so the
    aggregation stage can pivot across variants.

  * run_cv returns (oof_df, gate_df): gate_df has one row per fold with the
    trained MCFL gate's mean/max magnitude and the fraction of channels the
    optimiser actually opened — the direct diagnostic for whether MCFL got
    used at all, independent of whatever the AUC numbers show.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

import ab_config as C
from ab_common import (free, full_metrics, fit_thr, boot_auc_ci_multi,
                       make_strata, COMBO_KEYS, normalize_oof)
from mmtseg_multitask_heads import ALL_COMBOS, MODALITY_NAMES, device

try:
    from rsmtmamba_radiomics import (RadiomicsHead, logit_adjustment,
                                     masked_la_ce, build_param_groups)
except ImportError as exc:                                   # pragma: no cover
    raise ImportError(
        "ab_radiomics needs rsmtmamba_radiomics.py on the import path — it "
        "supplies RadiomicsHead / MCFL / the logit-adjusted loss. Write that "
        "file first (it is unchanged by this ablation).") from exc


def gather(arr, idx, ck):
    """(B, ...) slice out of the memmapped fp16 cache for per-sample subsets."""
    return torch.from_numpy(
        np.stack([arr[i, k] for i, k in zip(idx, ck)], 0).astype(np.float32)
    ).to(device)


def run_cv(cache, labels_cls, tasks_cfg, ids, folds, use_mcfl,
           fraction, repeat, seed=C.SEED, verbose=True):
    """Pooled out-of-fold predictions for one (backbone, MCFL) variant."""
    pid_pos = {p: i for i, p in enumerate(ids)}
    strata = make_strata(labels_cls, tasks_cfg)
    y = {t: labels_cls[c["col"]].values.astype(np.int64)
         for t, c in tasks_cfg.items()}
    ids_arr = np.array(ids)

    oof = []
    gate_records = []
    for fold, f in enumerate(folds, 1):
        tr_all = np.array([pid_pos[p] for p in f["train"]])
        va = np.array([pid_pos[p] for p in f["val"]])
        assert not set(tr_all) & set(va), "train/val overlap in stored fold"

        # inner split of the TRAINING fold, used ONLY to fit operating points.
        # A threshold chosen on the evaluation fold is a fitted parameter and
        # biases every metric derived from it.
        inner_strat = strata[tr_all]
        try:
            tr, inner_val = train_test_split(
                tr_all, test_size=C.INNER_VAL, stratify=inner_strat,
                random_state=seed + fold)
        except ValueError:
            tr, inner_val = train_test_split(
                tr_all, test_size=C.INNER_VAL, random_state=seed + fold)

        rng = np.random.default_rng(seed + fold)
        torch.manual_seed(seed + fold)
        model = RadiomicsHead(tasks_cfg, d_model=C.D_MODEL, res=C.CACHE_RES,
                              use_mcfl=use_mcfl, dropout=C.DROPOUT).to(device)
        opt = torch.optim.AdamW(
            build_param_groups(model, C.LR, C.WD,
                               mcfl_lr_mult=C.MCFL_LR_MULT),
            lr=C.LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C.EPOCHS)
        adj = {t: logit_adjustment(y[t][tr][y[t][tr] >= 0], c["n"], tau=C.TAU)
               for t, c in tasks_cfg.items()}

        for ep in range(C.EPOCHS):
            model.train()
            perm = rng.permutation(len(tr))
            for b0 in range(0, len(perm), C.BS):
                sel = tr[perm[b0:b0 + C.BS]]
                ck = rng.integers(0, len(ALL_COMBOS), size=len(sel))
                delta = torch.tensor([ALL_COMBOS[k] for k in ck],
                                     dtype=torch.float32, device=device)
                out, pre = model(gather(cache["f_en"], sel, ck),
                                 gather(cache["seg_feat"], sel, ck),
                                 gather(cache["seg_pred"], sel, ck), delta)
                loss = torch.zeros((), device=device)
                n = 0
                for t in tasks_cfg:
                    tgt = torch.tensor(y[t][sel], dtype=torch.long,
                                       device=device)
                    lm = masked_la_ce(out[t], tgt, adj[t])
                    la = masked_la_ce(pre[t], tgt, adj[t])
                    if lm is not None:
                        loss = loss + lm
                        n += 1
                    if la is not None:
                        loss = loss + C.W_AUX * la
                if n == 0:
                    continue
                loss = loss / n
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        if use_mcfl:
            gs = model.mcfl_gate_summary()
            gate_records.append({"fraction": fraction, "repeat": repeat,
                                 "fold": fold, **gs})
            if verbose:
                print(f"    fold {fold} MCFL gate: "
                      f"mean|g|={gs['mean_abs_gate']:.4f}  "
                      f"max|g|={gs['max_abs_gate']:.4f}  "
                      f"frac_open(>0.01)={gs['frac_open']:.2f}", flush=True)

        if verbose:
            # Live-printed only, not yet persisted to a CSV/report table
            # (kept deliberately minimal here) -- meaningful for both
            # use_mcfl settings, since z always differs from z_pre via
            # f_seg. 0.50 = untrained init; watch whether a task moves
            # consistently away from it fold to fold.
            ms = model.task_mix_summary()
            print(f"    fold {fold} task mix (0.5=untrained init): "
                  + "  ".join(f"{t}={v:.2f}" for t, v in ms.items()),
                  flush=True)

        model.eval()
        with torch.no_grad():
            for split_name, idx in (("inner", inner_val), ("outer", va)):
                for k, combo in enumerate(ALL_COMBOS):
                    key = COMBO_KEYS[k]
                    delta = torch.tensor([combo] * len(idx),
                                         dtype=torch.float32, device=device)
                    ckv = np.full(len(idx), k)
                    out, _ = model(gather(cache["f_en"], idx, ckv),
                                   gather(cache["seg_feat"], idx, ckv),
                                   gather(cache["seg_pred"], idx, ckv), delta)
                    for t in tasks_cfg:
                        pr = F.softmax(out[t], 1)[:, 1].cpu().numpy()
                        for j, pi in enumerate(idx):
                            oof.append({
                                "fraction": fraction, "repeat": repeat,
                                "mcfl": bool(use_mcfl), "fold": fold,
                                "split": split_name, "pid": ids_arr[pi],
                                "combo": key, "has_t1ce": bool(combo[1]),
                                "n_mods": int(sum(combo)), "task": t,
                                "true": int(y[t][pi]), "prob": float(pr[j])})
        del model, opt
        free()
        if verbose:
            print(f"    fold {fold}/{len(folds)} done", flush=True)

    return pd.DataFrame(oof), pd.DataFrame(gate_records)


def summarize(oof, tasks_cfg, title="", n_bootstrap=C.N_BOOTSTRAP,
              print_table=True):
    """Per-(task, subset) metrics for one variant, thresholds from the inner
    split only. Mirrors rsmtmamba_radiomics.report() so the tables are
    directly comparable to the run you already have.

    Defends itself against un-normalized input: a raw `oof` DataFrame that
    was round-tripped through CSV without going through
    ab_common.load_oof_csvs would otherwise silently produce empty tables
    (see normalize_oof's docstring) rather than an error.
    """
    oof = normalize_oof(oof)
    rows = []
    for task in tasks_cfg:
        if print_table:
            print("\n" + "=" * 94)
            print(f"  {task.upper()} — pooled out-of-fold{('  ' + title) if title else ''}")
            print("=" * 94)
            print(f"  {'Combo':<7}{'Mods':<20}{'n':>5}{'AUC':>7}{'95% CI':>15}"
                  f"{'bAcc':>7}{'Sens':>7}{'Spec':>7}{'PPV':>7}{'NPV':>7}"
                  f"{'F1':>7}")
            print(f"  {'-'*7}{'-'*20}{'-'*5}{'-'*7}{'-'*15}{'-'*7}{'-'*7}"
                  f"{'-'*7}{'-'*7}{'-'*7}{'-'*7}")
        task_rows = []
        for k, combo in enumerate(ALL_COMBOS):
            key = COMBO_KEYS[k]
            mods = "+".join(MODALITY_NAMES[m] for m in range(4) if combo[m])
            base = oof[(oof.task == task) & (oof.combo == key) &
                       (oof.true >= 0)]
            inner = base[base.split == "inner"]
            outer = base[base.split == "outer"]
            if outer.empty or outer.true.nunique() < 2:
                continue
            # Repeats are support resamplings of the SAME backbone recipe.
            # Metrics are computed per repeat and then averaged; averaging the
            # probabilities first would be an ensemble and would bias the
            # point estimate upward relative to what a single run delivers.
            reps = sorted(outer.repeat.unique())
            mets, probs, yv = [], [], None
            for rep in reps:
                o_r = outer[outer.repeat == rep].drop_duplicates("pid")
                i_r = inner[inner.repeat == rep]
                thr = (fit_thr(i_r.true.values, i_r.prob.values)
                       if not i_r.empty and i_r.true.nunique() > 1 else 0.5)
                o_r = o_r.sort_values("pid")
                y_r = o_r.true.values.astype(int)
                p_r = o_r.prob.values.astype(float)
                if len(np.unique(y_r)) < 2:
                    continue
                mets.append(full_metrics(y_r, p_r, thr))
                probs.append(p_r)
                yv = y_r
            if not mets:
                continue
            m = {k: float(np.nanmean([mm[k] for mm in mets])) for k in mets[0]}
            lo, hi = boot_auc_ci_multi(yv, probs, n_boot=n_bootstrap)
            r = {"task": task, "combo": key, "mods": mods,
                 "has_t1ce": bool(combo[1]), "n_mods": int(sum(combo)),
                 "n": len(yv), "n_repeats": len(mets),
                 "auc_sd_over_repeats": float(np.std([mm["auc"]
                                                      for mm in mets])),
                 "auc_lo": lo, "auc_hi": hi, **m}
            task_rows.append(r)
            rows.append(r)
            if print_table:
                print(f"  {key:<7}{mods:<20}{len(yv):>5}{m['auc']:>7.3f}"
                      f"{f'[{lo:.2f},{hi:.2f}]':>15}{m['bacc']*100:>6.1f}%"
                      f"{m['sens']*100:>6.1f}%{m['spec']*100:>6.1f}%"
                      f"{m['ppv']*100:>6.1f}%{m['npv']*100:>6.1f}%"
                      f"{m['f1']*100:>6.1f}%")
        if print_table and task_rows:
            d = pd.DataFrame(task_rows)
            wt, nt = d[d.has_t1ce], d[~d.has_t1ce]
            print(f"  {'-'*7}{'-'*20}{'-'*5}{'-'*7}{'-'*15}{'-'*7}{'-'*7}"
                  f"{'-'*7}{'-'*7}{'-'*7}{'-'*7}")
            print(f"  {'MEAN15':<7}{'':20}{'':5}{d.auc.mean():>7.3f}{'':15}"
                  f"{d.bacc.mean()*100:>6.1f}%{d.sens.mean()*100:>6.1f}%"
                  f"{d.spec.mean()*100:>6.1f}%{d.ppv.mean()*100:>6.1f}%"
                  f"{d.npv.mean()*100:>6.1f}%{d.f1.mean()*100:>6.1f}%")
            print(f"  {'':7}{'with T1ce (8)':<20}{'':5}{wt.auc.mean():>7.3f}"
                  f"{'':15}{wt.bacc.mean()*100:>6.1f}%"
                  f"{wt.sens.mean()*100:>6.1f}%{wt.spec.mean()*100:>6.1f}%")
            print(f"  {'':7}{'without T1ce (7)':<20}{'':5}{nt.auc.mean():>7.3f}"
                  f"{'':15}{nt.bacc.mean()*100:>6.1f}%"
                  f"{nt.sens.mean()*100:>6.1f}%{nt.spec.mean()*100:>6.1f}%")
    return pd.DataFrame(rows)
