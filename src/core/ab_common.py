"""
═══════════════════════════════════════════════════════════════════════════════
ab_common.py — splits, feature cache, metrics, paired statistics
═══════════════════════════════════════════════════════════════════════════════

Everything here is shared by ab_finetune.py and ab_radiomics.py. Three parts
carry real methodological weight and are commented at length:

  build_split()          decides what "10% / 30% / 50% / 100%" means and where
                         the leakage boundary sits. Written once to JSON so
                         every variant is scored on identical patients and
                         identical folds -- which is what makes the
                         fraction-to-fraction comparison PAIRED.

  fast_build_cache()     an exact refactor of rsmtmamba_radiomics.build_cache
                         that is ~4x faster. The equivalence argument is in the
                         docstring and is machine-checked by
                         verify_fast_cache().

  paired_mean15_delta()  patient-level paired bootstrap on the difference in
                         MEAN15 AUC between two variants. A naive CI on MEAN15
                         is wrong twice over: the 15 subsets share patients,
                         and the two variants share patients with each other.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from mmtseg_multitask_heads import (
    EGDVolumes, vol_collate, load_labels as _load_labels,
    usable_tasks, ALL_COMBOS, N_MOD, CH, MODALITY_NAMES, device,
)

import ab_config as C

COMBO_KEYS = ["".join(str(c) for c in combo) for combo in ALL_COMBOS]


# ═════════════════════════════════════════════════════════════════════════════
# 0. SMALL UTILITIES
# ═════════════════════════════════════════════════════════════════════════════
def set_seed(seed=C.SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log(msg, path=None):
    print(msg, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(msg + "\n")


def load_labels():
    """EGD label table restricted to patients whose .npz actually exists."""
    df = _load_labels(C.DATA_DIR)
    df["patient_id"] = df["patient_id"].astype(str)
    return df.sort_values("patient_id").reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════
# 1. SPLITS
# ═════════════════════════════════════════════════════════════════════════════
def make_strata(labels, tasks_cfg):
    """Composite stratum: grade class (0/1/unknown) x whether 1p/19q was tested.

    Grade alone (what the original run_cv used) leaves codel positives free to
    pile into one fold; codel has only ~40 positives, so a fold with 3 of them
    produces a meaningless per-fold AUC. Strata with fewer members than
    N_FOLDS are merged into a catch-all so StratifiedKFold does not error.
    """
    g = labels.get("grade_bin_brats", labels.get("grade_bin"))
    g = np.asarray(g).copy()
    g[g < 0] = 2
    if "codel_1p19q" in labels.columns:
        c = (labels["codel_1p19q"].values >= 0).astype(int)
    else:
        c = np.zeros(len(labels), dtype=int)
    s = g.astype(int) * 2 + c

    vals, counts = np.unique(s, return_counts=True)
    rare = set(vals[counts < C.N_FOLDS].tolist())
    if rare:
        s = np.where(np.isin(s, list(rare)), -1, s)
    return s.astype(int)


def _label_richness(labels, tasks_cfg):
    """How many of the usable tasks each patient carries a label for."""
    r = np.zeros(len(labels), dtype=int)
    for _, cfg in tasks_cfg.items():
        r += (labels[cfg["col"]].values >= 0).astype(int)
    return r


def _pick_pool(labels, tasks_cfg, strata, n_target, rng):
    """Choose the adaptation pool.

    "label_poor_first" walks richness levels 0,1,2,... and takes whole levels
    until the target is reached, then samples the boundary level stratified so
    the surviving classification cohort keeps its grade balance. Patients with
    NO usable molecular label are free to give away: they contribute nothing to
    the classification CV but are perfectly good segmentation fine-tuning data.
    """
    n = len(labels)
    idx_all = np.arange(n)

    if C.POOL_SELECTION == "random_stratified":
        chosen = []
        for s in np.unique(strata):
            grp = idx_all[strata == s]
            k = int(round(len(grp) * n_target / n))
            k = min(k, len(grp))
            chosen.extend(rng.choice(grp, k, replace=False).tolist())
        return np.array(sorted(chosen))

    rich = _label_richness(labels, tasks_cfg)
    chosen = []
    for level in sorted(np.unique(rich)):
        grp = idx_all[rich == level]
        remaining = n_target - len(chosen)
        if remaining <= 0:
            break
        if len(grp) <= remaining:
            chosen.extend(grp.tolist())
            continue
        # boundary level: sample stratified on grade so the classification
        # cohort does not drift in class balance
        take = []
        for s in np.unique(strata[grp]):
            sub = grp[strata[grp] == s]
            k = min(int(round(len(sub) * remaining / len(grp))), len(sub))
            take.extend(rng.choice(sub, k, replace=False).tolist())
        # top up / trim to hit exactly `remaining`
        taken = set(take)
        leftover = np.array([i for i in grp if i not in taken])
        if len(leftover):
            leftover = leftover[rng.permutation(len(leftover))]
        need = max(0, remaining - len(take))
        take.extend(leftover[:need].tolist())
        chosen.extend(take[:remaining])
        break
    return np.array(sorted(chosen))


def build_split(force=False):
    """Create (or reload) the canonical split and write it to SPLIT_PATH.

    The JSON is the contract every later stage honours: same classification
    cohort, same fold membership, same adaptation pool, for every fraction and
    every MCFL setting. Nothing downstream is allowed to re-derive folds.
    """
    if os.path.exists(C.SPLIT_PATH) and not force:
        with open(C.SPLIT_PATH) as f:
            split = json.load(f)
        print(f"  Reusing split: {C.SPLIT_PATH}")
        _describe_split(split)
        return split

    rng = np.random.default_rng(C.SEED)
    labels = load_labels()
    tasks_cfg = usable_tasks(labels)
    if not tasks_cfg:
        raise RuntimeError("No task passes viability on the full cohort.")

    strata_full = make_strata(labels, tasks_cfg)

    if C.ADAPT_POLICY == "disjoint":
        pool_idx = _pick_pool(labels, tasks_cfg, strata_full, C.POOL_TARGET, rng)
    elif C.ADAPT_POLICY == "transductive":
        pool_idx = np.arange(len(labels))       # pool == cohort; see warning
    elif C.ADAPT_POLICY == "fold_nested":
        pool_idx = np.array([], dtype=int)      # support drawn per fold later
    else:
        raise ValueError(f"unknown ADAPT_POLICY {C.ADAPT_POLICY!r}")

    all_ids = labels["patient_id"].tolist()
    pool_ids = [all_ids[i] for i in pool_idx]

    if C.ADAPT_POLICY == "disjoint":
        cls_mask = np.ones(len(labels), bool)
        cls_mask[pool_idx] = False
    else:
        cls_mask = np.ones(len(labels), bool)   # full cohort classifies

    labels_cls = labels[cls_mask].reset_index(drop=True)
    cls_ids = labels_cls["patient_id"].tolist()

    # Fine-tuning validation slice: held out of every support set so that
    # model selection at 10% is not selection on the training data itself.
    ft_val_ids = []
    if C.ADAPT_POLICY in ("disjoint", "transductive") and len(pool_ids):
        n_val = min(C.FT_VAL_N, max(1, len(pool_ids) // 5))
        ft_val_ids = sorted(rng.choice(pool_ids, n_val, replace=False).tolist())
    ft_train_pool = sorted(set(pool_ids) - set(ft_val_ids))

    # Task viability must be re-checked on the SURVIVING cohort, not the full
    # one -- carving out a pool can push codel below the minority threshold.
    tasks_cls = usable_tasks(labels_cls)

    strata_cls = make_strata(labels_cls, tasks_cls or tasks_cfg)
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True,
                          random_state=C.SEED)
    folds = []
    for tr, va in skf.split(np.zeros(len(cls_ids)), strata_cls):
        folds.append({"train": [cls_ids[i] for i in tr],
                      "val":   [cls_ids[i] for i in va]})

    # Guard: every fold must carry both classes for every task, or the pooled
    # out-of-fold AUC silently degrades to nonsense on that task.
    warnings = []
    for name, cfg in (tasks_cls or {}).items():
        y = labels_cls.set_index("patient_id")[cfg["col"]]
        for fi, f in enumerate(folds, 1):
            yv = y.loc[f["val"]].values
            yv = yv[yv >= 0]
            if len(np.unique(yv)) < 2:
                warnings.append(f"task {name}: fold {fi} val has one class")
            elif min((yv == 0).sum(), (yv == 1).sum()) < 3:
                warnings.append(
                    f"task {name}: fold {fi} val minority = "
                    f"{min((yv == 0).sum(), (yv == 1).sum())}")

    seg_query_ids = sorted(
        rng.choice(cls_ids, min(C.SEG_QUERY_N, len(cls_ids)),
                   replace=False).tolist())

    split = {
        "policy": C.ADAPT_POLICY,
        "pool_selection": C.POOL_SELECTION,
        "seed": C.SEED,
        "n_total": len(all_ids),
        "adapt_pool_ids": sorted(pool_ids),
        "ft_train_pool_ids": ft_train_pool,
        "ft_val_ids": ft_val_ids,
        "cls_ids": cls_ids,
        "folds": folds,
        "seg_query_ids": seg_query_ids,
        "tasks": {k: v for k, v in (tasks_cls or {}).items()},
        "fold_warnings": warnings,
    }
    with open(C.SPLIT_PATH, "w") as f:
        json.dump(split, f, indent=2)
    _describe_split(split)
    return split


def _describe_split(split):
    labels = load_labels().set_index("patient_id")
    print("\n" + "=" * 78)
    print(f"  SPLIT  policy={split['policy']}  "
          f"pool_selection={split.get('pool_selection')}")
    print("=" * 78)
    print(f"  total patients            : {split['n_total']}")
    print(f"  adaptation pool           : {len(split['adapt_pool_ids'])}"
          f"   (support {len(split['ft_train_pool_ids'])}, "
          f"ft-val {len(split['ft_val_ids'])})")
    print(f"  classification cohort     : {len(split['cls_ids'])}")
    print(f"  folds                     : {len(split['folds'])}")

    if split["policy"] == "transductive":
        print("\n  [!] TRANSDUCTIVE: the backbone is fine-tuned on the same")
        print("      patients it is later scored on. Not label leakage (the")
        print("      fine-tuning loss is segmentation only), but it IS")
        print("      feature-level adaptation to the evaluation images and")
        print("      must be stated explicitly in the manuscript.")
    if split.get("pool_selection") == "label_poor_first":
        print("\n  [note] The adaptation pool was filled from patients with")
        print("         the fewest molecular labels. Molecular testing is")
        print("         indication-driven, so the pool is enriched in certain")
        print("         tumour types. Disclose this and run POOL_SELECTION =")
        print("         'random_stratified' once as a sensitivity check.")

    sub = labels.loc[split["cls_ids"]]
    print("\n  Cost of the split, per task (full cohort → classification "
          "cohort):")
    print(f"    {'task':<8}{'n full':>8}{'n cls':>8}{'lost':>7}"
          f"   class counts (cls cohort)")
    for col, name in [("idh", "idh"), ("codel_1p19q", "codel"),
                      ("grade_bin_brats", "grade")]:
        if col not in sub.columns:
            continue
        vf = labels[col].values
        vc = sub[col].values
        nf, nc = int((vf >= 0).sum()), int((vc >= 0).sum())
        lab = vc[vc >= 0]
        counts = (np.bincount(lab.astype(int), minlength=2).tolist()
                  if len(lab) else [0, 0])
        print(f"    {name:<8}{nf:>8}{nc:>8}{nf-nc:>7}   {counts}")
    print("\n  [important] Every row of the ablation table, INCLUDING the 0%")
    print("  zero-shot anchor, is computed on this reduced cohort. Those")
    print("  numbers are internally comparable to each other and are NOT")
    print("  interchangeable with your full-cohort run. Keep the two tables")
    print("  separate in the manuscript: full cohort for the headline result,")
    print("  this cohort for the adaptation ablation.")

    if split["fold_warnings"]:
        print("\n  [!] Fold balance warnings:")
        for w in split["fold_warnings"]:
            print(f"      {w}")
    print()


# ═════════════════════════════════════════════════════════════════════════════
# 2. FAST FEATURE CACHE
# ═════════════════════════════════════════════════════════════════════════════
def _cache_files(cache_dir):
    return {k: os.path.join(cache_dir, f"{k}.npy")
            for k in ("f_en", "seg_feat", "seg_pred")}


def _avg_level(skips_present, level, present, denom):
    """Delta-weighted skip average at one decoder level.

    MMTSeg._avg_skips multiplies every modality's skip by delta_m, so absent
    modalities contribute exactly zero. Summing only the present modalities is
    therefore identical arithmetic with a quarter of the memory, and level 0
    (the 128^3 skip) is never consumed by SegDecoder so it is never stored.
    """
    acc = None
    for m in present:
        s = skips_present[m][level]
        acc = s if acc is None else acc + s
    return acc / denom


@torch.no_grad()
def _forward_one_patient(model, x, res, cache_amp=False):
    """All 15 modality subsets for one patient, in the fast-but-exact order.

    WHY THIS IS EXACT
    -----------------
    The original loop ran enc_m[m] and ufe[m] once per (patient, subset) on a
    delta-masked input -- 60 encoder passes per patient. But for an ABSENT
    modality every consumer of those tensors multiplies by delta_m = 0 first:

        MMTSeg._avg_skips : acc += skips_m[l] * delta_m
        CMF.forward       : seq_m = f_m * delta_m

    so the absent branch's VALUES cannot reach f_en, seg_feat or seg_pred. And
    for a PRESENT modality the masked input equals the raw input. Hence each
    modality encoder + UFE is run exactly once per patient (4 passes), and only
    CMF + the segmentation decoder are per-subset. verify_fast_cache() asserts
    this against a literal replay of the original loop.
    """
    amp = torch.cuda.amp.autocast(enabled=cache_amp and torch.cuda.is_available())

    skips_present, enh_present = [], []
    with amp:
        for m in range(N_MOD):
            sk, bt = model.enc_m[m](x[:, m:m + 1])
            sk[0] = None                       # 128^3 skip is never used
            skips_present.append([s.float() if s is not None else None
                                  for s in sk])
            enh_present.append(model.ufe[m](bt).float())
            del sk, bt

    out = {"f_en": [], "seg_feat": [], "seg_pred": []}
    sd = model.seg_dec
    for combo in ALL_COMBOS:
        delta = torch.tensor([combo], dtype=torch.float32, device=x.device)
        present = [m for m in range(N_MOD) if combo[m]]
        denom = delta.sum(1).clamp(min=1.0).view(-1, 1, 1, 1, 1)

        with amp:
            f_en = model.cmf(enh_present, delta)
            x5 = sd.up5(f_en, _avg_level(skips_present, 4, present, denom))
            x4 = sd.up4(x5, _avg_level(skips_present, 3, present, denom))
            x3 = sd.up3(x4, _avg_level(skips_present, 2, present, denom))
            x2 = sd.up2(x3, _avg_level(skips_present, 1, present, denom))
            x1 = sd.up1(x2)
            pred = sd.head_final(x1)

        out["f_en"].append(f_en[0].float().cpu().numpy())
        out["seg_feat"].append(
            F.adaptive_avg_pool3d(x5.float(), res)[0].cpu().numpy())
        out["seg_pred"].append(
            F.adaptive_avg_pool3d(pred.float(), res)[0].cpu().numpy())
        del f_en, x5, x4, x3, x2, x1, pred

    del skips_present, enh_present
    return out


@torch.no_grad()
def _forward_one_patient_literal(model, x, res):
    """Literal replay of rsmtmamba_radiomics.build_cache's inner loop.
    Used only by verify_fast_cache(); never on the hot path."""
    out = {"f_en": [], "seg_feat": [], "seg_pred": []}
    for combo in ALL_COMBOS:
        dlt = torch.tensor([combo], dtype=torch.float32, device=x.device)
        xm = [x[:, m:m + 1] * dlt[:, m].view(1, 1, 1, 1, 1)
              for m in range(N_MOD)]
        skips, bots = [], []
        for m in range(N_MOD):
            sk, bt = model.enc_m[m](xm[m])
            skips.append(sk)
            bots.append(bt)
        enh = [model.ufe[m](bots[m]) for m in range(N_MOD)]
        f_en = model.cmf(enh, dlt)
        avg_sk = model._avg_skips(skips, dlt)

        sd = model.seg_dec
        x5 = sd.up5(f_en, avg_sk[4])
        x4 = sd.up4(x5, avg_sk[3])
        x3 = sd.up3(x4, avg_sk[2])
        x2 = sd.up2(x3, avg_sk[1])
        x1 = sd.up1(x2)
        pred = sd.head_final(x1)

        out["f_en"].append(f_en[0].cpu().numpy())
        out["seg_feat"].append(F.adaptive_avg_pool3d(x5, res)[0].cpu().numpy())
        out["seg_pred"].append(F.adaptive_avg_pool3d(pred, res)[0].cpu().numpy())
        del skips, bots, enh, f_en, avg_sk, x5, x4, x3, x2, x1, pred
    return out


@torch.no_grad()
def verify_fast_cache(model, ids, res=C.CACHE_RES, n_check=2, tol=2e-4):
    """Machine-check the fast/literal equivalence claim on a few patients."""
    ld = DataLoader(EGDVolumes(ids[:n_check], data_dir=C.DATA_DIR),
                    batch_size=1, shuffle=False, num_workers=0,
                    collate_fn=vol_collate)
    worst = 0.0
    for batch in ld:
        x = batch["x"].to(device)
        a = _forward_one_patient(model, x, res, cache_amp=False)
        b = _forward_one_patient_literal(model, x, res)
        for k in a:
            for u, v in zip(a[k], b[k]):
                scale = max(float(np.abs(v).max()), 1e-6)
                worst = max(worst, float(np.abs(u - v).max()) / scale)
        del x
        free()
    print(f"  fast-cache equivalence check: worst relative diff = {worst:.2e} "
          f"(tol {tol:.0e})")
    assert worst < tol, (
        f"Fast cache path diverges from the literal path ({worst:.2e}). "
        f"Do not trust these features -- set a breakpoint in "
        f"_forward_one_patient before continuing.")
    return worst


@torch.no_grad()
def build_cache(model, ids, cache_dir, res=C.CACHE_RES, verify=False):
    """One memmapped fp16 cache per backbone, over EXACTLY `ids` in order."""
    os.makedirs(cache_dir, exist_ok=True)
    meta_p = os.path.join(cache_dir, "meta.json")
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            meta = json.load(f)
        if meta.get("ids") == list(ids) and meta.get("res") == res:
            print(f"  Reusing cache: {cache_dir}")
            return
        print("  [warn] cache id-list / resolution mismatch — rebuilding")

    if verify:
        verify_fast_cache(model, ids, res)

    N, K = len(ids), len(ALL_COMBOS)
    gb = N * K * (CH[4] * 4 ** 3 + CH[4] * res ** 3 + 3 * res ** 3) * 2 / 1e9
    print(f"  Cache footprint ~{gb:.2f} GB → {cache_dir}")

    files = _cache_files(cache_dir)
    mm = {
        "f_en": np.lib.format.open_memmap(
            files["f_en"], mode="w+", dtype=np.float16,
            shape=(N, K, CH[4], 4, 4, 4)),
        "seg_feat": np.lib.format.open_memmap(
            files["seg_feat"], mode="w+", dtype=np.float16,
            shape=(N, K, CH[4], res, res, res)),
        "seg_pred": np.lib.format.open_memmap(
            files["seg_pred"], mode="w+", dtype=np.float16,
            shape=(N, K, 3, res, res, res)),
    }

    ld = DataLoader(EGDVolumes(ids, data_dir=C.DATA_DIR), batch_size=1,
                    shuffle=False, num_workers=0, collate_fn=vol_collate)
    model.eval()
    t0 = time.time()
    for i, batch in enumerate(ld):
        assert batch["pid"][0] == ids[i], (
            f"DataLoader order drift at {i}: {batch['pid'][0]} != {ids[i]}")
        x = batch["x"].to(device)
        out = _forward_one_patient(model, x, res, cache_amp=C.CACHE_AMP)
        for k in mm:
            mm[k][i] = np.stack(out[k], 0).astype(np.float16)
        del x, out
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"    [{i+1}/{N}] {el/60:.1f}m  "
                  f"ETA {el/(i+1)*(N-i-1)/60:.1f}m", flush=True)
        if (i + 1) % 25 == 0:
            free()

    for k in mm:
        mm[k].flush()
    with open(meta_p, "w") as f:
        json.dump({"ids": list(ids), "res": res, "amp": C.CACHE_AMP}, f)
    print(f"  Cache built in {(time.time()-t0)/60:.1f} min")
    del mm
    free()


def load_cache(cache_dir, ids=None):
    files = _cache_files(cache_dir)
    if ids is not None:
        with open(os.path.join(cache_dir, "meta.json")) as f:
            meta = json.load(f)
        assert meta["ids"] == list(ids), (
            "Cache was built over a different patient list than the split's "
            "classification cohort. Refusing to proceed — rebuild the cache.")
    return {k: np.load(v, mmap_mode="r") for k, v in files.items()}


def cache_drift(dir_a, dir_b, n_sample=40, seed=C.SEED):
    """How far did fine-tuning actually move the features?

    Reported per stream as mean cosine similarity and relative L2 against the
    zero-shot cache. If f_en cosine is ~1.000 the fine-tuning did not touch the
    classification-dominant stream and any AUC change is noise or comes purely
    through the segmentation branch -- worth knowing before interpreting it.
    """
    A, B = load_cache(dir_a), load_cache(dir_b)
    rng = np.random.default_rng(seed)
    n = A["f_en"].shape[0]
    idx = rng.choice(n, min(n_sample, n), replace=False)
    rows = {}
    for k in A:
        cs, rl = [], []
        for i in idx:
            a = np.asarray(A[k][i], dtype=np.float32).reshape(len(ALL_COMBOS), -1)
            b = np.asarray(B[k][i], dtype=np.float32).reshape(len(ALL_COMBOS), -1)
            na = np.linalg.norm(a, axis=1) + 1e-12
            nb = np.linalg.norm(b, axis=1) + 1e-12
            cs.append(((a * b).sum(1) / (na * nb)))
            rl.append(np.linalg.norm(a - b, axis=1) / na)
        rows[k] = {"cosine": float(np.mean(cs)),
                   "rel_l2": float(np.mean(rl))}
    return rows


# ═════════════════════════════════════════════════════════════════════════════
# 3. METRICS
# ═════════════════════════════════════════════════════════════════════════════
def fast_auc(y, p):
    """Rank-based AUC (ties handled). ~50x faster than sklearn in bootstrap
    loops, which matters when the paired test needs 15 combos x 1000 draws."""
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n0 == 0 or n1 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def full_metrics(y, p, thr=0.5):
    from sklearn.metrics import confusion_matrix, brier_score_loss
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = (2 * ppv * sens / (ppv + sens)
          if (ppv == ppv and sens == sens and (ppv + sens) > 0) else np.nan)
    return dict(auc=fast_auc(y, p), acc=(tp + tn) / max(len(y), 1),
                bacc=float(np.nanmean([sens, spec])), sens=sens, spec=spec,
                ppv=ppv, npv=npv, f1=f1,
                brier=brier_score_loss(y, p), thr=float(thr))


def fit_thr(y, p):
    """Youden threshold. MUST only ever be fitted on an inner split."""
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def _percentile_ci(v, lo=2.5, hi=97.5, min_n=20):
    v = np.asarray([x for x in v if x == x])
    if len(v) < min_n:
        return float("nan"), float("nan")
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def boot_auc_ci(y, p, n_boot=C.N_BOOTSTRAP, seed=C.SEED):
    return boot_auc_ci_multi(y, [p], n_boot=n_boot, seed=seed)


def boot_auc_ci_multi(y, probs, n_boot=C.N_BOOTSTRAP, seed=C.SEED):
    """Bootstrap CI for the AUC averaged over several repeats of the same
    variant. Averaging the PROBABILITIES across repeats would be ensembling
    and would bias the point estimate upward; averaging the AUCs inside each
    draw keeps the estimator identical to the reported one."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n = len(y)
    v = []
    for _ in range(n_boot):
        k = rng.integers(0, n, n)
        if len(np.unique(y[k])) > 1:
            v.append(float(np.nanmean([fast_auc(y[k], p[k]) for p in probs])))
    return _percentile_ci(v)


# ═════════════════════════════════════════════════════════════════════════════
# 3.5 OOF CSV I/O — the leading-zero landmine
# ═════════════════════════════════════════════════════════════════════════════
_VALID_COMBOS = set(COMBO_KEYS)


def normalize_oof(df):
    """Repair dtypes that a bare pd.read_csv silently corrupts.

    "combo" is a zero-padded 4-digit modality mask ("0001", "0100", ...).
    Every value in that column also parses as a decimal integer, so pandas'
    C parser infers int64 for the WHOLE column and drops the leading zeros
    ("0100" -> 100). Every later `df.combo == "0100"` string comparison then
    silently evaluates False for every row -- int64 never equals str, no
    exception raised -- and every table downstream comes out empty with
    nothing to point at until pd.concat finally hits a frame with no columns.
    zfill(4) repairs this regardless of whether the column arrived as int64
    or as already-correct strings, so it is safe to call more than once.

    "mcfl" / "has_t1ce" get the same defensive treatment for a milder reason:
    pandas usually infers these correctly as bool from literal "True"/"False"
    text, but forcing it removes the result from depending on that inference
    staying correct across pandas versions.
    """
    df = df.copy()
    df["combo"] = df["combo"].astype(str).str.zfill(4)
    bad = set(df["combo"].unique()) - _VALID_COMBOS
    assert not bad, (
        f"normalize_oof: combo values outside the known 15-subset set: "
        f"{sorted(bad)}. zfill(4) cannot repair this -- the source data is "
        f"corrupt in some other way and must not be silently used.")
    for col in ("mcfl", "has_t1ce"):
        if col in df.columns and df[col].dtype != bool:
            df[col] = (df[col].astype(str).str.strip().str.lower()
                       .map({"true": True, "false": False,
                             "1": True, "0": False}).astype(bool))
    if "pid" in df.columns:
        df["pid"] = df["pid"].astype(str)
    return df


def load_oof_csvs(result_dir, prefix="oof_"):
    """Read + concatenate every {prefix}*.csv in `result_dir`, dtype-repaired.

    The single point where ablation results re-enter the process after a CSV
    round-trip. Anything that reads these files should come through here
    rather than calling pd.read_csv directly -- see normalize_oof's docstring
    for what a bare read_csv silently gets wrong on the "combo" column.
    """
    frames = []
    for fn in sorted(os.listdir(result_dir)):
        if fn.startswith(prefix) and fn.endswith(".csv"):
            frames.append(pd.read_csv(os.path.join(result_dir, fn),
                                      dtype={"combo": str, "pid": str}))
    if not frames:
        raise RuntimeError(
            f"no {prefix}*.csv in {result_dir} — run --stage run first")
    return normalize_oof(pd.concat(frames, ignore_index=True))


# ═════════════════════════════════════════════════════════════════════════════
# 4. PAIRED STATISTICS ACROSS VARIANTS
# ═════════════════════════════════════════════════════════════════════════════
def variant_arrays(oof, task, variant_mask, combo_mask=None):
    """→ (pids, y, [prob arrays]) for one variant, aligned patient order.

    One entry per (repeat, combo). Pooled out-of-fold means each patient
    appears exactly once per (combo, repeat), so alignment is a simple pivot.

    combo_mask, if given, is an additional boolean array aligned to oof's
    rows (e.g. oof.has_t1ce) -- restricts which of the 15 modality subsets
    contribute, for a modality-conditioned subgroup analysis (does MCFL's
    effect concentrate in the T1ce-absent subsets specifically?).
    """
    m = (oof.task == task) & variant_mask & (oof.true >= 0)
    if combo_mask is not None:
        m = m & combo_mask
    sub = oof[m]
    if sub.empty:
        return None, None, []
    piv = sub.pivot_table(index="pid", columns=["repeat", "combo"],
                          values="prob", aggfunc="first")
    piv = piv.dropna(axis=0, how="any")
    if piv.empty:
        return None, None, []
    ymap = sub.drop_duplicates("pid").set_index("pid")["true"]
    y = ymap.loc[piv.index].values.astype(int)
    mats = [piv[col].values.astype(float) for col in piv.columns]
    return list(piv.index), y, mats


def paired_mean15_delta(oof, task, mask_a, mask_b, combo_mask=None,
                        n_boot=C.N_BOOTSTRAP, seed=C.SEED):
    """Paired patient-level bootstrap on MEAN-AUC(a) - MEAN-AUC(b), over
    the 15 subsets by default or a combo_mask-restricted subset of them.

    Within each draw the SAME resampled patients are used for both variants
    and for every subset in play, which is the only way to respect the two
    layers of pairing present here. Repeats (support resamplings) are
    averaged inside the draw, so their variance propagates into the
    interval instead of being hidden by averaging metrics after the fact.
    """
    pa, ya, A = variant_arrays(oof, task, mask_a, combo_mask)
    pb, yb, B = variant_arrays(oof, task, mask_b, combo_mask)
    if not A or not B:
        return {}
    common = sorted(set(pa) & set(pb))
    if len(common) < 20:
        return {}
    ia = [pa.index(p) for p in common]
    ib = [pb.index(p) for p in common]
    y = ya[ia]
    A = [m[ia] for m in A]
    B = [m[ib] for m in B]

    obs_a = float(np.nanmean([fast_auc(y, m) for m in A]))
    obs_b = float(np.nanmean([fast_auc(y, m) for m in B]))

    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        k = rng.integers(0, n, n)
        yk = y[k]
        if len(np.unique(yk)) < 2:
            continue
        da = np.nanmean([fast_auc(yk, m[k]) for m in A])
        db = np.nanmean([fast_auc(yk, m[k]) for m in B])
        diffs.append(da - db)
    lo, hi = _percentile_ci(diffs)
    diffs = np.asarray(diffs)
    # two-sided bootstrap p: proportion of draws on the wrong side of zero
    if len(diffs):
        p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        p = float(min(max(p, 1.0 / (len(diffs) + 1)), 1.0))
    else:
        p = float("nan")
    return {"n": n, "mean15_a": obs_a, "mean15_b": obs_b,
            "delta": obs_a - obs_b, "lo": lo, "hi": hi, "p": p}


def paired_pooled_delta(oof, tasks, mask_a, mask_b, combo_mask=None,
                        n_boot=C.N_BOOTSTRAP, seed=C.SEED, min_common=20):
    """Cross-task pooled paired bootstrap: the mean, over `tasks`, of each
    task's own paired AUC(a) - AUC(b) -- the PRE-SPECIFIED PRIMARY endpoint
    for "does variant a beat variant b", tested once instead of once per
    task per fraction.

    WHY POOL THIS WAY, NOT PER-PATIENT
    -----------------------------------
    idh/codel/grade have different labelled cohorts (e.g. 282/162/270
    patients on the reduced ablation cohort), so there is no single
    "patient" index shared across all three the way paired_mean15_delta
    pairs within one task. Each task is instead resampled from its OWN
    patient pool, independently, but at the SAME draw index: draw i of the
    bootstrap contains one resample of idh's patients, one of codel's, one
    of grade's, and that draw's pooled statistic is the mean of the three
    per-task deltas. This is a standard fixed-effect, equal-weight
    combination -- every task contributes one number per draw regardless of
    its own n -- and it propagates each task's own sampling uncertainty
    into the final interval, rather than averaging three point estimates
    and discarding their individual uncertainty.

    Report THIS as the headline comparison. The per-task, per-fraction
    breakdown (paired_mean15_delta, Holm-corrected across every cell) is
    legitimate secondary/exploratory reporting, but a claim built by
    scanning 15 cells for the best-looking one is exactly the kind of
    multiplicity a Q1 reviewer will flag -- a single pre-specified pooled
    test does not have that problem.
    """
    per_task = {}
    for t in tasks:
        pa, ya, A = variant_arrays(oof, t, mask_a, combo_mask)
        pb, yb, B = variant_arrays(oof, t, mask_b, combo_mask)
        if not A or not B:
            continue
        common = sorted(set(pa) & set(pb))
        if len(common) < min_common:
            continue
        ia = [pa.index(p) for p in common]
        ib = [pb.index(p) for p in common]
        per_task[t] = {"y": ya[ia], "A": [m[ia] for m in A],
                       "B": [m[ib] for m in B]}
    if not per_task:
        return {}

    def _task_delta(t, idx=None):
        d = per_task[t]
        y, A, B = d["y"], d["A"], d["B"]
        if idx is not None:
            y = y[idx]
            A = [m[idx] for m in A]
            B = [m[idx] for m in B]
        if len(np.unique(y)) < 2:
            return None
        da = np.nanmean([fast_auc(y, m) for m in A])
        db = np.nanmean([fast_auc(y, m) for m in B])
        return da - db

    obs = {t: _task_delta(t) for t in per_task}
    obs = {t: d for t, d in obs.items() if d is not None}
    if not obs:
        return {}
    obs_pooled = float(np.mean(list(obs.values())))

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        draw = []
        for t in per_task:
            n = len(per_task[t]["y"])
            k = rng.integers(0, n, n)
            d = _task_delta(t, k)
            if d is not None:
                draw.append(d)
        if draw:
            diffs.append(float(np.mean(draw)))
    lo, hi = _percentile_ci(diffs)
    diffs = np.asarray(diffs)
    if len(diffs):
        p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
        p = float(min(max(p, 1.0 / (len(diffs) + 1)), 1.0))
    else:
        p = float("nan")
    return {"tasks": list(obs.keys()), "n_tasks": len(obs),
            "per_task_delta": obs, "pooled_delta": obs_pooled,
            "lo": lo, "hi": hi, "p": p}


# ═════════════════════════════════════════════════════════════════════════════
# 4.5 CALIBRATION
# ═════════════════════════════════════════════════════════════════════════════
def expected_calibration_error(y, p, n_bins=10):
    """Equal-width-bin ECE (Guo et al., ICML 2017): the weighted mean
    |accuracy - confidence| across probability bins, using the predicted
    positive-class probability as the confidence score. This is what a
    clinician reading a predicted probability of IDH-mutant, codeleted, or
    LGG cares about directly -- AUC alone says nothing about whether a
    stated 80% actually happens 80% of the time.

    Auto-shrinks the bin count on small inputs rather than returning
    spuriously precise bins with one or two points each; returns nan below
    ~10 points, where no reliability curve is meaningful.
    """
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    n = len(y)
    if n < 10:
        return float("nan")
    if n < n_bins * 5:
        n_bins = max(2, n // 5)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi) if hi >= 1.0 else (p >= lo) & (p < hi)
        if m.sum() == 0:
            continue
        conf = float(p[m].mean())
        acc = float(y[m].mean())
        ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)


def calibration_summary(oof, task, variant_mask, combo_mask=None, n_bins=10,
                        n_boot=C.N_BOOTSTRAP, seed=C.SEED):
    """Patient-level Brier score and ECE for one variant, pooled over the
    15 subsets (or a combo_mask-restricted subset) and repeats the same way
    paired_mean15_delta pools them, with a bootstrap CI on ECE.
    """
    pids, y, mats = variant_arrays(oof, task, variant_mask, combo_mask)
    if not mats:
        return {}
    briers = [float(np.mean((m - y) ** 2)) for m in mats]
    eces = [expected_calibration_error(y, m, n_bins=n_bins) for m in mats]
    rng = np.random.default_rng(seed)
    n = len(y)
    boot_ece = []
    for _ in range(n_boot):
        k = rng.integers(0, n, n)
        yk = y[k]
        if len(np.unique(yk)) < 2:
            continue
        boot_ece.append(float(np.nanmean(
            [expected_calibration_error(yk, m[k], n_bins=n_bins)
             for m in mats])))
    lo, hi = _percentile_ci(boot_ece)
    return {"n": n, "brier": float(np.nanmean(briers)),
            "ece": float(np.nanmean(eces)), "ece_lo": lo, "ece_hi": hi}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, j in enumerate(idx):
        running = max(running, (m - rank) * p[ok][j])
        adj[j] = min(running, 1.0)
    out[ok] = adj
    return out


# ═════════════════════════════════════════════════════════════════════════════
# 5. CONFOUND AUDIT
# ═════════════════════════════════════════════════════════════════════════════
def confound_audit(labels, tasks_cfg, seed=C.SEED):
    """Can scanner metadata alone predict the label?

    Your own script's closing note demands this before the tap/fusion claims
    are made. If manufacturer + field + age + sex reaches AUC 0.75 on grade,
    then part of any imaging AUC is acquisition signature, not tumour biology,
    and the manuscript has to say so.
    """
    rows = []
    meta_cols = [c for c in ["manufacturer", "system", "field", "age", "sex"]
                 if c in labels.columns]
    if not meta_cols:
        return pd.DataFrame(rows)
    sub = labels[meta_cols].copy()
    for c in meta_cols:
        if c in ("age", "field"):
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        else:
            sub[c] = sub[c].astype(str)
    X = pd.get_dummies(sub, dummy_na=False)
    X = X.fillna(-1.0).astype(float).values
    for name, cfg in tasks_cfg.items():
        y = labels[cfg["col"]].values
        m = y >= 0
        if m.sum() < 40 or len(np.unique(y[m])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        try:
            p = cross_val_predict(clf, X[m], y[m], cv=5,
                                  method="predict_proba")[:, 1]
            rows.append({"task": name, "n": int(m.sum()),
                         "metadata_only_auc": fast_auc(y[m].astype(int), p)})
        except Exception as exc:                       # pragma: no cover
            rows.append({"task": name, "n": int(m.sum()),
                         "metadata_only_auc": float("nan"),
                         "error": str(exc)})
    return pd.DataFrame(rows)
