"""Pooled two-cohort evaluation, ALL 15 modality subsets, both models.

    python run_pooled_locked_full.py                          # default
    python run_pooled_locked_full.py --deep-cv                # + deep CV
    python run_pooled_locked_full.py --deep-cv --n-boot 2000  # tighter CIs
    python run_pooled_locked_full.py --restrict-no-stats      # strict cohort
    python run_pooled_locked_full.py --lock-per-site 70 --codel-pos-cap 20

ARMS (all on the same pooled cohort, same lock):
  classical_age    LR on features + age      — the deployable model
  classical_noage  LR on features only       — the imaging-only readout
  age_only         LR on age alone           — the demographic floor
  deep             RadiomicsHead             — the deep model, ALL 15 subsets

FIXES vs the previous version
  1..8. (history: OOF thresholds, stats paths, reindex imputation, cache
     guard, UTSW index shift, deep column for all subsets, deep trained
     once, incremental CSV)
  9. (NEW, ADDITIVE ONLY) Section 6 at the bottom: paired-bootstrap 95% CIs
     for every lock metric (AUC, bAcc, Sens, Spec, PPV, NPV, F1), a CI for
     the Mean15 column, a CI for the dev out-of-fold AUC, and a paper-style
     grid written to CSV (same layout as the EGD sequence-combination
     figure). The training / evaluation pipeline above it is unchanged; the
     only hooks are three lines that keep the lock predictions and OOF
     predictions that were already being computed.
"""
import argparse
import json
import os
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

import ab_config as C
import p2_config as P2
from ab_common import (build_split, load_labels, load_cache, free, fast_auc,
                       full_metrics, fit_thr, make_strata, COMBO_KEYS,
                       _percentile_ci, holm)
from ab_radiomics import gather
from mmtseg_multitask_heads import (usable_tasks, ALL_COMBOS, N_MOD,
                                    MODALITY_NAMES, device)
from rsmtmamba_radiomics import RadiomicsHead, logit_adjustment, masked_la_ce

from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--deep", action="store_true", default=True)
ap.add_argument("--deep-cv", action="store_true",
                help="also train 5 fold heads on dev for OOF dev AUCs and "
                     "OOF-calibrated lock thresholds (deep arm parity with "
                     "the classical arms; adds ~5 trainings of GPU time)")
ap.add_argument("--lock-per-site", type=int, default=60)
ap.add_argument("--codel-pos-cap", type=int, default=20)
ap.add_argument("--restrict-no-stats", action="store_true",
                help="drop patients lacking handcrafted stats BEFORE the "
                     "lock is carved (backs up + re-carves a stale lock). "
                     "Default keeps them as mean-imputed NaN rows.")
# ── additive (section 6 only) ──
ap.add_argument("--n-boot", type=int, default=1000,
                help="bootstrap replicates for the 95%% CIs (section 6)")
ap.add_argument("--table-arm", default="deep",
                choices=["deep", "classical_age", "classical_noage",
                         "age_only", "all"],
                help="which arm(s) to print to the console (CSVs are always "
                     "written for every arm that ran)")
args = ap.parse_args()

UTSW_DIR = Path.home() / "projects/UTSW_MMTSeg_Preprocessed"


def first_existing(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


# per-subset handcrafted stats (15 combos per patient) — candidate lists,
# first existing wins; the resolved paths are printed in section 1
EGD_STATS_15_CANDIDATES = [
    str(Path.home() / "ft_ablation/phase2/baseline_features/handcrafted_pred_15.csv"),
    "./Updated_ft_ablation/phase2/baseline_features/handcrafted_pred_15.csv",
    "./ft_ablation/phase2/baseline_features/handcrafted_pred_15.csv",
]
UTSW_STATS_15_CANDIDATES = [
    "./ft_ablation_utsw_ext/results/utsw_stats_15.csv",
]
# 1111-only fallbacks
EGD_STATS_1111 = os.path.join(P2.P2_FEAT, "handcrafted_pred.csv")
UTSW_STATS_1111 = "./ft_ablation_utsw_ext/results/utsw_stats_1111.csv"

CACHE_E = os.path.join(C.CACHE_ROOT, "f000_r0")
CACHE_U = "./ft_ablation_utsw/caches/f000_r0"
LOCK_JSON = "./pooled_results/lock_ids.json"
OUT = "./pooled_results_full"
os.makedirs(OUT, exist_ok=True)

MODS_LABEL = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2",
              "1100": "F+Tc", "1010": "F+T1", "1001": "F+T2",
              "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2",
              "1110": "F+Tc+T1", "1101": "F+Tc+T2", "1011": "F+T1+T2",
              "0111": "Tc+T1+T2", "1111": "ALL4"}
TASKS_ORDER = ('idh', 'codel', 'grade')
BASE_STATS = [f"{m}_{s}" for m in MODALITY_NAMES for s in ("mean", "std", "p50")]
RATIO_COLS = [f"ratio_{MODALITY_NAMES[a]}_{MODALITY_NAMES[b]}"
             for a, b in ((1, 0), (1, 2), (1, 3), (0, 3))]


# ═════════════════════════════════════════════════════════════════════════════
# 1. COHORT ASSEMBLY + STATS RECONCILIATION + LOCK
# ═════════════════════════════════════════════════════════════════════════════
egd_split = build_split()
ids_e = egd_split["cls_ids"]
lab_e = (load_labels()[lambda d: d.patient_id.isin(ids_e)]
         .set_index("patient_id").loc[ids_e])
with open("./ft_ablation_utsw/split.json") as f:
    ids_u = json.load(f)["cls_ids"]
lab_u = (pd.read_csv(os.path.join(UTSW_DIR, "labels.csv"),
                     dtype={"patient_id": str})
         .set_index("patient_id").loc[ids_u])
tasks = usable_tasks(lab_e.reset_index())
ids = ids_e + ids_u
site = np.array([0] * len(ids_e) + [1] * len(ids_u))
y = {t: pd.concat([lab_e[c["col"]], lab_u[c["col"]]])
      .values.astype(int) for t, c in tasks.items()}
age_all = pd.concat([pd.to_numeric(lab_e["age"], errors="coerce"),
                   pd.to_numeric(lab_u["age"], errors="coerce")]).values

print(f"pooled: {len(ids)} patients (EGD {len(ids_e)} + UTSW {len(ids_u)})")

# ── resolve stats files + reconcile coverage BEFORE the lock is touched ────
egd15 = first_existing(EGD_STATS_15_CANDIDATES)
utsw15 = first_existing(UTSW_STATS_15_CANDIDATES)
if egd15 and utsw15:
    egd_stats_path, utsw_stats_path, use_15 = egd15, utsw15, True
else:
    egd_stats_path, utsw_stats_path, use_15 = EGD_STATS_1111, UTSW_STATS_1111, False
    print("  [warn] 15-subset stats not found — falling back to 1111 only")
    print(f"    EGD candidates : {EGD_STATS_15_CANDIDATES}")
    print(f"    UTSW candidates: {UTSW_STATS_15_CANDIDATES}")
print(f"  stats resolved: EGD={egd_stats_path}")
print(f"                  UTSW={utsw_stats_path}")


def _pids(path):
    return set(pd.read_csv(path, usecols=["pid"], dtype={"pid": str})["pid"])


miss_e = [p for p in ids_e if p not in _pids(egd_stats_path)]
miss_u = [p for p in ids_u if p not in _pids(utsw_stats_path)]
n_stats_missing = len(miss_e) + len(miss_u)
lock_recarved = False
if n_stats_missing:
    with open(os.path.join(OUT, "missing_stats_pids.json"), "w") as f:
        json.dump({"egd": sorted(miss_e), "utsw": sorted(miss_u),
                   "policy": ("restrict" if args.restrict_no_stats
                              else "impute")}, f, indent=1)
    print(f"  [warn] {n_stats_missing} patients have no handcrafted stats "
          f"(EGD {len(miss_e)}, UTSW {len(miss_u)})")
    print(f"         pids saved -> {OUT}/missing_stats_pids.json "
          f"(rerun the stats builder on these to recover them)")
    if args.restrict_no_stats:
        print("  [restrict] dropping them BEFORE the lock is touched")
        drop_e, drop_u = set(miss_e), set(miss_u)
        ids_e = [p for p in ids_e if p not in drop_e]
        ids_u = [p for p in ids_u if p not in drop_u]
        lab_e, lab_u = lab_e.loc[ids_e], lab_u.loc[ids_u]
        ids = ids_e + ids_u
        site = np.array([0] * len(ids_e) + [1] * len(ids_u))
        y = {t: pd.concat([lab_e[c["col"]], lab_u[c["col"]]])
              .values.astype(int) for t, c in tasks.items()}
        age_all = pd.concat([pd.to_numeric(lab_e["age"], errors="coerce"),
                             pd.to_numeric(lab_u["age"], errors="coerce")]).values
        n_stats_missing = 0
        print(f"  cohort restricted: {len(ids)} patients "
              f"(EGD {len(ids_e)} + UTSW {len(ids_u)})")
    else:
        print("  [impute] keeping them as all-NaN feature rows "
              "(mean-imputed; intercept-only imaging predictions — "
              "classical_noage is diluted, see run end)")
n_imputed = n_stats_missing  # >0 only under the keep/impute policy

# lock
lock_ids = None
if os.path.exists(LOCK_JSON):
    with open(LOCK_JSON) as f:
        lock_ids = set(json.load(f))
    stale = lock_ids - set(ids)
    if stale:
        print(f"  [warn] existing lock references {len(stale)} patients "
              f"dropped for missing stats -> backing up, re-carving")
        print("         this is a NEW test set — disclose it; pass your "
              "original --lock-per-site/--codel-pos-cap to keep its size")
        os.replace(LOCK_JSON, LOCK_JSON + ".pre_restriction.bak")
        lock_ids, lock_recarved = None, True
if lock_ids is None:
    rng = np.random.default_rng(C.SEED)
    strata = make_strata(pd.concat([lab_e.reset_index(drop=True),
                                    lab_u.reset_index(drop=True)]), tasks)
    strata = strata + site * 10
    lock = []
    for s in range(2):
        idx_s = np.where(site == s)[0]
        for g in (0, 1):
            gidx = idx_s[(y["grade"][idx_s] == g)]
            k = min(len(gidx), args.lock_per_site // 2)
            if k:
                lock.extend(rng.choice(gidx, k, replace=False).tolist())
        cpos = np.where((site == s) & (y["codel"] == 1))[0]
        take = min(len(cpos), args.codel_pos_cap // 2)
        already = set(lock)
        cpos = [i for i in cpos if i not in already]
        if take and len(cpos):
            lock.extend(rng.choice(cpos, take, replace=False).tolist())
    lock_ids = set(ids[i] for i in lock)
    with open(LOCK_JSON, "w") as f:
        json.dump(sorted(lock_ids), f)
    print(f"lock carved: {len(lock_ids)} patients (seeded, frozen)")
lock_mask = np.array([p in lock_ids for p in ids])
dev = np.where(~lock_mask)[0]
lock = np.where(lock_mask)[0]
strata_all = make_strata(pd.concat([lab_e.reset_index(drop=True),
                                    lab_u.reset_index(drop=True)]), tasks)
strata_all = strata_all + site * 10
folds = list(StratifiedKFold(5, shuffle=True,
                             random_state=C.SEED).split(dev, strata_all[dev]))

print("\n  SPLIT AUDIT")
if n_imputed or lock_recarved:
    print(f"  [run flags] imputed_rows={n_imputed}  "
          f"lock_recarved={lock_recarved}")
for name, m in (("dev", dev), ("lock", lock)):
    print(f"  {name}: n={len(m)}  EGD={int((site[m]==0).sum())} "
          f"UTSW={int((site[m]==1).sum())}")
    for t in tasks:
        v = y[t][m]
        v = v[v >= 0]
        print(f"    {t:<6} labelled={len(v):>4}  "
              f"counts={np.bincount(v, minlength=2).tolist()}")


# ═════════════════════════════════════════════════════════════════════════════
# 2. FEATURE MATRICES (per-subset, with/without age)
# ═════════════════════════════════════════════════════════════════════════════
def load_subset_stats():
    """Per-patient per-subset handcrafted stats, pooled across cohorts.
    Paths were resolved in section 1 (so coverage could be reconciled
    with the cohort BEFORE the lock was touched). Uses the 15-subset
    files if both exist; falls back to 1111-only. .reindex() (not .loc)
    so a pid absent from the file becomes an all-NaN row, not a
    KeyError."""
    if use_15:
        eg = pd.read_csv(egd_stats_path, dtype={"pid": str, "combo": str})
        eg["combo"] = eg["combo"].astype(str).str.zfill(4)
        ut = pd.read_csv(utsw_stats_path, dtype={"pid": str, "combo": str})
        ut["combo"] = ut["combo"].astype(str).str.zfill(4)
        eg = eg[eg.pid.isin(set(ids_e))]
        ut = ut[ut.pid.isin(set(ids_u))]
        print(f"  EGD stats: {len(eg)} rows, {eg.combo.nunique()} combos")
        print(f"  UTSW stats: {len(ut)} rows, {ut.combo.nunique()} combos")
        return pd.concat([eg, ut], ignore_index=True), True
    eg = pd.read_csv(egd_stats_path, dtype={"pid": str}).set_index("pid") \
           .reindex(ids_e).reset_index()
    ut = pd.read_csv(utsw_stats_path, dtype={"pid": str}).set_index("pid") \
           .reindex(ids_u).reset_index()
    eg["combo"], ut["combo"] = "1111", "1111"
    return pd.concat([eg, ut], ignore_index=True), False

stats_df, has_15 = load_subset_stats()
print(f"  handcrafted stats loaded: {'ALL 15 subsets' if has_15 else '1111 only'}")

# The columns that carry signal (exclude metadata/availability columns)
META_COLS = {"pid", "combo", "mask_vox", "et_frac", "et_present"}


def features_for(combo_key, with_age=True):
    """Feature matrix for one modality subset, aligned to `ids` order.
    Absent modalities' stats are already NaN (blinded by the builder);
    patients missing from the stats file entirely are all-NaN rows that
    lr_eval mean-imputes. Only non-all-NaN columns are kept."""
    sub = stats_df[stats_df.combo == combo_key].set_index("pid")
    if sub.empty:
        return None
    # select only the feature columns (not metadata)
    feat_cols = [c for c in sub.columns if c not in META_COLS]
    # reindex (not .loc): a pid absent from the stats file becomes an
    # all-NaN row instead of a KeyError
    vals = sub.reindex(ids)[feat_cols]
    # drop columns that are entirely NaN for this combo (absent modalities)
    keep_cols = [c for c in feat_cols if vals[c].notna().any()]
    X_sub = vals[keep_cols].values.astype(float)
    # append availability vector
    d = np.tile(np.array([1.0 if combo_key[m] == "1" else 0.0
                        for m in range(N_MOD)]
               + [combo_key.count("1") / 4.0]), (len(ids), 1))
    X_sub = np.column_stack([X_sub, d])
    if with_age:
        X_sub = np.column_stack([X_sub, age_all])
    return X_sub


def age_only_matrix():
    return age_all.reshape(-1, 1)


# ═════════════════════════════════════════════════════════════════════════════
# 3. CLASSICAL ARMS: per-subset evaluation
# ═════════════════════════════════════════════════════════════════════════════
def lr_eval(Xtr, ytr, Xte, yte, thr=0.5):
    """Fit balanced LR on labelled train rows; AUC on labelled test rows.
    Returns (auc, (probs, y_true, thr)) with probs/y_true aligned to the
    LABELLED test rows. `thr` is chosen by the CALLER (e.g. from
    out-of-fold dev predictions) — it is never fit on these test rows.
    NaNs are mean-imputed with train statistics."""
    mu = np.nanmean(Xtr, 0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.nanstd(Xtr, 0)
    sd = np.where(np.isnan(sd) | (sd < 1e-9), 1.0, sd)
    Z = lambda M: (np.where(np.isnan(M), mu, M) - mu) / sd
    li = np.where(ytr >= 0)[0]
    if len(li) < 20:
        return float("nan"), None
    best_c, best_a = 1.0, -1.0
    if len(li) > 40:
        itr, iva = train_test_split(li, test_size=0.2,
                                    stratify=ytr[li], random_state=0)
        for c in (0.01, 0.1, 1.0, 10.0):
            try:
                clf = LogisticRegression(C=c, max_iter=2000,
                                       class_weight="balanced")
                clf.fit(Z(Xtr)[itr], ytr[itr])
                a = fast_auc(ytr[iva],
                            clf.predict_proba(Z(Xtr)[iva])[:, 1])
                if a == a and a > best_a:
                    best_a, best_c = a, c
            except Exception:
                continue
    clf = LogisticRegression(C=best_c, max_iter=2000,
                         class_weight="balanced")
    clf.fit(Z(Xtr)[li], ytr[li])
    te = yte >= 0
    if te.sum() < 10 or len(np.unique(yte[te])) < 2:
        return float("nan"), None
    pr = clf.predict_proba(Z(Xte)[te])[:, 1]
    return fast_auc(yte[te], pr), (pr, yte[te], thr)


# ═════════════════════════════════════════════════════════════════════════════
# 4. DEEP ARM
# ═════════════════════════════════════════════════════════════════════════════
if args.deep:
    cache_e = load_cache(CACHE_E, ids_e)
    cache_u = load_cache(CACHE_U, ids_u)
    ne = len(ids_e)

    # guard: train_deep/eval_deep index the caches by patient POSITION, so
    # a cache holding a different patient count than the cohort would pair
    # features with the wrong labels silently
    for _nm, _cch, _n_exp in (("EGD", cache_e, len(ids_e)),
                              ("UTSW", cache_u, len(ids_u))):
        try:
            _n_got = len(_cch["f_en"])
        except Exception:
            continue
        if _n_got != _n_exp:
            raise RuntimeError(
                f"{_nm} deep cache holds {_n_got} patients but the cohort "
                f"has {_n_exp}: positional indexing in train_deep/eval_deep "
                f"would silently misalign labels. Rebuild the cache, or "
                f"check how --restrict-no-stats interacted with it.")
    print(f"  deep caches OK: EGD={len(ids_e)} UTSW={len(ids_u)}")

    def train_deep(idx, epochs=40):
        torch.manual_seed(C.SEED)
        rng = np.random.default_rng(C.SEED)
        head = RadiomicsHead(tasks, use_mcfl=False).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=C.LR, weight_decay=C.WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        adj = {t: logit_adjustment(y[t][idx][y[t][idx] >= 0], c["n"])
               for t, c in tasks.items()}
        for ep in range(epochs):
            head.train()
            perm = rng.permutation(len(idx))
            for b0 in range(0, len(perm), C.BS):
                sel = idx[perm[b0:b0 + C.BS]]
                # TWO INDEX SPACES: sel comes from the POOLED cohort
                # (EGD = 0..ne-1, UTSW = ne..). The per-cohort caches are
                # LOCAL (cache_u rows 0..len(ids_u)-1). ie needs no shift
                # (EGD sits first in the pooled order); iu MUST be shifted
                # by -ne.
                ie = np.array([i for i in sel if i < ne], dtype=int)
                iu = np.array([i - ne for i in sel if i >= ne], dtype=int)
                ck = rng.integers(0, len(ALL_COMBOS), size=len(sel))
                cke, cku = ck[:len(ie)], ck[len(ie):]
                feats = {k: torch.cat(
                    ([gather(cache_e[k], ie, cke)] if len(ie) else [])
                    + ([gather(cache_u[k], iu, cku)] if len(iu) else []), 0)
                    for k in ("f_en", "seg_feat", "seg_pred")}
                delta = torch.tensor([ALL_COMBOS[k] for k in ck],
                                   dtype=torch.float32, device=device)
                out, pre = head(feats["f_en"], feats["seg_feat"],
                               feats["seg_pred"], delta)
                loss, cnt = torch.zeros((), device=device), 0
                for t in tasks:
                    # labels in the same row order as feats: [EGD..., UTSW...]
                    # (ne + iu maps the LOCAL UTSW index back to pooled)
                    yt = np.concatenate(
                        [y[t][ie] if len(ie) else [],
                         y[t][ne + iu] if len(iu) else []])
                    tgt = torch.tensor(yt, dtype=torch.long, device=device)
                    for o, w in ((out[t], 1.0), (pre[t], C.W_AUX)):
                        l = masked_la_ce(o, tgt, adj[t])
                        if l is not None:
                            loss = loss + w * l
                    cnt += 1
                if cnt == 0:
                    continue
                (loss / cnt).backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            sched.step()
        return head

    @torch.no_grad()
    def eval_deep(head, idx, combo_key="1111"):
        """Predictions for every patient in `idx` at ONE modality subset.
        The caches hold all 15 subsets per patient (train_deep samples a
        random subset every batch), so any combo in COMBO_KEYS can be
        requested; the availability vector `delta` must match the subset
        (this was previously hardcoded to 1111/ones, which is why the
        summary table's deep column was empty for all other subsets)."""
        head.eval()
        k = COMBO_KEYS.index(combo_key)
        ckv = np.full(1, k)
        delta = torch.tensor([ALL_COMBOS[k]], dtype=torch.float32,
                             device=device)
        probs = {t: [] for t in tasks}
        for i in idx:
            cache = cache_e if i < ne else cache_u
            li = i if i < ne else i - ne
            out, _ = head(gather(cache["f_en"], np.array([li]), ckv),
                          gather(cache["seg_feat"], np.array([li]), ckv),
                          gather(cache["seg_pred"], np.array([li]), ckv),
                          delta)
            for t in tasks:
                probs[t].append(float(F.softmax(out[t], 1)[0, 1]))
        return probs


# ═════════════════════════════════════════════════════════════════════════════
# 5. MAIN EVALUATION LOOP
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 100)
print("  POOLED LOCKED — ALL SUBSETS, CLASSICAL (age/no-age) + DEEP")
print("=" * 100)

combos_to_eval = sorted(stats_df.combo.unique()) if has_15 else ["1111"]
combos_deep = [c for c in combos_to_eval if c in COMBO_KEYS]
if args.deep and len(combos_deep) != len(combos_to_eval):
    print(f"  [warn] deep arm skips combos not in COMBO_KEYS: "
          f"{[c for c in combos_to_eval if c not in COMBO_KEYS]}")

# ── DEEP ARM: all training happens up front ────────────────────────────────
# The multitask head covers all three tasks, so ONE training on dev serves
# every task (the previous version retrained the identical head once per
# task — same seeds, same numbers, 3x the GPU time). With --deep-cv, five
# fold heads are trained first to produce out-of-fold dev predictions for
# cv_auc and lock-threshold calibration (classical-arm parity); without it,
# deep lock metrics use thr=0.5 exactly as before.
deep_lock_probs, deep_oof = {}, {}
if args.deep and combos_deep:
    t0 = time.time()
    if args.deep_cv:
        deep_oof = {(t, c): np.full(len(dev), np.nan)
                    for t in tasks for c in combos_deep}
        for f, (tr_d, va_d) in enumerate(folds):
            tf = time.time()
            hf = train_deep(dev[tr_d])
            for c in combos_deep:
                pr = eval_deep(hf, dev[va_d], c)
                for t in tasks:
                    msk = y[t][dev[va_d]] >= 0
                    deep_oof[(t, c)][va_d[msk]] = np.array(pr[t])[msk]
            del hf
            free()
            print(f"  [deep-cv] fold {f + 1}/{len(folds)} trained "
                  f"({time.time() - tf:.0f}s)")
    print(f"  [deep] training final head on {len(dev)} dev patients ...")
    head = train_deep(dev)
    deep_lock_probs = {c: eval_deep(head, lock, c) for c in combos_deep}
    print(f"  [deep] trained + lock predictions for {len(combos_deep)} "
          f"subsets in {time.time() - t0:.0f}s")

all_recs = []
# ── HOOK (section 6 only): keep predictions that are computed anyway ──────
lock_store = {}   # (task, combo, arm) -> (y_true, prob, thr)   lock rows
oof_store = {}    # (task, combo, arm) -> OOF probs over `dev` (NaN = unlabelled)

for task in TASKS_ORDER:
    if task not in tasks:
        continue
    print(f"\n{'─'*100}")
    print(f"  {task.upper()}")
    print(f"{'─'*100}")

    for combo_key in combos_to_eval:
        X_age = features_for(combo_key, with_age=True)
        X_noage = features_for(combo_key, with_age=False)
        X_age_only = age_only_matrix()

        for arm_name, X_arm in (
                ("classical_age", X_age),
                ("classical_noage", X_noage),
                ("age_only", X_age_only)):
            if X_arm is None:
                continue
            # CV (+ out-of-fold dev predictions for threshold calibration)
            cv_aucs = []
            oof = np.full(len(dev), np.nan)
            for tr_d, va_d in folds:
                tr, va = dev[tr_d], dev[va_d]
                a, det = lr_eval(X_arm[tr], y[task][tr], X_arm[va], y[task][va])
                cv_aucs.append(a)
                if det is not None:
                    lab_mask = y[task][va] >= 0
                    oof[va_d[lab_mask]] = det[0]
            cv_auc = float(np.nanmean(cv_aucs))

            # lock threshold: fit on OOF dev predictions, never on lock rows
            lock_thr = 0.5
            mm = ~np.isnan(oof)
            if mm.sum() > 20 and len(np.unique(y[task][dev][mm])) == 2:
                lock_thr = float(fit_thr(y[task][dev][mm], oof[mm]))

            # LOCK
            lock_auc, lock_detail = lr_eval(
                X_arm[dev], y[task][dev], X_arm[lock], y[task][lock],
                thr=lock_thr)
            met = {}
            if lock_detail is not None:
                pr, yy, thr = lock_detail
                met = full_metrics(yy.astype(int), pr, thr)
                # HOOK
                lock_store[(task, combo_key, arm_name)] = (
                    yy.astype(int), np.asarray(pr, float), float(thr))
            oof_store[(task, combo_key, arm_name)] = oof.copy()  # HOOK

            rec = {"task": task, "combo": combo_key,
                   "mods": MODS_LABEL.get(combo_key, ""),
                   "arm": arm_name,
                   "cv_auc": cv_auc, "lock_auc": lock_auc,
                   "n_imputed": int(n_imputed),
                   **{k: met.get(k, np.nan) for k in
                      ("bacc","sens","spec","ppv","npv","f1")}}
            all_recs.append(rec)
            if lock_detail is not None:
                print(f"  {combo_key:<7}{MODS_LABEL.get(combo_key,''):<10}"
                      f"[{arm_name:<16}] CV={cv_auc:.3f}  "
                      f"LOCK={lock_auc:.3f}  "
                      f"bAcc={met['bacc']*100:.1f}%  "
                      f"Sens={met['sens']*100:.1f}%  "
                      f"Spec={met['spec']*100:.1f}%")

        # deep arm at THIS subset (head trained above, probs precomputed)
        if combo_key in deep_lock_probs:
            m = y[task][lock] >= 0
            yy = y[task][lock][m].astype(int)
            pp = np.array(deep_lock_probs[combo_key][task])[m]
            a = (fast_auc(yy, pp)
                 if (len(np.unique(yy)) == 2 and m.sum() >= 10)
                 else float("nan"))
            cv_auc, thr = np.nan, 0.5
            if args.deep_cv:
                od = deep_oof[(task, combo_key)]
                mm = ~np.isnan(od)
                if mm.sum() > 20 and len(np.unique(y[task][dev][mm])) == 2:
                    cv_auc = fast_auc(y[task][dev][mm], od[mm])
                    thr = float(fit_thr(y[task][dev][mm], od[mm]))
                oof_store[(task, combo_key, "deep")] = od.copy()  # HOOK
            met = full_metrics(yy, pp, thr)
            lock_store[(task, combo_key, "deep")] = (          # HOOK
                yy, np.asarray(pp, float), float(thr))
            rec = {"task": task, "combo": combo_key,
                   "mods": MODS_LABEL.get(combo_key, ""),
                   "arm": "deep",
                   "cv_auc": cv_auc, "lock_auc": a,
                   "n_imputed": 0,   # deep arm uses the caches — full coverage
                   **{k: met.get(k, np.nan) for k in
                      ("bacc","sens","spec","ppv","npv","f1")}}
            all_recs.append(rec)
            cv_str = f"{cv_auc:.3f}" if cv_auc == cv_auc else " --  "
            print(f"  {combo_key:<7}{MODS_LABEL.get(combo_key,''):<10}"
                  f"[{'deep':<16}] CV={cv_str}  "
                  f"LOCK={a:.3f}  "
                  f"bAcc={met['bacc']*100:.1f}%  "
                  f"Sens={met['sens']*100:.1f}%  "
                  f"Spec={met['spec']*100:.1f}%")

    # incremental save: a crash in a later task keeps finished tasks
    pd.DataFrame(all_recs).to_csv(
        os.path.join(OUT, "pooled_locked_all_subsets.csv"), index=False)

if args.deep and combos_deep:
    del head
    free()

# save
df = pd.DataFrame(all_recs)
df.to_csv(os.path.join(OUT, "pooled_locked_all_subsets.csv"), index=False)
print(f"\n  → {OUT}/pooled_locked_all_subsets.csv")

meta = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "stats_15_subsets": bool(has_15),
    "egd_stats": str(egd_stats_path), "utsw_stats": str(utsw_stats_path),
    "restrict_no_stats": bool(args.restrict_no_stats),
    "n_imputed_rows": int(n_imputed),
    "lock_recarved": bool(lock_recarved),
    "deep_cv": bool(args.deep_cv),
    "n_deep_subsets": len(combos_deep),
    "n_pooled": len(ids), "n_egd": len(ids_e), "n_utsw": len(ids_u),
    "n_dev": int(len(dev)), "n_lock": int(len(lock)),
    "lock_per_site": args.lock_per_site,
    "codel_pos_cap": args.codel_pos_cap,
    "n_boot": args.n_boot,
    "seed": C.SEED,
}
with open(os.path.join(OUT, "run_meta.json"), "w") as f:
    json.dump(meta, f, indent=1)
print(f"  → {OUT}/run_meta.json")

# summary pivot
print("\n" + "=" * 100)
print("  SUMMARY — LOCKED AUC by arm and combo")
print("=" * 100)
for task in TASKS_ORDER:
    if task not in tasks:
        continue
    sub = df[df.task == task]
    if sub.empty:
        continue
    print(f"\n  {task.upper()}")
    print(f"  {'combo':<7}{'mods':<10}", end="")
    for arm in ("classical_age", "classical_noage", "age_only", "deep"):
        print(f"{arm:>18}", end="")
    print()
    for combo in sorted(sub.combo.unique()):
        sc = sub[sub.combo == combo]
        print(f"  {combo:<7}{MODS_LABEL.get(combo,''):<10}", end="")
        for arm in ("classical_age", "classical_noage", "age_only", "deep"):
            v = sc[sc.arm == arm]
            print(f"{v['lock_auc'].iloc[0] if len(v) else np.nan:>18.3f}", end="")
        print()

print("\n  [reading] classical_noage vs age_only gap = imaging increment")
print("  classical_age vs classical_noage gap = age complementarity")
print("  deep vs classical_age gap = deep model's remaining value")
print("  deep vs classical_noage = deep vs handcrafted imaging, age-free")
if n_imputed:
    print(f"\n  [caution] {n_imputed} patients had NO handcrafted stats and were")
    print("  mean-imputed (intercept-only imaging predictions). classical_noage")
    print("  AUCs are diluted toward 0.5 by them. Regenerate stats for the pids")
    print("  in missing_stats_pids.json (then rerun), or rerun with")
    print("  --restrict-no-stats, before reporting these numbers.")


# ═════════════════════════════════════════════════════════════════════════════
# 6. (ADDITIVE) BOOTSTRAP 95% CIs + PAPER-STYLE GRID
#    Reads only: df, lock_store, oof_store, y, dev, tasks, combos_to_eval.
#    Nothing above is modified by this block.
#
#    CI method: stratified (by class) percentile bootstrap over the labelled
#    lock patients. The SAME resampled patient indices are shared by every
#    combo and every arm within a task (paired), so Mean15 gets a proper CI
#    (mean over the 15 combos computed inside each replicate) rather than an
#    average of marginal CIs. Thresholds are held fixed at the OOF-calibrated
#    values (deep: 0.5 without --deep-cv), i.e. only test-set sampling
#    variability is captured, not training / threshold-fitting variability.
# ═════════════════════════════════════════════════════════════════════════════
METRICS = [("auc", "AUC"), ("bacc", "bAcc %"), ("sens", "Sens %"),
           ("spec", "Spec %"), ("ppv", "PPV %"), ("npv", "NPV %"),
           ("f1", "F1 %")]
MKEYS = [k for k, _ in METRICS]
ARMS_ALL = ("deep", "classical_age", "classical_noage", "age_only")
TASK_TITLE = {"idh": "IDH", "codel": "CODEL", "grade": "GRADE"}
SEQ_ROWS = ["FLAIR", "T1ce", "T1", "T2"]
GRID_ORDER = [k for k in MODS_LABEL if k in combos_to_eval]
N_BOOT = int(args.n_boot)


def _auc_rank(yv, p):
    n1 = int((yv == 1).sum())
    n0 = len(yv) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[yv == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def _metric_vec(yv, p, thr):
    """[auc, bacc, sens, spec, ppv, npv, f1] as fractions (NaN if undefined)."""
    pred = p >= thr
    pos = yv == 1
    tp = int((pred & pos).sum())
    fn = int((~pred & pos).sum())
    fp = int((pred & ~pos).sum())
    tn = int((~pred & ~pos).sum())
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return np.array([_auc_rank(yv, p), (sens + spec) / 2.0,
                     sens, spec, ppv, npv, f1])


def _strat_boot_idx(yv, B, rng):
    pos, neg = np.where(yv == 1)[0], np.where(yv == 0)[0]
    return np.concatenate([rng.choice(pos, (B, len(pos))),
                           rng.choice(neg, (B, len(neg)))], axis=1)


def _pct(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(a, [2.5, 97.5], axis=axis)


print("\n" + "=" * 100)
print(f"  BOOTSTRAP 95% CIs  ({N_BOOT} stratified replicates, paired across "
      f"combos/arms)")
print("=" * 100)

rng_b = np.random.default_rng(C.SEED + 1)
point = {}
for r in df.itertuples():
    point[(r.task, r.arm, r.combo)] = {
        "auc": r.lock_auc, "bacc": r.bacc, "sens": r.sens,
        "spec": r.spec, "ppv": r.ppv, "npv": r.npv, "f1": r.f1}

boot_idx, n_lab = {}, {}
ci = {}          # (task, arm, combo|"MEAN") -> (lo[7], hi[7])
mean_pt = {}     # (task, arm) -> point Mean15 vector
for task in TASKS_ORDER:
    if task not in tasks:
        continue
    for arm in ARMS_ALL:
        keys = [(task, c, arm) for c in combos_to_eval
                if (task, c, arm) in lock_store]
        if not keys:
            continue
        yref = lock_store[keys[0]][0]
        if len(np.unique(yref)) < 2:
            continue
        if task not in boot_idx:
            boot_idx[task] = _strat_boot_idx(yref, N_BOOT, rng_b)
            n_lab[task] = (len(yref), int((yref == 1).sum()))
        bi = boot_idx[task]
        per_combo = []
        for k in keys:
            yv, p, thr = lock_store[k]
            if not np.array_equal(yv, yref):
                print(f"  [warn] {k}: labelled lock rows differ from the "
                      f"task reference — skipped for CI")
                continue
            bt = np.array([_metric_vec(yv[b], p[b], thr) for b in bi])
            lo, hi = _pct(bt)
            ci[(task, arm, k[1])] = (lo, hi)
            per_combo.append((k[1], bt))
        if per_combo:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stack = np.stack([b for _, b in per_combo])     # (C, B, 7)
                mboot = np.nanmean(stack, axis=0)               # (B, 7)
            ci[(task, arm, "MEAN")] = tuple(_pct(mboot))
            pts = np.array([[point[(task, arm, c)][m] for m in MKEYS]
                            for c, _ in per_combo], float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean_pt[(task, arm)] = np.nanmean(pts, axis=0)

# ── dev out-of-fold AUC CI (pooled OOF predictions) ───────────────────────
oof_ci = {}
for (task, combo, arm), od in oof_store.items():
    mm = ~np.isnan(od)
    yd = y[task][dev][mm]
    if mm.sum() < 20 or len(np.unique(yd)) < 2:
        continue
    pe = od[mm]
    bi = _strat_boot_idx(yd, N_BOOT, rng_b)
    ba = np.array([_auc_rank(yd[b], pe[b]) for b in bi])
    lo, hi = _pct(ba)
    oof_ci[(task, combo, arm)] = (_auc_rank(yd, pe), float(lo), float(hi))


# ── long (numeric) CSV: one row per task/arm/combo/metric ─────────────────
long_rows = []
for (task, arm, combo), (lo, hi) in ci.items():
    for j, mk in enumerate(MKEYS):
        pv = (mean_pt[(task, arm)][j] if combo == "MEAN"
              else point[(task, arm, combo)][mk])
        long_rows.append({
            "task": task, "arm": arm,
            "combo": "Mean" + str(len(GRID_ORDER)) if combo == "MEAN" else combo,
            "mods": "" if combo == "MEAN" else MODS_LABEL.get(combo, ""),
            "n_lock_labelled": n_lab[task][0], "n_lock_pos": n_lab[task][1],
            "metric": mk, "value": pv, "ci_lo": lo[j], "ci_hi": hi[j],
            "n_boot": N_BOOT})
for (task, combo, arm), (pv, lo, hi) in oof_ci.items():
    long_rows.append({
        "task": task, "arm": arm, "combo": combo,
        "mods": MODS_LABEL.get(combo, ""),
        "n_lock_labelled": n_lab.get(task, (np.nan, np.nan))[0],
        "n_lock_pos": n_lab.get(task, (np.nan, np.nan))[1],
        "metric": "dev_oof_auc", "value": pv, "ci_lo": lo, "ci_hi": hi,
        "n_boot": N_BOOT})
long_df = pd.DataFrame(long_rows)
long_df.to_csv(os.path.join(OUT, "pooled_locked_ci_long.csv"), index=False)
print(f"  → {OUT}/pooled_locked_ci_long.csv   (numeric, with ci_lo / ci_hi)")


# ── paper-style grid (same layout as the EGD sequence-combination figure) ──
def _fmt(mk, v, lo=None, hi=None):
    if v is None or v != v:
        return ""
    if mk == "auc":
        s = f"{v:.3f}"
        return s if lo is None else f"{s} [{lo:.3f}, {hi:.3f}]"
    s = f"{v * 100:.1f}"
    return s if lo is None else f"{s} [{lo * 100:.1f}, {hi * 100:.1f}]"


def build_grid(arm, with_ci):
    mean_name = f"Mean{len(GRID_ORDER)}"
    cols = ["Task", "Metric"] + [MODS_LABEL[c] for c in GRID_ORDER] + [mean_name]
    rows = []
    # header block: filled / empty dot per sequence, exactly like the figure
    for si, sname in enumerate(SEQ_ROWS):
        rows.append(["", sname]
                    + ["●" if c[si] == "1" else "○" for c in GRID_ORDER] + [""])
    for task in TASKS_ORDER:
        if task not in tasks or (task, arm) not in mean_pt:
            continue
        tname = f"{TASK_TITLE[task]} (n={n_lab[task][0]})"
        for j, (mk, mlabel) in enumerate(METRICS):
            row = [tname, mlabel]
            for c in GRID_ORDER:
                pv = point.get((task, arm, c), {}).get(mk)
                if with_ci and (task, arm, c) in ci:
                    lo, hi = ci[(task, arm, c)]
                    row.append(_fmt(mk, pv, lo[j], hi[j]))
                else:
                    row.append(_fmt(mk, pv))
            if with_ci and (task, arm, "MEAN") in ci:
                lo, hi = ci[(task, arm, "MEAN")]
                row.append(_fmt(mk, mean_pt[(task, arm)][j], lo[j], hi[j]))
            else:
                row.append(_fmt(mk, mean_pt[(task, arm)][j]))
            rows.append(row)
    return pd.DataFrame(rows, columns=cols)


arms_ran = [a for a in ARMS_ALL if any(k[2] == a for k in lock_store)]
for arm in arms_ran:
    g_pt = build_grid(arm, with_ci=False)
    g_ci = build_grid(arm, with_ci=True)
    # utf-8-sig so Excel shows ●/○ correctly
    g_pt.to_csv(os.path.join(OUT, f"table_{arm}.csv"),
                index=False, encoding="utf-8-sig")
    g_ci.to_csv(os.path.join(OUT, f"table_{arm}_ci.csv"),
                index=False, encoding="utf-8-sig")
    print(f"  → {OUT}/table_{arm}.csv      (point values, figure layout)")
    print(f"  → {OUT}/table_{arm}_ci.csv   (value [95% CI], figure layout)")


# ── console print: one block per task, rows = combos, cols = metrics ──────
def print_arm(arm):
    print("\n" + "=" * 118)
    print(f"  ARM = {arm}   LOCKED TEST, 95% bootstrap CI "
          f"({N_BOOT} reps)   AUC | % metrics")
    print("=" * 118)
    for task in TASKS_ORDER:
        if task not in tasks or (task, arm) not in mean_pt:
            continue
        print(f"\n  {TASK_TITLE[task]}  (n={n_lab[task][0]}, "
              f"positives={n_lab[task][1]})")
        print(f"  {'combo':<7}{'mods':<10}"
              + "".join(f"{lab:>19}" for _, lab in METRICS))
        for c in GRID_ORDER + ["MEAN"]:
            if c != "MEAN" and (task, arm, c) not in ci:
                continue
            lo, hi = ci[(task, arm, c)]
            cells = []
            for j, mk in enumerate(MKEYS):
                pv = (mean_pt[(task, arm)][j] if c == "MEAN"
                      else point[(task, arm, c)][mk])
                if pv != pv:
                    cells.append("--")
                elif mk == "auc":
                    cells.append(f"{pv:.3f} [{lo[j]:.2f},{hi[j]:.2f}]")
                else:
                    cells.append(f"{pv*100:.1f} [{lo[j]*100:.0f},{hi[j]*100:.0f}]")
            name = "Mean" + str(len(GRID_ORDER)) if c == "MEAN" else c
            mods = "" if c == "MEAN" else MODS_LABEL.get(c, "")
            print(f"  {name:<7}{mods:<10}" + "".join(f"{s:>19}" for s in cells))
        # dev OOF AUC line, when available
        oo = [(c, oof_ci[(task, c, arm)]) for c in GRID_ORDER
              if (task, c, arm) in oof_ci]
        if oo:
            m = np.mean([v[0] for _, v in oo])
            print(f"  dev OOF AUC (mean over {len(oo)} combos) = {m:.3f}; "
                  f"per-combo CIs in pooled_locked_ci_long.csv")


for arm in (arms_ran if args.table_arm == "all" else
            [a for a in arms_ran if a == args.table_arm]):
    print_arm(arm)

print("\n  [CI note] lock sets are small (see n above; CODEL positives are "
      "capped at --codel-pos-cap),")
print("  so intervals are wide. They cover test-set sampling only; training "
      "seed / fold variance is not included.")
