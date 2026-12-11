#!/usr/bin/env python3
"""
robust_analysis.py 1.0 - evidence for the missing-sequence claim, from the stacker refit
(CPU; numpy, pandas, scipy, scikit-learn; no torch, no images).

Input: stacker_inputs.npz written by  head_arms_study.py --stage refit  (v1.6.3) in
<out>/lock/<arm>__es__es+hc/. It holds the dev out-of-fold head probabilities and statistics the
stacker is fitted on, every final head's held-out and external probabilities, the statistics of
those patients, labels, sites and the development thresholds. The script first refits the stacker
itself and must reproduce the refit's stacked ensembles (else it stops: the npz is not that refit).

WHAT IT WRITES (<out>/)
 1. Robustness within each cohort (experiment 2): held-out EGD, held-out UTSW, held-out pooled and
    UCSF-PDGM, deep head and final model side by side. Per task: AUC at all 15 subsets, Mean-15,
    ALL4, mean with / without T1ce, single sequences, worst subset, retention
    (Mean-15 - 0.5) / (ALL4 - 0.5), decision agreement with ALL4 (development thresholds), share of
    patients whose decision never changes, rank correlation with the ALL4 log-odds; 95% CIs from a
    class-stratified patient bootstrap inside the cohort; paired difference final - deep.
    -> cohort_profile.csv, cohort_subsets.csv, agreement_by_subset.csv
 2. Site-only control: AUC of the site label on the held-out set, prevalence per site -> site_only.csv
 3. Controls (experiment 3), --n-perm repeats:
    a. within-site shuffle: the statistics are shuffled among patients of the same site and subset in
       the development, held-out and external data; the stacker is refitted on the shuffled
       development rows and applied to the shuffled test rows. Site-level information (distribution,
       scanner offsets) survives the shuffle, the patient's own tumour information does not. Real gain
       of the final model over the deep head against the null gains -> p.
    b. test-time swap: the real stacker applied to held-out / external statistics shuffled within
       site and subset (does each prediction use the patient's own statistics?).
    c. shuffled labels: the statistics-only stacker (statistics + subset code, as the ablation row
       "w/o deep head") trained on development labels shuffled within site; held-out and external
       AUC should sit at 0.5 (the fitting pipeline creates no signal). With the deep head in the
       stacker a shuffled-label fit only flips the sign of a strong real input, so that version
       would say nothing and is not run.
    -> controls_perm.csv, controls_label.csv, null_draws.npz
 4. Missing-sequence analysis (Section V-C): exact Shapley values of the four sequences
    (v(S) = AUC(S) - 0.5, v(empty) = 0) with bootstrap CIs, share of the ALL4 gain, leave-one-out
    loss from ALL4, single-sequence AUC, calibration slope at every subset -> missing_seq_stats.csv/json
 5. report.txt (every number to quote) and tex/ (tab_cohort_profile.tex, tab_controls.tex,
    tab_s_cohort_grid.tex) for the manuscript.

    python robust_analysis.py --inputs <out>/lock/x_impute+dcls_e150__es__es+hc/stacker_inputs.npz \
        --out <out>/robust --n-boot 2000 --n-perm 200
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

VERSION = "robust_analysis 1.0"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--inputs", required=True, help="stacker_inputs.npz of head_arms_study.py --stage refit")
ap.add_argument("--out", default=None, help="output folder (default: <folder of --inputs>/robust)")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--n-perm", type=int, default=200)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--perm-unit", default="row", choices=["row", "patient"],
                help="row: shuffle each (site, subset) separately (default); patient: swap whole patients "
                     "within site (all 15 subsets together)")
ap.add_argument("--skip-controls", action="store_true")
ap.add_argument("--force", action="store_true", help="continue although the stacker is not reproduced")
args = ap.parse_args()
out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.inputs)), "robust")
os.makedirs(os.path.join(out, "tex"), exist_ok=True)
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


Z = np.load(args.inputs, allow_pickle=False)
COMBOS = [str(c) for c in Z["combos"]]
K = len(COMBOS)
KA = COMBOS.index("1111")
TASKS = [str(t) for t in Z["tasks"]]
TK = [t for t in ("idh", "grade", "codel") if t in TASKS]
NAMES = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q"}
DELTA = Z["delta"] if "delta" in Z.files else np.array([[int(b) for b in c] for c in COMBOS], float)
ARM = str(Z["arm"])
ORDER = ["0001", "0100", "0010", "1000", "0101", "0110", "1010", "0011", "1001", "1100",
         "1110", "1011", "1101", "0111", "1111"]                     # column order of the paper tables
LAB = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2", "1100": "F+Tc", "1010": "F+T1",
       "1001": "F+T2", "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1",
       "1101": "F+Tc+T2", "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}
JO = [COMBOS.index(c) for c in ORDER]
SEQ = ("FLAIR", "T1ce", "T1", "T2")
WITH_TC = np.array([c[1] == "1" for c in COMBOS])
SINGLE = np.array([c.count("1") == 1 for c in COMBOS])
RED = np.array([c != "1111" for c in COMBOS])
HAS_EXT = "ext_ids" in Z.files

# ── data ────────────────────────────────────────────────────────────────────
dev_X, lock_X = Z["dev_X"], Z["lock_X"]
dev_site, lock_site = Z["dev_site"].astype(int), Z["lock_site"].astype(int)
dev_P = {t: Z[f"dev_P__{t}"] for t in TASKS}
dev_y = {t: Z[f"dev_y__{t}"].astype(int) for t in TASKS}
lock_P = {t: Z[f"lock_P__{t}"] for t in TASKS}                       # (seeds, n, K)
lock_y = {t: Z[f"lock_y__{t}"].astype(int) for t in TASKS}
lock_ref = {t: Z[f"lock_stacked__{t}"] for t in TASKS}
thr = {"stacked": {t: Z[f"thr_stacked__{t}"] for t in TASKS},
       "deep": {t: Z[f"thr_deep__{t}"] for t in TASKS if f"thr_deep__{t}" in Z.files}}
ET = [t for t in TASKS if HAS_EXT and f"ext_y__{t}" in Z.files]
if HAS_EXT:
    ext_X = Z["ext_X"]
    ext_P = {t: Z[f"ext_P__{t}"] for t in ET}
    ext_y = {t: Z[f"ext_y__{t}"].astype(int) for t in ET}
    ext_ref = {t: Z[f"ext_stacked__{t}"] for t in ET}
log(f"{VERSION}: {args.inputs}; arm {ARM}; dev {dev_X.shape[0]}, held-out {lock_X.shape[0]} "
    f"(EGD {int((lock_site == 0).sum())}, UTSW {int((lock_site == 1).sum())})"
    + (f", external {ext_X.shape[0]}" if HAS_EXT else ", no external cohort") + f"; {dev_X.shape[2]} statistics")


# ── the stacker of head_arms_study.py (v1.6, defaults) ──────────────────────
def _lo(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


class Stacker:
    def __init__(self, use_head=True):
        self.use_head = use_head

    def _X(self, P, H):
        n = P.shape[0]
        d = np.repeat(DELTA[None], n, 0)
        parts = [_lo(P)[..., None]] if self.use_head else []
        miss = (~np.isfinite(H)).all(2, keepdims=True).astype(float)
        Hz = (H - self.mu) / self.sd
        Hz = np.where(np.isfinite(Hz), Hz, 0.0)
        parts += [Hz, miss, d, d.sum(2, keepdims=True) / 4.0]
        return np.concatenate(parts, 2).reshape(n * K, -1)

    def fit(self, P, H, yy):
        from sklearn.linear_model import LogisticRegression
        flat = H.reshape(-1, H.shape[2])
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.mu = np.nanmean(flat, 0)
                self.sd = np.nanstd(flat, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        self.sd = np.where(np.isfinite(self.sd) & (self.sd > 1e-8), self.sd, 1.0)
        self.lr = LogisticRegression(C=0.5, max_iter=5000).fit(self._X(P, H), np.repeat(yy, K))
        return self

    def predict(self, P, H):
        return self.lr.predict_proba(self._X(P, H))[:, 1].reshape(P.shape[0], K)


def fit_all(Xd, yd=None, use_head=True):
    yd = yd or dev_y
    st = {}
    for t in TASKS:
        m = yd[t] >= 0
        st[t] = Stacker(use_head).fit(dev_P[t][m], Xd[m], yd[t][m])
    return st


def apply_ens(st, P_seeds, Xr, tasks):
    return {t: np.mean([st[t].predict(P_seeds[t][s], Xr) for s in range(P_seeds[t].shape[0])], 0) for t in tasks}


def auc_cols(yy, M):
    yy = np.asarray(yy)
    n1 = int((yy == 1).sum())
    n0 = len(yy) - n1
    if n0 == 0 or n1 == 0:
        return np.full(M.shape[1], np.nan)
    R = rankdata(M, axis=0)
    return (R[yy == 1].sum(0) - n1 * (n1 + 1) / 2.0) / (n0 * n1)


# ── reproduction of the refit ───────────────────────────────────────────────
ST = fit_all(dev_X)
lock_st = apply_ens(ST, lock_P, lock_X, TASKS)
d1 = max(float(np.nanmax(np.abs(lock_st[t] - lock_ref[t]))) for t in TASKS)
msg = f"stacker refitted here vs the refit's held-out ensemble: max |diff| {d1:.1e}"
if HAS_EXT:
    ext_st = apply_ens(ST, ext_P, ext_X, ET)
    d2 = max(float(np.nanmax(np.abs(ext_st[t] - ext_ref[t]))) for t in ET)
    msg += f"; external {d2:.1e}"
    d1 = max(d1, d2)
log(msg)
if d1 > 1e-6 and not args.force:
    sys.exit("STOP: the stacker is not reproduced (different scikit-learn, or not the npz of the refit). "
             "--force continues with the probabilities refitted here.")
lock_deep = {t: lock_P[t].mean(0) for t in TASKS}
MODELS = {"deep": "Deep head", "stacked": "Final model"}
COH = {"EGD": dict(P={"deep": lock_deep, "stacked": lock_ref}, y=lock_y, rows=np.where(lock_site == 0)[0],
                   label="Held-out EGD"),
       "UTSW": dict(P={"deep": lock_deep, "stacked": lock_ref}, y=lock_y, rows=np.where(lock_site == 1)[0],
                    label="Held-out UTSW"),
       "Held-out": dict(P={"deep": lock_deep, "stacked": lock_ref}, y=lock_y, rows=np.arange(len(lock_site)),
                        label="Held-out (EGD + UTSW)")}
if HAS_EXT:
    ext_deep = {t: ext_P[t].mean(0) for t in ET}
    COH["UCSF"] = dict(P={"deep": ext_deep, "stacked": ext_ref}, y=ext_y, rows=np.arange(ext_X.shape[0]),
                       label="UCSF-PDGM")


# ── Shapley values of the sequences ─────────────────────────────────────────
def _key(S):
    return "".join("1" if s in S else "0" for s in SEQ)


SH_W = []                     # (m, k_with, k_without or -1, weight)
for mi, m in enumerate(SEQ):
    rest = [s for s in SEQ if s != m]
    for r in range(4):
        for S in itertools.combinations(rest, r):
            w = math.factorial(r) * math.factorial(3 - r) / 24.0
            SH_W.append((mi, COMBOS.index(_key(S + (m,))), COMBOS.index(_key(S)) if S else -1, w))


def shapley(a):
    """a: (..., K) AUCs -> (..., 4) Shapley values of v(S) = AUC(S) - 0.5, v(empty) = 0."""
    v = a - 0.5
    phi = np.zeros(a.shape[:-1] + (4,))
    for mi, kw, ko, w in SH_W:
        phi[..., mi] += w * (v[..., kw] - (v[..., ko] if ko >= 0 else 0.0))
    return phi


LOO = [COMBOS.index("".join("0" if j == mi else "1" for j in range(4))) for mi in range(4)]
KS = [COMBOS.index("".join("1" if j == mi else "0" for j in range(4))) for mi in range(4)]


# ── 1 + 4. profiles and missing-sequence statistics ─────────────────────────
def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) > 20 else (np.nan, np.nan)


def calib_slopes(yy, P):
    from sklearn.linear_model import LogisticRegression
    lo = _lo(P)
    return np.array([LogisticRegression(C=1e6, max_iter=2000).fit(lo[:, [k]], yy).coef_[0, 0] for k in range(K)])


rng = np.random.default_rng(args.seed)
prof, grid, agr_rows, ms_rows, ms_json = [], [], [], {}, {}
for cname, C in COH.items():
    for t in TK:
        if t not in C["y"]:
            continue
        rows = C["rows"][C["y"][t][C["rows"]] >= 0]
        yy = C["y"][t][rows]
        if len(np.unique(yy)) < 2:
            continue
        pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
        draws = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(args.n_boot)]
        res = {}
        for mname in MODELS:
            if t not in C["P"][mname] or (mname not in thr or t not in thr[mname]):
                continue
            P = C["P"][mname][t][rows]
            D = P >= thr[mname][t][None]
            a = auc_cols(yy, P)
            A = np.array([auc_cols(yy[ix], P[ix]) for ix in draws])
            ag = (D[:, RED] == D[:, [KA]]).mean(0)                     # per reduced subset
            AG = np.array([(D[ix][:, RED] == D[ix][:, [KA]]).mean() for ix in draws])
            stable = float((D == D[:, [KA]]).all(1).mean())
            lo = _lo(P)
            rho = np.array([spearmanr(lo[:, k], lo[:, KA]).correlation for k in range(K) if k != KA])
            res[mname] = (a, A)
            m15, a4 = float(np.nanmean(a)), float(a[KA])
            ret = (m15 - 0.5) / (a4 - 0.5)
            RET = (np.nanmean(A, 1) - 0.5) / (A[:, KA] - 0.5)
            kw = int(np.nanargmin(a))
            rec = {"cohort": cname, "cohort_label": C["label"], "model": mname, "task": t, "n": int(len(yy)),
                   "pos": int(yy.sum()), "mean15": m15, "mean15_lo": ci(np.nanmean(A, 1))[0],
                   "mean15_hi": ci(np.nanmean(A, 1))[1], "all4": a4, "all4_lo": ci(A[:, KA])[0],
                   "all4_hi": ci(A[:, KA])[1], "with_t1ce": float(np.nanmean(a[WITH_TC])),
                   "without_t1ce": float(np.nanmean(a[~WITH_TC])), "single": float(np.nanmean(a[SINGLE])),
                   "worst_subset": LAB[COMBOS[kw]], "worst_auc": float(a[kw]), "retention": float(ret),
                   "retention_lo": ci(RET)[0], "retention_hi": ci(RET)[1], "agreement": float(ag.mean()),
                   "agreement_lo": ci(AG)[0], "agreement_hi": ci(AG)[1],
                   "agreement_without_t1ce": float(ag[~WITH_TC[RED]].mean()), "stable_patients": stable,
                   "rho_mean": float(np.nanmean(rho)), "rho_min": float(np.nanmin(rho)),
                   "exploratory": bool(min(len(pos), len(neg)) < 25)}
            prof.append(rec)
            grid.append({"cohort": cname, "model": mname, "task": t, "n": int(len(yy)), "pos": int(yy.sum()),
                         **{LAB[c]: float(a[COMBOS.index(c)]) for c in ORDER}, "Mean-15": m15})
            for k, c in enumerate([c for c in COMBOS if c != "1111"]):
                agr_rows.append({"cohort": cname, "model": mname, "task": t, "subset": LAB[c],
                                 "agreement": float(ag[k])})
            # missing-sequence statistics
            phi, PHI = shapley(a), shapley(A)
            sl = calib_slopes(yy, P)
            key = f"{cname}|{mname}|{t}"
            ms_json[key] = {
                "shapley": {s: float(phi[i]) for i, s in enumerate(SEQ)},
                "shapley_ci": {s: ci(PHI[:, i]) for i, s in enumerate(SEQ)},
                "shapley_share": {s: float(phi[i] / (a4 - 0.5)) for i, s in enumerate(SEQ)},
                "loo_loss_from_all4": {s: float(a4 - a[LOO[i]]) for i, s in enumerate(SEQ)},
                "loo_loss_ci": {s: ci(A[:, KA] - A[:, LOO[i]]) for i, s in enumerate(SEQ)},
                "single_auc": {s: float(a[KS[i]]) for i, s in enumerate(SEQ)},
                "retention": float(ret), "agreement": float(ag.mean()), "rho_mean": float(np.nanmean(rho)),
                "calibration_slope": {LAB[c]: float(sl[COMBOS.index(c)]) for c in ORDER},
                "calibration_slope_median": float(np.median(sl)),
                "calibration_slope_range": [float(sl.min()), float(sl.max())]}
            for i, s in enumerate(SEQ):
                ms_rows.setdefault("rows", []).append(
                    {"cohort": cname, "model": mname, "task": t, "sequence": s, "shapley": float(phi[i]),
                     "shapley_lo": ci(PHI[:, i])[0], "shapley_hi": ci(PHI[:, i])[1],
                     "share_of_all4_gain": float(phi[i] / (a4 - 0.5)), "loo_loss": float(a4 - a[LOO[i]]),
                     "single_auc": float(a[KS[i]])})
        if "deep" in res and "stacked" in res:            # paired difference final - deep
            (ad, Ad), (as_, As) = res["deep"], res["stacked"]
            dd = np.nanmean(As, 1) - np.nanmean(Ad, 1)
            for r_ in prof[::-1]:
                if r_["cohort"] == cname and r_["task"] == t and r_["model"] == "stacked":
                    r_["d_mean15_vs_deep"] = float(np.nanmean(as_) - np.nanmean(ad))
                    r_["d_mean15_lo"], r_["d_mean15_hi"] = ci(dd)
                    r_["d_mean15_p"] = float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))
                    break
    log(f"profiles: {C['label']} done")
PR = pd.DataFrame(prof)
PR.to_csv(os.path.join(out, "cohort_profile.csv"), index=False)
pd.DataFrame(grid).to_csv(os.path.join(out, "cohort_subsets.csv"), index=False)
pd.DataFrame(agr_rows).to_csv(os.path.join(out, "agreement_by_subset.csv"), index=False)
pd.DataFrame(ms_rows.get("rows", [])).to_csv(os.path.join(out, "missing_seq_stats.csv"), index=False)
json.dump(ms_json, open(os.path.join(out, "missing_seq_stats.json"), "w"), indent=1)

# ── 2. site-only control ────────────────────────────────────────────────────
so = []
for t in TK:
    m = lock_y[t] >= 0
    a = float(auc_cols(lock_y[t][m], lock_site[m][:, None].astype(float))[0])
    so.append({"task": t, "n": int(m.sum()), "site_only_auc": max(a, 1 - a),
               "prevalence_egd": float(lock_y[t][m & (lock_site == 0)].mean()),
               "prevalence_utsw": float(lock_y[t][m & (lock_site == 1)].mean())})
SO = pd.DataFrame(so)
SO.to_csv(os.path.join(out, "site_only.csv"), index=False)


# ── 3. controls ─────────────────────────────────────────────────────────────
def perm_within(X, groups, r):
    Xp = X.copy()
    for g in np.unique(groups):
        ix = np.where(groups == g)[0]
        if args.perm_unit == "patient":
            Xp[ix] = X[r.permutation(ix)]
        else:
            for k in range(K):
                Xp[ix, k] = X[r.permutation(ix), k]
    return Xp


def coh_aucs(Pl, Px):
    """{cohort: {task: (K,) AUC}} of held-out probabilities Pl and external Px."""
    o = {}
    for cname, C in COH.items():
        src = Px if cname == "UCSF" else Pl
        o[cname] = {}
        for t in TK:
            if src is None or t not in src or t not in C["y"]:
                continue
            rows = C["rows"][C["y"][t][C["rows"]] >= 0]
            o[cname][t] = auc_cols(C["y"][t][rows], src[t][rows])
    return o


def summ(a):
    return float(np.nanmean(a)), float(a[KA]), float(np.nanmean(a[~WITH_TC]))


CP, CL = [], []
if not args.skip_controls:
    real = coh_aucs(lock_ref, ext_ref if HAS_EXT else None)
    deep = coh_aucs(lock_deep, ext_deep if HAS_EXT else None)
    ST0 = fit_all(dev_X, use_head=False)
    hc0 = coh_aucs(apply_ens(ST0, lock_P, lock_X, TASKS), apply_ens(ST0, ext_P, ext_X, ET) if HAS_EXT else None)
    rp = np.random.default_rng(args.seed + 1)
    NB, NS, NL = [], [], []
    ext_groups = np.zeros(ext_X.shape[0], int) if HAS_EXT else None
    for r in range(args.n_perm):
        Xd_p, Xl_p = perm_within(dev_X, dev_site, rp), perm_within(lock_X, lock_site, rp)
        Xx_p = perm_within(ext_X, ext_groups, rp) if HAS_EXT else None
        stp = fit_all(Xd_p)
        NB.append(coh_aucs(apply_ens(stp, lock_P, Xl_p, TASKS), apply_ens(stp, ext_P, Xx_p, ET) if HAS_EXT else None))
        NS.append(coh_aucs(apply_ens(ST, lock_P, Xl_p, TASKS), apply_ens(ST, ext_P, Xx_p, ET) if HAS_EXT else None))
        yp = {}
        for t in TASKS:
            v = dev_y[t].copy()
            for g in np.unique(dev_site):
                ix = np.where((dev_site == g) & (v >= 0))[0]
                v[ix] = v[rp.permutation(ix)]
            yp[t] = v
        st0 = fit_all(dev_X, yd=yp, use_head=False)
        NL.append(coh_aucs(apply_ens(st0, lock_P, lock_X, TASKS), apply_ens(st0, ext_P, ext_X, ET) if HAS_EXT else None))
        if (r + 1) % max(1, args.n_perm // 10) == 0:
            log(f"controls: {r + 1}/{args.n_perm} shuffles")
    save = {}
    for cname in COH:
        for t in TK:
            if t not in real.get(cname, {}):
                continue
            for i, metric in enumerate(("mean15", "all4", "without_t1ce")):
                rv, dv = summ(real[cname][t])[i], summ(deep[cname][t])[i]
                for variant, Nn in (("within-site shuffle (refit)", NB), ("test-time swap (real stacker)", NS)):
                    nv = np.array([summ(n_[cname][t])[i] for n_ in Nn])
                    g, ng = rv - dv, nv - dv
                    CP.append({"cohort": cname, "task": t, "metric": metric, "variant": variant, "deep": dv,
                               "final": rv, "real_gain": g, "null_auc_mean": float(nv.mean()),
                               "null_gain_mean": float(ng.mean()), "null_gain_lo": float(np.percentile(ng, 2.5)),
                               "null_gain_hi": float(np.percentile(ng, 97.5)),
                               "p_one_sided": float((1 + (ng >= g).sum()) / (len(ng) + 1)),
                               "n_perm": len(ng)})
                    save[f"{variant[:4]}|{cname}|{t}|{metric}"] = nv
                nl = np.array([summ(n_[cname][t])[i] for n_ in NL])
                CL.append({"cohort": cname, "task": t, "metric": metric,
                           "real_statistics_only": summ(hc0[cname][t])[i], "null_mean": float(nl.mean()),
                           "null_lo": float(np.percentile(nl, 2.5)), "null_hi": float(np.percentile(nl, 97.5)),
                           "p_one_sided": float((1 + (nl >= summ(hc0[cname][t])[i]).sum()) / (len(nl) + 1)),
                           "n_perm": len(nl)})
                save[f"labl|{cname}|{t}|{metric}"] = nl
    pd.DataFrame(CP).to_csv(os.path.join(out, "controls_perm.csv"), index=False)
    pd.DataFrame(CL).to_csv(os.path.join(out, "controls_label.csv"), index=False)
    np.savez_compressed(os.path.join(out, "null_draws.npz"), **{k.replace("/", "-"): v for k, v in save.items()})
CPd, CLd = pd.DataFrame(CP), pd.DataFrame(CL)


# ── 5. report ───────────────────────────────────────────────────────────────
def g(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) else None


L = []
P_ = L.append
P_("=" * 112)
P_(f"  {VERSION} - {ARM}@es+hc after the stacker refit ({os.path.basename(args.inputs)})")
P_(f"  bootstrap {args.n_boot} (class-stratified, inside each cohort); shuffles {args.n_perm} ({args.perm_unit})")
P_("=" * 112)
P_("\n1. ROBUSTNESS WITHIN EACH COHORT  (Mean-15 [95% CI] | ALL4 | worst subset | retention | agreement with ALL4)")
for cname, C in COH.items():
    P_(f"\n  {C['label']}")
    for t in TK:
        for mname, mlab in MODELS.items():
            r = g(PR, cohort=cname, task=t, model=mname)
            if r is None:
                continue
            extra = ""
            if mname == "stacked" and "d_mean15_vs_deep" in r and pd.notna(r.get("d_mean15_vs_deep")):
                extra = (f"   final - deep {r.d_mean15_vs_deep:+.3f} [{r.d_mean15_lo:+.3f}, {r.d_mean15_hi:+.3f}]"
                         f" p {r.d_mean15_p:.3f}")
            P_(f"    {NAMES[t]:<7}{mlab:<12} n {r.n:>3} ({r.pos:>3}+)  {r.mean15:.3f} [{r.mean15_lo:.3f}-"
               f"{r.mean15_hi:.3f}] | {r.all4:.3f} | {r.worst_auc:.3f} {r.worst_subset:<8} | "
               f"{100 * r.retention:5.1f}% | {100 * r.agreement:5.1f}% (stable {100 * r.stable_patients:4.1f}%)"
               + extra + ("  [exploratory]" if r.exploratory else ""))
P_("\n2. SITE-ONLY CONTROL (held-out)")
for _, r in SO.iterrows():
    P_(f"    {NAMES[r.task]:<7} AUC of the site label {r.site_only_auc:.3f}; prevalence EGD {r.prevalence_egd:.2f}, "
       f"UTSW {r.prevalence_utsw:.2f}")
if len(CPd):
    P_("\n3. CONTROLS  (Mean-15; gain = final model - deep head)")
    for variant in CPd.variant.unique():
        P_(f"\n  {variant}: null gain mean [95% range], one-sided p (null gain >= real gain)")
        for cname in COH:
            for t in TK:
                r = g(CPd, cohort=cname, task=t, metric="mean15", variant=variant)
                if r is None:
                    continue
                P_(f"    {COH[cname]['label']:<22} {NAMES[t]:<7} real gain {r.real_gain:+.3f}   null {r.null_gain_mean:+.3f} "
                   f"[{r.null_gain_lo:+.3f}, {r.null_gain_hi:+.3f}]   p {r.p_one_sided:.3f}")
    P_("\n  shuffled labels, statistics-only stacker: Mean-15 AUC mean [95% range] (real statistics-only)")
    for cname in COH:
        for t in TK:
            r = g(CLd, cohort=cname, task=t, metric="mean15")
            if r is None:
                continue
            P_(f"    {COH[cname]['label']:<22} {NAMES[t]:<7} {r.null_mean:.3f} [{r.null_lo:.3f}, {r.null_hi:.3f}]   "
               f"(real {r.real_statistics_only:.3f}, p {r.p_one_sided:.3f})")
P_("\n4. MISSING-SEQUENCE ANALYSIS (Shapley values of v(S) = AUC(S) - 0.5 [95% CI]; leave-one-out loss from ALL4)")
for key, d in ms_json.items():
    cname, mname, t = key.split("|")
    if cname not in ("Held-out", "UCSF"):
        continue
    P_(f"    {COH[cname]['label']:<22} {MODELS[mname]:<12} {NAMES[t]:<7} "
       + "  ".join(f"{s} {d['shapley'][s]:.3f} [{d['shapley_ci'][s][0]:.3f}-{d['shapley_ci'][s][1]:.3f}]"
                   for s in SEQ))
    P_(f"    {'':<42} LOO " + "  ".join(f"{s} {d['loo_loss_from_all4'][s]:+.3f}" for s in SEQ)
       + f"   retention {100 * d['retention']:.1f}%  agreement {100 * d['agreement']:.1f}%  rank corr "
         f"{d['rho_mean']:.2f}  calibration slope median {d['calibration_slope_median']:.2f} "
         f"[{d['calibration_slope_range'][0]:.2f}, {d['calibration_slope_range'][1]:.2f}]")
P_("\nFiles: cohort_profile.csv, cohort_subsets.csv, agreement_by_subset.csv, site_only.csv, controls_perm.csv, "
   "controls_label.csv, null_draws.npz, missing_seq_stats.csv/json, tex/*.tex")
txt = "\n".join(L)
print("\n" + txt)
open(os.path.join(out, "report.txt"), "w").write(txt + "\n")


# ── LaTeX tables ────────────────────────────────────────────────────────────
def f3(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"


def sgn(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:+.3f}".replace("-", "$-$")


def pct(x):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.0f}"


TEX_COH = [c for c in ("EGD", "UTSW", "UCSF") if c in COH]
NCOH = {c: int(len(COH[c]["rows"])) for c in TEX_COH}
rows = []
for t in TK:
    ns = "/".join(str(int(g(PR, cohort=c, task=t, model="deep").n)) if g(PR, cohort=c, task=t, model="deep") is not None
                  else "--" for c in TEX_COH)
    for j, (mname, mlab) in enumerate(MODELS.items()):
        cells = [(NAMES[t] + r" {\tiny(" + ns + ")}") if j == 0 else "", mlab]
        for c in TEX_COH:
            r = g(PR, cohort=c, task=t, model=mname)
            if r is None:
                cells += ["--"] * 4
                continue
            star = r"$^{\ast}$" if r.exploratory else ""
            cells += [f3(r.mean15) + star, f3(r.worst_auc) + r"\,{\tiny " + r.worst_subset + "}",
                      pct(r.retention), pct(r.agreement)]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\addlinespace[2pt]")
hdr = " & ".join(r"\multicolumn{4}{c}{%s ($n$ = %d)}" % (COH[c]["label"], NCOH[c]) for c in TEX_COH)
cm = "".join(r"\cmidrule(%s){%d-%d}" % ("l" if i == len(TEX_COH) - 1 else "lr", 3 + 4 * i, 6 + 4 * i)
             for i in range(len(TEX_COH)))
sub = " & ".join(["Mean-15 & Worst & Ret. & Agr."] * len(TEX_COH))
open(os.path.join(out, "tex", "tab_cohort_profile.tex"), "w").write(r"""
\begin{table*}[!t]
\centering
\caption{Robustness to missing sequences inside each cohort, so that the site is fixed: deep head alone and final model (deep head with the statistics stacker), frozen, development thresholds. Mean-15, mean AUC over the 15 subsets; Worst, lowest AUC of any subset (subset in small type); Ret., retention, $(\text{Mean-15}-0.5)/(\text{ALL4}-0.5)$ in \%; Agr., share of decisions at the 14 reduced subsets that equal the decision with all four sequences, in \%. Labelled patients per cohort after each task. $^{\ast}$Fewer than 25 patients in the minority class: exploratory.}
\label{tab:cohort_profile}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}ll""" + " cccc" * len(TEX_COH) + r"""@{}}
\toprule
 & & """ + hdr + r""" \\
""" + cm + r"""
Task & Model & """ + sub + r""" \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
if len(CPd):
    rows = []
    for t in TK:
        cells = [NAMES[t]]
        for c in [c for c in ("Held-out", "UCSF") if c in COH]:
            r = g(CPd, cohort=c, task=t, metric="mean15", variant="within-site shuffle (refit)")
            if r is None:
                cells += ["--"] * 4
                continue
            cells += [f3(r.deep), sgn(r.real_gain),
                      f"{sgn(r.null_gain_mean)} [{sgn(r.null_gain_lo)}, {sgn(r.null_gain_hi)}]",
                      ("<0.005" if r.p_one_sided < 0.005 else f"{r.p_one_sided:.3f}")]
        for c in [c for c in ("Held-out", "UCSF") if c in COH]:
            r = g(CLd, cohort=c, task=t, metric="mean15")
            cells += ["--" if r is None else f"{r.null_mean:.3f} [{r.null_lo:.3f}, {r.null_hi:.3f}]"]
        rows.append(" & ".join(cells) + r" \\")
    cs = [c for c in ("Held-out", "UCSF") if c in COH]
    hdr = " & ".join(r"\multicolumn{4}{c}{%s}" % COH[c]["label"] for c in cs) + \
        r" & \multicolumn{%d}{c}{Shuffled labels}" % len(cs)
    cm = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * i, 5 + 4 * i) for i in range(len(cs))) + \
        r"\cmidrule(l){%d-%d}" % (2 + 4 * len(cs), 1 + 4 * len(cs) + len(cs))
    sub = " & ".join([r"Deep & Gain & Shuffled gain & $p$"] * len(cs)) + " & " + " & ".join(COH[c]["label"].split(" (")[0] for c in cs)
    n_p = int(CPd.n_perm.iloc[0])
    cap = (r"Do the statistics add tumour information or site information? Deep, Mean-15 AUC of the deep head "
           r"alone; Gain, Mean-15 AUC of the final model minus that of the deep head. Shuffled gain, the same gain "
           r"after the statistics were shuffled among patients of the same site and subset in the development, "
           r"held-out and external data and the stacker was refitted (mean and 95\% range of NPERM shuffles): "
           r"site-level information survives the shuffle, each patient's tumour information does not; $p$, share "
           r"of shuffles with a gain at least as large as the real one. Shuffled labels: Mean-15 AUC of the "
           r"statistics-only stacker trained on development labels shuffled within site (mean and 95\% range)."
           ).replace("NPERM", str(n_p))
    open(os.path.join(out, "tex", "tab_controls.tex"), "w").write(
        "\n\\begin{table*}[!t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:controls}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.4pt}\n\\begin{tabular}{@{}l" + " cccc" * len(cs) + " c" * len(cs) + "@{}}\n"
        "\\toprule\n & " + hdr + " \\\\\n" + cm + "\nTask & " + sub + " \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
G = pd.DataFrame(grid)
rows = []
for c in TEX_COH:
    for t in TK:
        for j, (mname, mlab) in enumerate(MODELS.items()):
            q = G[(G.cohort == c) & (G.task == t) & (G.model == mname)]
            if not len(q):
                continue
            q = q.iloc[0]
            vals = [q[LAB[k]] for k in ORDER]
            best = max(vals)
            cells = [(COH[c]["label"].replace("Held-out ", "") + ", " + NAMES[t]) if j == 0 else "", mlab]
            cells += [(r"\textbf{%s}" % f3(v)) if abs(v - best) < 5e-4 else f3(v) for v in vals] + [f3(q["Mean-15"])]
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\addlinespace[1pt]")
open(os.path.join(out, "tex", "tab_s_cohort_grid.tex"), "w").write(r"""
\begin{table*}[!t]
\centering
\caption{AUC at every sequence subset inside each cohort (held-out EGD, held-out UTSW, UCSF-PDGM), deep head and final model. Columns in the order of Table~\ref{tab:lock_auc}; bold, best subset of the row.}
\label{tab:s_cohort_grid}
\tiny
\setlength{\tabcolsep}{1.6pt}
\begin{tabular}{@{}ll*{15}{c}c@{}}
\toprule
Cohort, task & Model & """ + " & ".join(LAB[k] for k in ORDER) + r""" & Mean-15 \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
json.dump({"version": VERSION, "inputs": os.path.abspath(args.inputs), "arm": ARM, "n_boot": args.n_boot,
           "n_perm": args.n_perm, "perm_unit": args.perm_unit, "seed": args.seed,
           "reproduction_max_abs_diff": d1, "written": time.strftime("%Y-%m-%dT%H:%M:%S")},
          open(os.path.join(out, "meta.json"), "w"), indent=1)
log(f"outputs -> {out}")
