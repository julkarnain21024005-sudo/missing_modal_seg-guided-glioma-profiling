"""
lock_stats.py — numbers for the manuscript that come from the saved lock probabilities of the
proposed model (x_impute+dcls_e150@es+hc, seed ensemble of the 3 final heads).

Inputs (read only):
  deep_lock_probs_ens.csv      pid, site (0 = EGD, 1 = UTSW), combo (FLAIR,T1ce,T1,T2 bits),
                               mods, task, y (-1 = no label), prob
  pooled_locked_deep_ens.csv   per task x subset lock metrics written by head_arms_study.py
                               (used only to check that the AUCs recomputed here match)

Outputs (paper/analysis/out/):
  lock_summary.csv     Mean-15 AUC with 95% CI, with/without T1ce, single-sequence means,
                       Brier and ECE, per task (all lock patients and per site)
  codel_within_idhmut.csv   1p/19q AUC per subset inside IDH-mutant patients
  fairness.csv         every baseline vs ours over the subsets in which the baseline receives
                       at least one of its input sequences

Bootstrap: patients resampled with replacement within each class (class-stratified), the same
patients for all 15 subsets, 2000 draws, seed 42. Mean-15 = mean of the 15 subset AUCs.
Run:  python lock_stats.py --probs <deep_lock_probs_ens.csv> --ens <pooled_locked_deep_ens.csv>
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def _src(name, upload):
    p = os.path.join(_DATA, name)
    return p if os.path.exists(p) else upload


ap = argparse.ArgumentParser()
ap.add_argument("--probs", default=_src("deep_lock_probs_ens.csv", os.path.join(os.environ.get("FINAL_OUT", "."), "paper_data", "deep_lock_probs_ens.csv")))
ap.add_argument("--ens", default=_src("pooled_locked_deep_ens.csv", os.path.join(os.environ.get("FINAL_OUT", "."), "paper_data", "pooled_locked_deep_ens.csv")))
ap.add_argument("--out", default=os.path.join(os.environ.get("FINAL_OUT", "."), "lock_stats"))
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# paper column order (MMTSeg Table I order): T2, T1ce, T1, FLAIR, Tc+T2, Tc+T1, F+T1, T1+T2,
# F+T2, F+Tc, F+Tc+T1, F+T1+T2, F+Tc+T2, Tc+T1+T2, ALL4 ; bits = FLAIR, T1ce, T1, T2
ORDER = ["0001", "0100", "0010", "1000", "0101", "0110", "1010", "0011",
         "1001", "1100", "1110", "1011", "1101", "0111", "1111"]
NAMES = ["T2", "T1ce", "T1", "FLAIR", "Tc+T2", "Tc+T1", "F+T1", "T1+T2",
         "F+T2", "F+Tc", "F+Tc+T1", "F+T1+T2", "F+Tc+T2", "Tc+T1+T2", "ALL4"]
WITH_TC = [c for c in ORDER if c[1] == "1"]
NO_TC = [c for c in ORDER if c[1] == "0"]
SINGLE = [c for c in ORDER if c.count("1") == 1]
assert len(WITH_TC) == 8 and len(NO_TC) == 7 and len(SINGLE) == 4

p = pd.read_csv(args.probs, dtype={"combo": str, "pid": str})
p["combo"] = p.combo.str.zfill(4)
ens = pd.read_csv(args.ens, dtype={"combo": str})
ens["combo"] = ens.combo.str.zfill(4)


def wide(task, sub=None):
    """(patients x 15) probabilities in ORDER, labels, site; labelled patients only."""
    d = p[(p.task == task) & (p.y >= 0)]
    if sub is not None:
        d = d[d.pid.isin(sub)]
    P = d.pivot(index="pid", columns="combo", values="prob")[ORDER]
    meta = d.drop_duplicates("pid").set_index("pid").loc[P.index]
    return P.values, meta.y.values.astype(int), meta.site.values.astype(int), P.index.values


def aucs(P, y):
    return np.array([roc_auc_score(y, P[:, j]) for j in range(P.shape[1])])


def ece(prob, y, bins=10):
    e, n = 0.0, len(y)
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (prob >= edges[i]) & ((prob < edges[i + 1]) if i < bins - 1 else (prob <= 1))
        if m.any():
            e += m.sum() / n * abs(prob[m].mean() - y[m].mean())
    return e


def boot_ci(P, y, stat, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(args.n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(stat(P[idx], y[idx]))
    vals = np.array(vals)
    return np.percentile(vals, 2.5, axis=0), np.percentile(vals, 97.5, axis=0)


def col_mean(a, keys):
    return float(np.mean([a[ORDER.index(k)] for k in keys]))


def summarise(task, P, y, label):
    rng = np.random.default_rng(args.seed)
    a = aucs(P, y)

    def stat(Pb, yb):
        ab = aucs(Pb, yb)
        return np.array([ab.mean(), col_mean(ab, WITH_TC), col_mean(ab, NO_TC),
                         col_mean(ab, SINGLE), ab[-1]])
    lo, hi = boot_ci(P, y, stat, rng)
    brier = [float(np.mean((P[:, j] - y) ** 2)) for j in range(15)]
    eces = [ece(P[:, j], y) for j in range(15)]
    return dict(task=task, cohort=label, n=len(y), pos=int(y.sum()),
                mean15=a.mean(), mean15_lo=lo[0], mean15_hi=hi[0],
                with_t1ce=col_mean(a, WITH_TC), with_lo=lo[1], with_hi=hi[1],
                without_t1ce=col_mean(a, NO_TC), without_lo=lo[2], without_hi=hi[2],
                single=col_mean(a, SINGLE), single_lo=lo[3], single_hi=hi[3],
                all4=a[-1], all4_lo=lo[4], all4_hi=hi[4],
                brier_mean15=float(np.mean(brier)), brier_all4=brier[-1],
                ece_mean15=float(np.mean(eces)), ece_all4=eces[-1],
                **{f"auc_{n}": v for n, v in zip(NAMES, a)})


rows = []
for task in ("idh", "codel", "grade"):
    P, y, site, pids = wide(task)
    # check against the stored table
    ref = ens[ens.task == task].set_index("combo").loc[ORDER].lock_auc.values
    diff = np.abs(aucs(P, y) - ref).max()
    assert diff < 1e-9, (task, diff)
    rows.append(summarise(task, P, y, "lock"))
    for s, nm in ((0, "EGD"), (1, "UTSW")):
        m = site == s
        if len(np.unique(y[m])) == 2:
            rows.append(summarise(task, P[m], y[m], nm))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(args.out, "lock_summary.csv"), index=False)

# ── 1p/19q inside IDH-mutant tumours (WHO CNS5: codeletion defines oligodendroglioma among
#    IDH-mutant gliomas, so this is the clinically relevant discrimination)
idh = p[(p.task == "idh") & (p.combo == "1111")].set_index("pid").y
codel_pids = p[(p.task == "codel") & (p.y >= 0)].pid.unique()
mut = [q for q in codel_pids if idh.get(q, -1) == 1]
wt = [q for q in codel_pids if idh.get(q, -1) == 0]
Pm, ym, _, _ = wide("codel", sub=mut)
cw = summarise("codel_within_idh_mut", Pm, ym, "lock IDH-mutant")
# codeleted among IDH-wildtype (should be 0 by the WHO definition: label check)
_, yw, _, _ = wide("codel", sub=wt) if len(wt) else (None, np.array([]), None, None)
cw["n_idh_wt_with_codel_label"] = len(wt)
cw["codeleted_among_idh_wt"] = int(yw.sum()) if len(yw) else 0
pd.DataFrame([cw]).to_csv(os.path.join(args.out, "codel_within_idhmut.csv"), index=False)

# ── fairness: baselines vs ours over the subsets in which each baseline has input
#    (values of the baseline rows: comparison slide, re-implementations on the same lock)
BASE = {
    "idh": {
        "RISEN": [0.507, 0.885, 0.614, 0.701, 0.885, 0.862, 0.699, 0.614, 0.701, 0.900, 0.895, 0.699, 0.900, 0.862, 0.895],
        "GMMAS": [0.623, 0.883, 0.588, 0.744, 0.906, 0.910, 0.734, 0.725, 0.747, 0.912, 0.914, 0.779, 0.919, 0.916, 0.932],
        "SSL-MISS-Net": [0.500, 0.671, 0.500, 0.767, 0.671, 0.671, 0.767, 0.500, 0.767, 0.884, 0.884, 0.767, 0.884, 0.671, 0.884],
        "Wu": [0.500, 0.730, 0.500, 0.499, 0.730, 0.730, 0.499, 0.500, 0.499, 0.961, 0.961, 0.499, 0.961, 0.730, 0.961],
        "vdV": [0.589, 0.735, 0.530, 0.700, 0.698, 0.716, 0.604, 0.486, 0.732, 0.870, 0.896, 0.689, 0.915, 0.720, 0.940],
    },
    "grade": {
        "RISEN": [0.519, 0.932, 0.678, 0.717, 0.932, 0.929, 0.733, 0.678, 0.717, 0.941, 0.937, 0.733, 0.941, 0.929, 0.937],
        "GMMAS": [0.646, 0.956, 0.631, 0.701, 0.956, 0.954, 0.725, 0.740, 0.762, 0.963, 0.954, 0.774, 0.961, 0.961, 0.961],
        "SSL-MISS-Net": [0.500, 0.659, 0.500, 0.794, 0.659, 0.659, 0.794, 0.500, 0.794, 0.882, 0.882, 0.794, 0.882, 0.659, 0.882],
        "Wu": [0.500, 0.708, 0.500, 0.637, 0.708, 0.708, 0.637, 0.500, 0.637, 0.956, 0.956, 0.637, 0.956, 0.708, 0.956],
        "vdV": [0.634, 0.823, 0.597, 0.689, 0.776, 0.808, 0.662, 0.578, 0.672, 0.917, 0.958, 0.677, 0.954, 0.757, 0.974],
    },
    "codel": {
        "GMMAS": [0.548, 0.746, 0.594, 0.647, 0.675, 0.738, 0.670, 0.599, 0.589, 0.728, 0.734, 0.649, 0.735, 0.720, 0.736],
        "SSL-MISS-Net": [0.500, 0.495, 0.500, 0.573, 0.495, 0.495, 0.573, 0.500, 0.573, 0.700, 0.700, 0.573, 0.700, 0.495, 0.700],
        "Wu": [0.506, 0.704, 0.506, 0.573, 0.704, 0.704, 0.573, 0.506, 0.573, 0.862, 0.862, 0.573, 0.862, 0.704, 0.862],
        "vdV": [0.582, 0.494, 0.574, 0.560, 0.524, 0.517, 0.699, 0.568, 0.655, 0.600, 0.680, 0.698, 0.757, 0.517, 0.794],
    },
}
# input sequences of each method (bits FLAIR, T1ce, T1, T2)
INPUT = {"RISEN": "1110", "GMMAS": "1111", "SSL-MISS-Net": "1100", "Wu": "1100", "vdV": "1111"}
ours = {t: S[(S.task == t) & (S.cohort == "lock")].iloc[0] for t in ("idh", "codel", "grade")}
fr = []
for t, bl in BASE.items():
    o = np.array([ours[t][f"auc_{n}"] for n in NAMES])
    for b, v in bl.items():
        v = np.array(v)
        assert abs(v.mean() - {"idh": {"RISEN": .774, "GMMAS": .815, "SSL-MISS-Net": .719, "Wu": .684, "vdV": .721},
                               "grade": {"RISEN": .817, "GMMAS": .843, "SSL-MISS-Net": .723, "Wu": .714, "vdV": .765},
                               "codel": {"GMMAS": .674, "SSL-MISS-Net": .571, "Wu": .672, "vdV": .614}}[t][b]) < 6e-4, (t, b, v.mean())
        has = np.array([any(c[i] == "1" and INPUT[b][i] == "1" for i in range(4)) for c in ORDER])
        fr.append(dict(task=t, method=b, n_subsets_with_input=int(has.sum()),
                       baseline_mean15=v.mean(), ours_mean15=o.mean(),
                       baseline_mean_with_input=v[has].mean(), ours_same_subsets=o[has].mean(),
                       baseline_all4=v[-1], ours_all4=o[-1],
                       baseline_best=v.max(), ours_wins_of_15=int((o > v).sum())))
pd.DataFrame(fr).to_csv(os.path.join(args.out, "fairness.csv"), index=False)

pd.set_option("display.width", 220)
print(S[["task", "cohort", "n", "pos", "mean15", "mean15_lo", "mean15_hi", "with_t1ce", "without_t1ce",
         "single", "all4", "all4_lo", "all4_hi", "brier_mean15", "ece_mean15", "ece_all4"]].round(3).to_string())
print(pd.DataFrame([cw])[["n", "pos", "mean15", "mean15_lo", "mean15_hi", "with_t1ce", "without_t1ce", "all4",
                          "n_idh_wt_with_codel_label", "codeleted_among_idh_wt"]].round(3).to_string())
print(pd.DataFrame(fr).round(3).to_string())
