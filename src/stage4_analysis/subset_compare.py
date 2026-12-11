#!/usr/bin/env python3
"""
subset_compare.py 1.0 - Table VI after the stacker refit: AUC at every sequence subset on the 140 held-out
patients for the final model (refit, blinded statistics) and the deep head alone, next to the five
re-implemented baselines (same patients, same development data). Counts the subsets each model wins,
with and without T1ce, and gives class-stratified paired bootstrap CIs.

    python subset_compare.py --refit-dir /kaggle/working/refit/lock/x_impute+dcls_e150__es__es+hc
    # optional: the baselines' per-patient held-out probabilities -> paired CIs against them too
    python subset_compare.py --refit-dir ... --baseline GMMAS=gmmas_lock_probs.csv --baseline PS-Net=psnet.csv
    # from the downloaded paper_data.zip (no Kaggle needed)
    python subset_compare.py --final paper_data/deep_lock_probs_ens.csv --deep paper_data/deep_head/deep_lock_probs_ens.csv

Reads (all written by head_arms_study.py --stage refit):
  <refit-dir>/deep_lock_probs_ens.csv            final model, per patient and subset (seed ensemble)
  <refit-dir>/plain_es/deep_lock_probs_ens.csv   deep head alone, per patient and subset
  <refit-dir>/meta.json -> source_lock/deep_lock_probs_ens.csv   the final model BEFORE the refit (optional)
A baseline file is long format: pid (or patient_id), combo (4 bits FLAIR,T1ce,T1,T2) or mods, task, prob.
Writes <out>/subset_compare.csv (one row per task x subset) and <out>/subset_compare.txt.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--refit-dir", default=os.path.join(os.environ.get("FINAL_OUT", "refit"), "lock", "x_impute+dcls_e150__es__es+hc"))
ap.add_argument("--final", default=None, help="per-patient csv of the final model (default <refit-dir>/deep_lock_probs_ens.csv; "
                "from paper_data.zip: paper_data/deep_lock_probs_ens.csv)")
ap.add_argument("--deep", default=None, help="per-patient csv of the deep head (default <refit-dir>/plain_es/deep_lock_probs_ens.csv; "
                "from paper_data.zip: paper_data/deep_head/deep_lock_probs_ens.csv)")
ap.add_argument("--before", default=None, help="per-patient csv of the final model before the refit "
                "(default: deep_lock_probs_ens.csv of the source lock folder in meta.json)")
ap.add_argument("--baseline", action="append", default=[], help="NAME=per-patient held-out probabilities")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=None)
A = ap.parse_args()
out = A.out or (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A.refit_dir))), "subset_compare")
                 if not A.final else os.path.join(os.path.dirname(os.path.abspath(A.final)), "subset_compare"))
os.makedirs(out, exist_ok=True)

ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
         "1110", "1101", "1011", "0111", "1111"]                    # paper column order (FLAIR,T1ce,T1,T2)
LAB = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2", "1100": "F+Tc", "1010": "F+T1",
       "1001": "F+T2", "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1",
       "1101": "F+Tc+T2", "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}
INV = {v: k for k, v in LAB.items()}
MMT = ["0001", "0100", "0010", "1000", "0101", "0110", "1010", "0011", "1001", "1100",
       "1110", "1011", "1101", "0111", "1111"]                      # order of the baseline lists below
BASE = {   # re-implementations, same 140 held-out patients (tex/scripts/make_tables.py, Table VI)
    "idh": {"RISEN": [0.507, 0.885, 0.614, 0.701, 0.885, 0.862, 0.699, 0.614, 0.701, 0.900, 0.895, 0.699, 0.900, 0.862, 0.895],
            "GMMAS": [0.623, 0.883, 0.588, 0.744, 0.906, 0.910, 0.734, 0.725, 0.747, 0.912, 0.914, 0.779, 0.919, 0.916, 0.932],
            "SSL-MISS-Net": [0.500, 0.671, 0.500, 0.767, 0.671, 0.671, 0.767, 0.500, 0.767, 0.884, 0.884, 0.767, 0.884, 0.671, 0.884],
            "Wu et al.": [0.500, 0.730, 0.500, 0.499, 0.730, 0.730, 0.499, 0.500, 0.499, 0.961, 0.961, 0.499, 0.961, 0.730, 0.961],
            "PS-Net": [0.589, 0.735, 0.530, 0.700, 0.698, 0.716, 0.604, 0.486, 0.732, 0.870, 0.896, 0.689, 0.915, 0.720, 0.940]},
    "grade": {"RISEN": [0.519, 0.932, 0.678, 0.717, 0.932, 0.929, 0.733, 0.678, 0.717, 0.941, 0.937, 0.733, 0.941, 0.929, 0.937],
              "GMMAS": [0.646, 0.956, 0.631, 0.701, 0.956, 0.954, 0.725, 0.740, 0.762, 0.963, 0.954, 0.774, 0.961, 0.961, 0.961],
              "SSL-MISS-Net": [0.500, 0.659, 0.500, 0.794, 0.659, 0.659, 0.794, 0.500, 0.794, 0.882, 0.882, 0.794, 0.882, 0.659, 0.882],
              "Wu et al.": [0.500, 0.708, 0.500, 0.637, 0.708, 0.708, 0.637, 0.500, 0.637, 0.956, 0.956, 0.637, 0.956, 0.708, 0.956],
              "PS-Net": [0.634, 0.823, 0.597, 0.689, 0.776, 0.808, 0.662, 0.578, 0.672, 0.917, 0.958, 0.677, 0.954, 0.757, 0.974]},
    "codel": {"GMMAS": [0.548, 0.746, 0.594, 0.647, 0.675, 0.738, 0.670, 0.599, 0.589, 0.728, 0.734, 0.649, 0.735, 0.720, 0.736],
              "SSL-MISS-Net": [0.500, 0.495, 0.500, 0.573, 0.495, 0.495, 0.573, 0.500, 0.573, 0.700, 0.700, 0.573, 0.700, 0.495, 0.700],
              "Wu et al.": [0.506, 0.704, 0.506, 0.573, 0.704, 0.704, 0.573, 0.506, 0.573, 0.862, 0.862, 0.573, 0.862, 0.704, 0.862],
              "PS-Net": [0.582, 0.494, 0.574, 0.560, 0.524, 0.517, 0.699, 0.568, 0.655, 0.600, 0.680, 0.698, 0.757, 0.517, 0.794]}}
NOTE = {"Wu et al.": "tumour box from the reference mask (oracle localisation)"}
TASKS = ["idh", "grade", "codel"]
NAMES = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q"}


def read_long(fp):
    d = pd.read_csv(fp, dtype={"pid": str, "patient_id": str, "combo": str})
    if "pid" not in d and "patient_id" in d:
        d = d.rename(columns={"patient_id": "pid"})
    if "combo" not in d and "mods" in d:
        d["combo"] = d.mods.map(INV)
    if "prob" not in d and "p" in d:
        d = d.rename(columns={"p": "prob"})
    d["combo"] = d.combo.astype(str).str.zfill(4)
    return d


def matrix(d, t, pids):
    q = d[d.task == t].pivot_table(index="pid", columns="combo", values="prob", aggfunc="first")
    return q.reindex(index=pids, columns=ORDER).values


def auc_cols(y, M):
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    R = rankdata(M, axis=0)
    return (R[y == 1].sum(0) - n1 * (n1 + 1) / 2.0) / (n0 * n1)


fin = read_long(A.final or os.path.join(A.refit_dir, "deep_lock_probs_ens.csv"))
dep = read_long(A.deep or os.path.join(A.refit_dir, "plain_es", "deep_lock_probs_ens.csv"))
models = {"Final model (refit)": fin, "Deep head": dep}
bef = A.before
if not bef and not A.final and os.path.exists(os.path.join(A.refit_dir, "meta.json")):
    src = json.load(open(os.path.join(A.refit_dir, "meta.json"))).get("source_lock")
    if src and os.path.exists(os.path.join(src, "deep_lock_probs_ens.csv")):
        bef = os.path.join(src, "deep_lock_probs_ens.csv")
if bef and os.path.exists(bef):
    models["Final model (before refit)"] = read_long(bef)
for spec in A.baseline:
    nm, fp = spec.split("=", 1)
    models[nm] = read_long(fp)
rng = np.random.default_rng(A.seed)
rows, L = [], []
P = L.append
P("=" * 118)
P("  AUC at every subset, 140 held-out patients (EGD 70 + UTSW 70); final model = refit with blinded statistics")
P("  baselines: re-implemented, trained on the same 411 development patients (Table VI); " +
  "; ".join(f"{k}: {v}" for k, v in NOTE.items()))
P("=" * 118)
for t in TASKS:
    lab = fin[(fin.task == t) & (fin.y >= 0)].drop_duplicates("pid")
    pids, y = lab.pid.tolist(), lab.y.values.astype(int)
    M = {nm: matrix(d, t, pids) for nm, d in models.items()}
    M = {nm: m for nm, m in M.items() if np.isfinite(m).all()}
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    draws = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(A.n_boot)]
    AU = {nm: auc_cols(y, m) for nm, m in M.items()}
    BO = {nm: np.array([auc_cols(y[ix], m[ix]) for ix in draws]) for nm, m in M.items()}
    base = {nm: dict(zip(MMT, v)) for nm, v in BASE[t].items()}
    # release: a baseline passed with --baseline NAME=<its held-out probabilities> replaces the
    # published table value of that NAME (a from-scratch run compares with its own baselines)
    for _nm in [s.split("=", 1)[0] for s in A.baseline]:
        if _nm in M:
            base[_nm] = dict(zip(ORDER, AU[_nm]))
    for k, c in enumerate(ORDER):
        bb = max(base, key=lambda n: base[n][c])
        r = {"task": t, "subset": LAB[c], "combo": c, "n": len(y), "pos": int(y.sum()), "with_t1ce": c[1] == "1"}
        for nm in M:
            r[nm] = AU[nm][k]
            r[nm + " lo"], r[nm + " hi"] = np.percentile(BO[nm][:, k], [2.5, 97.5])
        for nm in base:
            r[f"{nm} (table)"] = base[nm][c]
        r["best baseline"], r["best baseline AUC"] = bb, base[bb][c]
        f, dd = AU["Final model (refit)"][k], AU["Deep head"][k]
        r["final - best baseline"], r["deep - best baseline"] = f - base[bb][c], dd - base[bb][c]
        df = BO["Final model (refit)"][:, k] - BO["Deep head"][:, k]
        r["final - deep"], (r["final - deep lo"], r["final - deep hi"]) = f - dd, np.percentile(df, [2.5, 97.5])
        for nm in [n for n in M if n not in ("Final model (refit)", "Deep head", "Final model (before refit)")]:
            dv = BO["Final model (refit)"][:, k] - BO[nm][:, k]
            r[f"final - {nm} (paired)"] = f - AU[nm][k]
            r[f"final - {nm} lo"], r[f"final - {nm} hi"] = np.percentile(dv, [2.5, 97.5])
            r[f"final - {nm} p"] = float(min(1, 2 * min((dv <= 0).mean(), (dv >= 0).mean())))
        rows.append(r)
    R = pd.DataFrame([r for r in rows if r["task"] == t])
    P(f"\n{NAMES[t]}  (n = {len(y)}, {int(y.sum())} positive)")
    P("  " + " " * 26 + " ".join(f"{LAB[c]:>8s}" for c in ORDER) + "  Mean-15   worst")
    show = list(M) + list(base)
    for nm in show:
        v = R[nm].values if nm in M else R[f"{nm} (table)"].values
        P(f"  {nm[:26]:<26}" + " ".join(f"{x:8.3f}" for x in v) + f"  {np.mean(v):7.3f}  {np.min(v):6.3f}")
    bestv = R["best baseline AUC"].values
    P(f"  {'best baseline':<26}" + " ".join(f"{x:8.3f}" for x in bestv))
    for nm in ("Final model (refit)", "Deep head"):
        v = R[nm].values
        w = v > bestv
        wt, wn = int(w[R.with_t1ce.values].sum()), int(w[~R.with_t1ce.values].sum())
        P(f"  {nm}: best of all methods in {int(w.sum())}/15 subsets (with T1ce {wt}/8, without T1ce {wn}/7); "
          + ", ".join(f"beats {b} in {int((v > R[f'{b} (table)'].values).sum())}/15" for b in base))
    lo, hi = R["final - deep lo"].values, R["final - deep hi"].values
    P(f"  final - deep per subset: CI above 0 in {int((lo > 0).sum())}/15, below 0 in {int((hi < 0).sum())}/15")
    for nm in [n for n in M if n not in ("Final model (refit)", "Deep head", "Final model (before refit)")]:
        lo, hi = R[f"final - {nm} lo"].values, R[f"final - {nm} hi"].values
        P(f"  final - {nm} (paired, same patients): CI above 0 in {int((lo > 0).sum())}/15, below 0 in "
          f"{int((hi < 0).sum())}/15")
pd.DataFrame(rows).to_csv(os.path.join(out, "subset_compare.csv"), index=False)
txt = "\n".join(L)
print(txt)
open(os.path.join(out, "subset_compare.txt"), "w").write(txt + "\n")
print(f"\n-> {out}/subset_compare.csv, subset_compare.txt")
