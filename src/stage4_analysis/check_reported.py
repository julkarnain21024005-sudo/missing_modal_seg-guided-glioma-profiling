#!/usr/bin/env python3
"""
check_reported.py - compares the outputs of a run with the numbers printed in the paper, so that a re-run
can be checked in one step. Values are compared after rounding as printed (AUC, kappa, error: 3 or 2
decimals; percentages: 1 decimal).

    python check_reported.py [--final $FINAL_OUT]
    python check_reported.py --final <folder with an unzipped paper_data/ and the analysis outputs>

Files read (inside --final; a missing file is listed and its values are skipped):
  refit/refit_summary.csv (or paper_data/refit_summary.csv)  Mean-15 and ALL4 AUC, held-out and UCSF-PDGM
  paper_data/pooled_locked_deep_ens.csv                       held-out operating points (Table 6)
  paper_data/external_per_subset_metrics.csv                  UCSF-PDGM operating points (Table 6)
  lock_stats/lock_summary.csv, lock_stats/codel_within_idhmut.csv   95% CIs; 1p/19q within IDH-mutant
  stat_tests/per_patient_scores.csv, t1/t2/t4/t5 csv files          Table 12, kappas of Table 6
  stat_tests_ucsf/t5_kappa_*.csv                                    kappas of Table 6 (UCSF-PDGM)
  subset_compare/with_input.csv                                     Table 7 baselines (when their probabilities
                                                                    were given; typed published values are skipped)

A value matches when it equals the printed one within rounding (half a unit of the last printed digit,
plus a tenth, since the tables were typeset from rounded output). A re-run from the raw images retrains the
backbone and the heads on GPUs, whose kernels are not deterministic, so small differences are expected
there. From the same predictions (paper_data), every analysis is seeded and reproduces the printed values.
Exit code: 0 if every value found matches, 1 if any differs, 2 if no file was found.
"""
import argparse
import os
import sys

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--final", default=os.environ.get("FINAL_OUT", "."), help="output folder of the run (FINAL_OUT)")
ap.add_argument("--arm", default="x_impute+dcls_e150")
ap.add_argument("--out", default=None, help="csv of the comparison (default <final>/check_against_paper.csv)")
A = ap.parse_args()
T3 = (("idh", "IDH"), ("grade", "Grade"), ("codel", "1p/19q"))

# the paper's values: (where, what, task) -> printed value
PAPER = {
    # Tables 6 and 7, Section 4: AUC on the held-out set (EGD + UTSW, 140 patients)
    ("held-out", "proposed Mean-15 AUC"): {"idh": 0.914, "grade": 0.909, "codel": 0.734},
    ("held-out", "proposed ALL4 AUC"): {"idh": 0.939, "grade": 0.954, "codel": 0.806},
    ("held-out", "deep head Mean-15 AUC (Table 11)"): {"idh": 0.888, "grade": 0.881, "codel": 0.659},
    # Table 6, Section 4: UCSF-PDGM
    ("UCSF-PDGM", "proposed Mean-15 AUC"): {"idh": 0.889, "grade": 0.905, "codel": 0.800},
    ("UCSF-PDGM", "proposed ALL4 AUC"): {"idh": 0.944, "grade": 0.966, "codel": 0.890},
    ("UCSF-PDGM", "deep head Mean-15 AUC"): {"idh": 0.795, "grade": 0.858, "codel": 0.769},
    # Section 4: 95% CIs on the held-out set
    ("held-out", "Mean-15 AUC 95% CI low"): {"idh": 0.879, "grade": 0.868, "codel": 0.646},
    ("held-out", "Mean-15 AUC 95% CI high"): {"idh": 0.942, "grade": 0.945, "codel": 0.809},
    ("held-out", "ALL4 AUC 95% CI low"): {"idh": 0.893, "grade": 0.910, "codel": 0.706},
    ("held-out", "ALL4 AUC 95% CI high"): {"idh": 0.975, "grade": 0.987, "codel": 0.889},
    # Section 4: 1p/19q within the held-out IDH-mutant subgroup
    ("held-out IDH-mutant", "1p/19q Mean-15 AUC"): {"codel": 0.628},
    ("held-out IDH-mutant", "1p/19q Mean-15 AUC 95% CI low"): {"codel": 0.516},
    ("held-out IDH-mutant", "1p/19q Mean-15 AUC 95% CI high"): {"codel": 0.724},
    ("held-out IDH-mutant", "1p/19q mean AUC, subsets with T1ce"): {"codel": 0.638},
    ("held-out IDH-mutant", "1p/19q mean AUC, subsets without T1ce"): {"codel": 0.617},
    # Table 6, Mean-15 rows (%)
    ("held-out", "Mean-15 bAcc %"): {"idh": 83.0, "grade": 84.4, "codel": 67.5},
    ("held-out", "Mean-15 sensitivity %"): {"idh": 82.8, "grade": 86.2, "codel": 83.8},
    ("held-out", "Mean-15 specificity %"): {"idh": 83.1, "grade": 82.7, "codel": 51.2},
    ("held-out", "Mean-15 PPV %"): {"idh": 85.4, "grade": 86.5, "codel": 55.6},
    ("held-out", "Mean-15 NPV %"): {"idh": 80.8, "grade": 82.5, "codel": 82.6},
    ("held-out", "Mean-15 F1 %"): {"idh": 83.9, "grade": 86.3, "codel": 66.4},
    ("UCSF-PDGM", "Mean-15 bAcc %"): {"idh": 78.8, "grade": 83.5, "codel": 73.0},
    ("UCSF-PDGM", "Mean-15 sensitivity %"): {"idh": 71.0, "grade": 87.8, "codel": 79.3},
    ("UCSF-PDGM", "Mean-15 specificity %"): {"idh": 86.5, "grade": 79.1, "codel": 66.6},
    ("UCSF-PDGM", "Mean-15 PPV %"): {"idh": 61.5, "grade": 53.7, "codel": 6.1},
    ("UCSF-PDGM", "Mean-15 NPV %"): {"idh": 92.1, "grade": 96.1, "codel": 99.3},
    ("UCSF-PDGM", "Mean-15 F1 %"): {"idh": 64.3, "grade": 66.1, "codel": 11.1},
    # Tables 6 and 12: Cohen's kappa, mean over the subsets (vs ground truth; vs the ALL4 decision)
    ("held-out", "kappa vs truth, mean"): {"idh": 0.66, "grade": 0.69, "codel": 0.33},
    ("held-out", "kappa vs ALL4, mean"): {"idh": 0.67, "grade": 0.73, "codel": 0.56},
    ("UCSF-PDGM", "kappa vs truth, mean"): {"idh": 0.54, "grade": 0.54, "codel": 0.07},
    ("UCSF-PDGM", "kappa vs ALL4, mean"): {"idh": 0.63, "grade": 0.68, "codel": 0.39},
    # Table 12, proposed row: squared error (mean of 15 subsets) and |p(subset) - p(ALL4)| (mean of 14)
    ("held-out", "error (Table 12)"): {"idh": 0.143, "grade": 0.130, "codel": 0.243},
    ("held-out", "shift (Table 12)"): {"idh": 0.144, "grade": 0.142, "codel": 0.104},
}
# Table 7, proposed row: held-out AUC at each subset (bits FLAIR, T1ce, T1, T2)
ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
         "1110", "1101", "1011", "0111", "1111"]
LAB = dict(zip(ORDER, ["FLAIR", "T1ce", "T1", "T2", "F+Tc", "F+T1", "F+T2", "Tc+T1", "Tc+T2", "T1+T2",
                       "F+Tc+T1", "F+Tc+T2", "F+T1+T2", "Tc+T1+T2", "ALL4"]))
T7 = {"idh": [0.852, 0.924, 0.774, 0.934, 0.951, 0.859, 0.935, 0.939, 0.953, 0.897, 0.943, 0.942, 0.914, 0.949, 0.939],
      "grade": [0.818, 0.967, 0.789, 0.893, 0.963, 0.818, 0.901, 0.954, 0.960, 0.858, 0.961, 0.954, 0.890, 0.962, 0.954],
      "codel": [0.704, 0.710, 0.672, 0.690, 0.750, 0.749, 0.734, 0.729, 0.761, 0.700, 0.778, 0.740, 0.717, 0.765, 0.806]}
for t, v in T7.items():
    for c, a in zip(ORDER, v):
        PAPER.setdefault(("held-out", f"proposed AUC {LAB[c]} (Table 7)"), {})[t] = a
# Table 7, baselines (checked only when their probabilities were given): Mean-15, With input (Base., Prop.)
T7B = {"idh": {"RISEN": (0.813, 0.834, 0.912), "GMMAS": (0.815, 0.815, 0.914), "SSL-MISS-Net": (0.719, 0.774, 0.925),
               "Wu et al.": (0.684, 0.730, 0.925), "PS-Net": (0.721, 0.721, 0.914),
               "Wu et al. (random subsets)": (0.874, 0.874, 0.914), "PS-Net (random subsets)": (0.777, 0.777, 0.914)},
       "grade": {"RISEN": (0.842, 0.860, 0.911), "GMMAS": (0.843, 0.843, 0.909), "SSL-MISS-Net": (0.723, 0.778, 0.925),
                 "Wu et al.": (0.714, 0.767, 0.925), "PS-Net": (0.765, 0.765, 0.909),
                 "Wu et al. (random subsets)": (0.880, 0.880, 0.909), "PS-Net (random subsets)": (0.791, 0.791, 0.909)},
       "codel": {"GMMAS": (0.674, 0.674, 0.734), "SSL-MISS-Net": (0.571, 0.589, 0.745),
                 "Wu et al.": (0.672, 0.713, 0.745), "PS-Net": (0.614, 0.614, 0.734),
                 "Wu et al. (random subsets)": (0.647, 0.647, 0.734), "PS-Net (random subsets)": (0.591, 0.591, 0.734)}}
for t, bl in T7B.items():
    for m, (a, b, c) in bl.items():
        PAPER.setdefault(("held-out", f"{m} Mean-15 AUC (Table 7)"), {})[t] = a
        PAPER.setdefault(("held-out", f"{m} with input, Base. (Table 7)"), {})[t] = b
        PAPER.setdefault(("held-out", f"{m} with input, Prop. (Table 7)"), {})[t] = c
# Table 12, baselines: error, its Holm p, shift, its Holm p, McNemar (subsets better / worse, Holm), kappa, kappa4
T12 = {"idh": {"RISEN": (0.170, 0.072, 0.164, 0.051, 4, 0, 0.48, 0.63), "GMMAS": (0.246, 0, 0.246, 0, 7, 0, 0.43, 0.50),
               "SSL-MISS-Net": (0.309, 0, 0.277, 0, 8, 0, 0.30, 0.39), "Wu et al.": (0.302, 0, 0.336, 0, 10, 0, 0.30, 0.36),
               "PS-Net": (0.231, 0, 0.296, 0, 10, 0, 0.29, 0.28)},
       "grade": {"RISEN": (0.148, 0.191, 0.165, 0.029, 2, 0, 0.55, 0.65), "GMMAS": (0.200, 0, 0.238, 0, 7, 0, 0.51, 0.54),
                 "SSL-MISS-Net": (0.289, 0, 0.282, 0, 8, 0, 0.34, 0.45),
                 "Wu et al.": (0.304, 0, 0.352, 0, 10, 0, 0.34, 0.39), "PS-Net": (0.240, 0, 0.251, 0, 11, 0, 0.35, 0.33)},
       "codel": {"GMMAS": (0.331, 0, 0.195, 0, 0, 0, 0.07, 0.19), "SSL-MISS-Net": (0.324, 0, 0.176, 0, 2, 0, 0.06, 0.33),
                 "Wu et al.": (0.341, 0, 0.263, 0, 3, 0, 0.15, 0.29), "PS-Net": (0.276, 0.030, 0.266, 0, 3, 0, 0.16, 0.22)}}
# p printed as "<0.001" is stored as 0 and compared as "below 0.001"
T12K = ("error", "error p (Holm)", "shift", "shift p (Holm)", "McNemar better", "McNemar worse", "kappa", "kappa4")
for t, bl in T12.items():
    for m, vals in bl.items():
        for k, v in zip(T12K, vals):
            PAPER.setdefault(("held-out", f"{m} {k} (Table 12)"), {})[t] = v


def first(*rel):
    for r in rel:
        p = os.path.join(A.final, r)
        if os.path.exists(p):
            return p
    return None


missing, found = [], {}


def need(name, *rel):
    p = first(*rel)
    if p is None:
        missing.append(f"{name}: {' or '.join(rel)}")
    return p


# ── values of this run ────────────────────────────────────────────────────────────────────────────────
p = need("refit summary", "refit/refit_summary.csv", "paper_data/refit_summary.csv", "refit_summary.csv")
if p:
    S = pd.read_csv(p)
    r = S[S.arm == A.arm].iloc[0]
    for t, _ in T3:
        found[("held-out", "proposed Mean-15 AUC", t)] = r[f"lock_refit_stacked_{t}_mean15"]
        found[("held-out", "proposed ALL4 AUC", t)] = r[f"lock_refit_stacked_{t}_all4"]
        found[("held-out", "deep head Mean-15 AUC (Table 11)", t)] = r[f"lock_deep_{t}_mean15"]
        found[("UCSF-PDGM", "proposed Mean-15 AUC", t)] = r.get(f"ext_refit_stacked_{t}_mean15")
        found[("UCSF-PDGM", "proposed ALL4 AUC", t)] = r.get(f"ext_refit_stacked_{t}_all4")
        found[("UCSF-PDGM", "deep head Mean-15 AUC", t)] = r.get(f"ext_deep_{t}_mean15")

p = need("held-out summary", "lock_stats/lock_summary.csv")
if p:
    L = pd.read_csv(p)
    for t, _ in T3:
        x = L[(L.task == t) & (L.cohort == "lock")].iloc[0]
        for k, c in (("Mean-15 AUC 95% CI low", "mean15_lo"), ("Mean-15 AUC 95% CI high", "mean15_hi"),
                     ("ALL4 AUC 95% CI low", "all4_lo"), ("ALL4 AUC 95% CI high", "all4_hi")):
            found[("held-out", k, t)] = x[c]
p = need("1p/19q within IDH-mutant", "lock_stats/codel_within_idhmut.csv")
if p:
    x = pd.read_csv(p).iloc[0]
    for k, c in (("1p/19q Mean-15 AUC", "mean15"), ("1p/19q Mean-15 AUC 95% CI low", "mean15_lo"),
                 ("1p/19q Mean-15 AUC 95% CI high", "mean15_hi"),
                 ("1p/19q mean AUC, subsets with T1ce", "with_t1ce"),
                 ("1p/19q mean AUC, subsets without T1ce", "without_t1ce")):
        found[("held-out IDH-mutant", k, "codel")] = x[c]

OP = (("bAcc", "bacc"), ("sensitivity", "sens"), ("specificity", "spec"), ("PPV", "ppv"), ("NPV", "npv"),
      ("F1", "f1"))
p = need("held-out operating points", "paper_data/pooled_locked_deep_ens.csv", "pooled_locked_deep_ens.csv",
         f"lock/{A.arm}__es__es+hc/pooled_locked_deep_ens.csv")
if p:
    E = pd.read_csv(p, dtype={"combo": str})
    for t, _ in T3:
        x = E[E.task == t]
        for k, c in OP:
            found[("held-out", f"Mean-15 {k} %", t)] = 100 * x[c].mean()
p = need("UCSF-PDGM operating points", "paper_data/external_per_subset_metrics.csv", "external_per_subset_metrics.csv")
if p:
    U = pd.read_csv(p)
    U = U[U.model == f"{A.arm}@es+hc"]
    for t, tn in T3:
        for k, c in OP:
            x = U[(U.metric == c) & (U.task == tn)]
            if len(x):
                found[("UCSF-PDGM", f"Mean-15 {k} %", t)] = 100 * x["Mean-15"].iloc[0]

TN = dict(T3)
for where, folder in (("held-out", "stat_tests"), ("UCSF-PDGM", "stat_tests_ucsf")):
    for k, f in (("kappa vs truth, mean", "t5_kappa_truth.csv"), ("kappa vs ALL4, mean", "t5_kappa_full_vs_incomplete.csv")):
        p = need(f"{where} kappa", f"{folder}/{f}")
        if p:
            K = pd.read_csv(p)
            K = K[K.model == "Proposed"]
            for t, tn in T3:
                found[(where, k, t)] = K[K.task == tn].kappa.mean()
p = need("Table 12 error and shift", "stat_tests/per_patient_scores.csv")
if p:
    P = pd.read_csv(p)
    P = P[P.model == "Proposed"]
    for t, _ in T3:
        found[("held-out", "error (Table 12)", t)] = P[P.task == t].sq_error_mean15.mean()
        found[("held-out", "shift (Table 12)", t)] = P[P.task == t].abs_shift_mean14.mean()
pe = first("paper_data/pooled_locked_deep_ens.csv", "pooled_locked_deep_ens.csv",
           f"lock/{A.arm}__es__es+hc/pooled_locked_deep_ens.csv")
if pe:
    E2 = pd.read_csv(pe, dtype={"combo": str})
    E2["combo"] = E2.combo.str.zfill(4)
    for t, _ in T3:
        for c in ORDER:
            x = E2[(E2.task == t) & (E2.combo == c)]
            if len(x):
                found[("held-out", f"proposed AUC {LAB[c]} (Table 7)", t)] = x.lock_auc.iloc[0]

# baselines: only from their probabilities (typed published values are not a reproduction)
p = first("subset_compare/with_input.csv")
if p:
    W = pd.read_csv(p)
    W = W[W.source == "probabilities"]
    for _, r in W.iterrows():
        found[("held-out", f"{r.method} Mean-15 AUC (Table 7)", r.task)] = r.mean15
        found[("held-out", f"{r.method} with input, Base. (Table 7)", r.task)] = r.with_input_base
        found[("held-out", f"{r.method} with input, Prop. (Table 7)", r.task)] = r.with_input_prop
TK = {"IDH": "idh", "Grade": "grade", "1p/19q": "codel"}
p1, p2, p4 = first("stat_tests/t1_error_ttest.csv"), first("stat_tests/t2_robustness_ttest.csv"), first("stat_tests/t4_mcnemar.csv")
pk, pk4 = first("stat_tests/t5_kappa_truth.csv"), first("stat_tests/t5_kappa_full_vs_incomplete.csv")
if p1 and os.path.getsize(p1) > 1:
    for fp, k, kp in ((p1, "error", "error p (Holm)"), (p2, "shift", "shift p (Holm)")):
        for _, r in pd.read_csv(fp).iterrows():
            found[("held-out", f"{r.other} {k} (Table 12)", TK[r.task])] = r.mean_other
            found[("held-out", f"{r.other} {kp} (Table 12)", TK[r.task])] = r.p_holm
    M4 = pd.read_csv(p4)
    for (tn, m), g in M4.groupby(["task", "other"]):
        sig = g.p_holm < 0.05
        found[("held-out", f"{m} McNemar better (Table 12)", TK[tn])] = int((sig & (g.b_only_ours > g.c_only_other)).sum())
        found[("held-out", f"{m} McNemar worse (Table 12)", TK[tn])] = int((sig & (g.b_only_ours < g.c_only_other)).sum())
    for fp, k in ((pk, "kappa"), (pk4, "kappa4")):
        K = pd.read_csv(fp)
        for (tn, m), g in K[K.model != "Proposed"].groupby(["task", "model"]):
            found[("held-out", f"{m} {k} (Table 12)", TK[tn])] = g.kappa.mean()

# ── comparison ────────────────────────────────────────────────────────────────────────────────────────
rows = []
for (where, what), vals in PAPER.items():
    for t, v in vals.items():
        got = found.get((where, what, t))
        if got is None or pd.isna(got):
            continue
        if "McNemar" in what:
            printed, ok = int(got), int(got) == v
        elif "p (Holm)" in what and v == 0:                  # printed as "<0.001"
            printed, ok = float(got), float(got) < 0.001
        else:   # equal to the printed value within its rounding (+ a tenth: tables typeset from rounded output)
            dec = 1 if what.endswith("%") else (2 if ("kappa" in what) else 3)
            printed = float(got)
            ok = abs(printed - v) <= 0.55 * 10 ** (-dec)
        rows.append({"cohort": where, "value": what, "task": TN[t], "paper": v, "this_run": float(got), "match": ok})
if not rows:
    print(f"no output of a run found in {A.final}; looked for:\n  " + "\n  ".join(missing))
    sys.exit(2)
R = pd.DataFrame(rows)
out = A.out or os.path.join(A.final, "check_against_paper.csv")
R.to_csv(out, index=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 500)
print(R.to_string(index=False, formatters={"paper": "{:g}".format, "this_run": "{:.4f}".format}))
n_bad = int((~R.match).sum())
print(f"\n{len(R)} values compared with the paper: {len(R) - n_bad} match, {n_bad} differ")
if missing:
    print("not found (values skipped):\n  " + "\n  ".join(missing))
print(f"-> {out}")
sys.exit(1 if n_bad else 0)
