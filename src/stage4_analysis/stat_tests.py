#!/usr/bin/env python3
"""
stat_tests.py 1.7 - patient-level statistical tests of the proposed model (frozen backbone, deep
heads, logistic stacker with the 31 statistics) against competing methods, separately for
IDH, grade and 1p/19q, on the same held-out patients (or on UCSF-PDGM with --cohort external).

  1. Paired t-test, prediction error : per patient, squared error (p - y)^2 averaged over the 15 subsets
  2. Paired t-test, robustness       : per patient, |p(subset) - p(ALL4)| averaged over the 14 incomplete subsets
  3. Bland-Altman                    : p(subset) - p(ALL4) for each incomplete subset: mean bias, 95% limits
  4. McNemar (per subset)            : correct / incorrect of the same patients; exact binomial when the
                                       discordant count b + c < 25, else chi-square with continuity correction
  5. Cohen's kappa                   : (a) predicted class vs ground truth, per subset;
                                       (b) ALL4 predicted class vs each incomplete subset's predicted class
  7. AUC difference (Table 7)        : proposed minus other, per subset and for Mean-15, paired class-stratified
                                       patient bootstrap (--n-boot draws): 95% CI and two-sided p; Holm over the
                                       compared methods (Mean-15) or over the 15 subsets
  6. Predicted vs actual class       : per subset, 2 x 2 table (actual x predicted), two-sided chi-square test
                                       of independence (Yates-corrected); two-sided Fisher exact test when an
                                       expected count is below 5; with Cohen's kappa, accuracy, sensitivity and
                                       specificity, for the proposed pipeline and every other model

Nothing is fitted on the held-out patients. The proposed model's classes use its own thresholds (Youden on the
development out-of-fold predictions, per task and subset, stored in lock_predictions.csv). A baseline given
--baseline-val gets Youden thresholds per task and subset from its own validation predictions (the 61 patients
used for its checkpoint and threshold selection); otherwise the threshold in its file, else --baseline-thr (0.5).

    # after run/07_analysis.sh, or from an unzipped paper_data folder
    python stat_tests.py \\
        --pred paper_data/figdata/x_impute+dcls_e150__es+hc/lock_predictions.csv \\
        --baseline "GMMAS=<gmmas held-out probs.csv>" --baseline "PS-Net=<vdv_probs_<arm>_lock.csv>" \\
        --baseline "RISEN=<...>" --baseline "SSL-MISS-Net=<...>" --baseline "Wu et al.=<...>" \\
        --out stat_tests
    # UCSF-PDGM: --cohort external --pred .../external_predictions.csv (baselines: their UCSF files)

Baseline file (one per method), long format, column names matched case-insensitively:
    patient id  : pid | patient_id | patient | id | subject
    subset      : combo (4 bits in the order FLAIR, T1ce, T1, T2, e.g. 0101)  or  mods (e.g. Tc+T2, ALL4)
    task        : task (idh | grade | codel; 1p19q, 1p/19q, codeletion accepted)
    probability : prob | p | p1 | prob_pos | probability   (of the positive class: IDH-mutant, grade 2-3,
                  codeleted - the same coding as ours; the labels are checked against ours)
    optional    : y | label (checked), thr | threshold (used for the classes)
Wide files without a task column are accepted with one column per task (p_idh, idh_prob, idh, ...).
A subset a baseline cannot use (no input, e.g. RISEN without T2) is filled with --no-input-prob (0.5) and
listed in the output; --missing skip uses only the subsets the baseline has instead.

Outputs in --out: t1_error_ttest.csv, t2_robustness_ttest.csv, t3_bland_altman.csv, t4_mcnemar.csv,
t5_kappa_truth.csv, t5_kappa_full_vs_incomplete.csv, t6_predicted_vs_actual.csv, t7_auc_bootstrap.csv, auc_per_subset.csv, per_patient_scores.csv, summary.txt,
bland_altman_<task>.pdf/.png.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

VERSION = "stat_tests 1.7"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pred", required=True, help="lock_predictions.csv or external_predictions.csv of the figure data (figdata)")
ap.add_argument("--cohort", choices=["lock", "external"], default="lock")
ap.add_argument("--baseline", action="append", default=[], help='"NAME=path.csv" (repeat per method)')
ap.add_argument("--baseline-val", action="append", default=[],
                help='"NAME=validation probs.csv": that baseline\'s classes use Youden thresholds (per task and '
                     'subset) from its own validation predictions, as our model uses its development data')
ap.add_argument("--filter", action="append", default=[],
                help='"NAME:column=value": keep only these rows of that baseline\'s files (e.g. the reported arm '
                     'when one file holds several arms); applies to its held-out and validation files')
ap.add_argument("--average-duplicates", action="store_true",
                help="average rows that repeat a patient, task and subset with different values (e.g. seeds); "
                     "default: stop and list the columns that tell them apart")
ap.add_argument("--baseline-thr", type=float, default=0.5, help="class threshold of a baseline file without one")
ap.add_argument("--no-input-prob", type=float, default=0.5, help="probability for a subset a baseline cannot use")
ap.add_argument("--missing", choices=["fill", "skip"], default="fill")
ap.add_argument("--with-deep", action="store_true", help="also add the deep head alone as a comparator (internal check, not for the paper)")
ap.add_argument("--exact-below", type=int, default=25, help="McNemar: exact binomial test when b + c is below this")
ap.add_argument("--min-overlap", type=float, default=0.9, help="share of our patients a baseline must cover")
ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap draws for test 7")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default="stat_tests")
ap.add_argument("--formats", default="pdf,png")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)

TASKS = ["idh", "grade", "codel"]
TN = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q"}
POS = {"idh": "IDH-mutant", "grade": "grade 2-3", "codel": "codeleted"}
ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
         "1110", "1101", "1011", "0111", "1111"]                      # bits: FLAIR, T1ce, T1, T2
LAB = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2", "1100": "F+Tc", "1010": "F+T1",
       "1001": "F+T2", "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1",
       "1101": "F+Tc+T2", "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}
FULL, INC = "1111", ORDER[:-1]
OURS = "Proposed"
L = []


def say(s=""):
    print(s)
    L.append(s)


# ── reading ───────────────────────────────────────────────────────────────────────────────────────────────
TOK = {"flair": 0, "f": 0, "t2f": 0, "t2flair": 0, "t1ce": 1, "tc": 1, "t1c": 1, "t1gd": 1, "t1-ce": 1,
       "t1post": 1, "t1ce/t1gd": 1, "t1": 2, "t1n": 2, "t2": 3, "t2w": 3}


def to_combo(v):
    s = str(v).strip()
    if s.lower() in ("all4", "all", "full", "1111"):
        return FULL
    bits = re.sub(r"[^01]", "", s)
    if re.fullmatch(r"[\s(\[]*[01][\s,;]*[01][\s,;]*[01][\s,;]*[01][\s)\]]*", s) or (s.isdigit() and len(s) <= 4):
        return bits.zfill(4)
    b = ["0"] * 4
    for tok in re.split(r"[+,&\s]+", s.lower()):
        if not tok:
            continue
        if tok not in TOK:
            return None
        b[TOK[tok]] = "1"
    return "".join(b)


def task_of(v):
    s = re.sub(r"[^a-z0-9]", "", str(v).lower())
    if s.startswith("idh"):
        return "idh"
    if s.startswith("grade") or s in ("who", "lgg", "gradebin"):
        return "grade"
    if "19q" in s or s.startswith("codel") or s.startswith("1p"):
        return "codel"
    return None


FILT = {}
for spec in A.filter:
    if ":" not in spec or "=" not in spec.split(":", 1)[1]:
        sys.exit(f'STOP: --filter "{spec}": use NAME:column=value')
    nm, rest = spec.split(":", 1)
    col, val = rest.split("=", 1)
    FILT.setdefault(nm.strip(), []).append((col.strip(), val.strip()))


def read_baseline(fp, name):
    d = pd.read_csv(fp, dtype=str)
    base = name.replace(" (validation)", "")
    for col, val in FILT.get(base, []) + (FILT.get(name, []) if name != base else []):
        hit = next((c for c in d.columns if c.lower() == col.lower()), None)
        if hit is None:                                  # e.g. a one-arm held-out file: nothing to filter;
            print(f"  {name}: no column '{col}' in this file - filter not applied "  # mixed rows still stop
                  f"(columns: {list(d.columns)})")
            continue
        n0 = len(d)
        d = d[d[hit].astype(str).str.strip() == val]
        print(f"  {name}: {hit} = {val}: {len(d)} of {n0} rows kept")
        if d.empty:
            sys.exit(f"STOP: {name}: no rows with {hit} = {val}")
    raw_d = d
    low = {c.lower(): c for c in d.columns}
    pick = lambda *ns: next((low[n] for n in ns if n in low), None)
    c_pid = pick("pid", "patient_id", "patient", "id", "subject", "case")
    c_task = pick("task")
    if c_task is None:                                   # wide: one probability column per task
        wide = {}
        for t in TASKS:
            alias = {"idh": ["idh"], "grade": ["grade"], "codel": ["codel", "1p19q", "codeletion"]}[t]
            for a in alias:
                c = pick(f"p_{a}", f"prob_{a}", f"{a}_prob", f"{a}_p", a)
                if c:
                    wide[c] = t
                    break
        if not wide:
            sys.exit(f"STOP: {name}: no task column and no per-task probability columns in {list(d.columns)}")
        keep = [c for c in d.columns if c not in wide]
        d = d.melt(id_vars=keep, value_vars=list(wide), var_name="_task", value_name="_prob")
        d["_task"] = d["_task"].map(wide)
        c_task, c_prob = "_task", "_prob"
    else:
        c_prob = pick("prob", "p", "p1", "prob_pos", "p_pos", "probability", "prob1", "score")
    c_combo = pick("combo", "bits", "subset_bits")
    c_mods = pick("mods", "subset", "modalities", "combo_name", "sequences")
    c_y, c_thr = pick("y", "label", "target"), pick("thr", "threshold")
    miss = [k for k, v in (("patient id", c_pid), ("probability", c_prob), ("subset", c_combo or c_mods)) if v is None]
    if miss:
        sys.exit(f"STOP: {name}: no {miss} column in {fp}; columns are {list(d.columns)}")
    out = pd.DataFrame({"pid": d[c_pid].astype(str).str.strip(), "task": d[c_task].map(task_of),
                        "prob": pd.to_numeric(d[c_prob], errors="coerce")})
    out["combo"] = (d[c_combo] if c_combo else d[c_mods]).map(to_combo)
    out["y"] = pd.to_numeric(d[c_y], errors="coerce") if c_y else np.nan
    out["thr"] = pd.to_numeric(d[c_thr], errors="coerce") if c_thr else A.baseline_thr
    bad = out.combo.isna() | out.task.isna() | out.prob.isna()
    if bad.any():
        ex = d.loc[bad.values].head(3).to_dict("records")
        sys.exit(f"STOP: {name}: {int(bad.sum())} rows with an unreadable subset, task or probability, e.g. {ex}")
    if ((out.prob < 0) | (out.prob > 1)).any():
        sys.exit(f"STOP: {name}: probabilities outside [0, 1] (logits?) in {fp}")
    dup = out.duplicated(["pid", "task", "combo"], keep=False)
    if dup.any():
        spread = out[dup].groupby(["pid", "task", "combo"]).prob.agg(lambda s: s.max() - s.min()).max()
        if spread > 1e-9 and not A.average_duplicates:
            dd = raw_d.reset_index(drop=True).loc[dup.values]
            used = {c for c in (c_pid, c_task, c_combo, c_mods, c_prob, c_y, c_thr) if c} | {"_task", "_prob"}
            cand = []
            for c in dd.columns:
                if c in used:
                    continue
                u = dd[c].dropna().astype(str).unique()
                if 1 < len(u) <= 50:
                    cand.append(f"{c} = {sorted(u)[:8]}")
            sys.exit(f"STOP: {name}: {int(dup.sum())} rows repeat a patient, task and subset with different "
                     f"probabilities (largest spread {spread:.2f}): the file holds several arms, checkpoints or "
                     f"seeds. Columns that tell them apart: {cand or 'none found'}.\n      Keep the reported arm "
                     f'with --filter "{base}:<column>=<value>", or pass --average-duplicates for seeds of one arm')
        print(f"  [note] {name}: {int(dup.sum())} duplicated rows (largest spread {spread:.2e}) averaged")
        out = out.groupby(["pid", "task", "combo"], as_index=False).agg(prob=("prob", "mean"), y=("y", "first"),
                                                                       thr=("thr", "first"))
    return out


def read_ours(fp):
    d = pd.read_csv(fp, dtype={"pid": str, "combo": str})
    need = {"pid", "task", "combo", "y", "p_stacked", "thr_stacked"}
    if need - set(d.columns):
        sys.exit(f"STOP: {fp} lacks {sorted(need - set(d.columns))}: pass figdata/<arm>__es+hc/lock_predictions.csv")
    d["combo"] = d.combo.astype(str).str.zfill(4)
    m = {OURS: d.rename(columns={"p_stacked": "prob", "thr_stacked": "thr"})[["pid", "task", "combo", "y", "prob", "thr"]]}
    if A.with_deep and {"p_deep", "thr_deep"} <= set(d.columns):
        m["Deep head (ours)"] = d.rename(columns={"p_deep": "prob", "thr_deep": "thr"})[
            ["pid", "task", "combo", "y", "prob", "thr"]]
    return d, m


# ── statistics helpers ───────────────────────────────────────────────────────────────────────────────────────
def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return out
    o = ok[np.argsort(p[ok])]
    m, run = len(o), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def paired_t(a, b):
    """a - b per patient: mean, 95% CI, t, df, two-sided p, one-sided p (a < b), dz, Wilcoxon p."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    sd = d.std(ddof=1)
    r = {"n": n, "mean_ours": float(np.mean(a)), "mean_other": float(np.mean(b)), "mean_diff": float(d.mean()),
         "sd_diff": float(sd)}
    if n < 3 or sd == 0:
        r.update(ci_lo=np.nan, ci_hi=np.nan, t=np.nan, df=n - 1, p_two_sided=np.nan, p_ours_lower=np.nan,
                 cohen_dz=np.nan, p_wilcoxon=np.nan)
        return r
    t, p2 = stats.ttest_rel(a, b)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    try:
        pw = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        pw = np.nan
    r.update(ci_lo=float(d.mean() - h), ci_hi=float(d.mean() + h), t=float(t), df=n - 1, p_two_sided=float(p2),
             p_ours_lower=float(stats.t.cdf(t, n - 1)), cohen_dz=float(d.mean() / sd), p_wilcoxon=pw)
    return r


def mcnemar(ca, cb):
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    if b + c == 0:
        return b, c, np.nan, 1.0, "none (no discordant pairs)"
    if b + c < A.exact_below:
        return b, c, np.nan, float(stats.binomtest(b, b + c, 0.5).pvalue), "exact binomial"
    chi = (abs(b - c) - 1.0) ** 2 / (b + c)
    return b, c, float(chi), float(stats.chi2.sf(chi, 1)), "chi-square, continuity corrected"


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = len(a)
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)))
    if pe >= 1.0:
        return np.nan, np.nan, np.nan, np.nan, po
    k = (po - pe) / (1 - pe)
    se = np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    return float(k), float(se), float(k - 1.96 * se), float(k + 1.96 * se), po


def assoc(pred, truth):
    """2 x 2 actual x predicted: counts, two-sided chi-square (Yates) and Fisher exact."""
    pred, truth = np.asarray(pred, int), np.asarray(truth, int)
    tp, fn = int(np.sum((truth == 1) & (pred == 1))), int(np.sum((truth == 1) & (pred == 0)))
    fp, tn = int(np.sum((truth == 0) & (pred == 1))), int(np.sum((truth == 0) & (pred == 0)))
    r = {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "accuracy": (tp + tn) / max(tp + fn + fp + tn, 1),
         "sensitivity": tp / (tp + fn) if tp + fn else np.nan, "specificity": tn / (tn + fp) if tn + fp else np.nan}
    tab = np.array([[tp, fn], [fp, tn]])
    if (tab.sum(0) == 0).any() or (tab.sum(1) == 0).any():
        r.update(chi2=np.nan, p_chi2=np.nan, min_expected=np.nan, p_fisher=np.nan, p=np.nan,
                 test="undefined (one class only)")
        return r
    chi, pc, _, ex = stats.chi2_contingency(tab, correction=True)
    pf = float(stats.fisher_exact(tab, alternative="two-sided")[1])
    small = float(ex.min()) < 5
    r.update(chi2=float(chi), p_chi2=float(pc), min_expected=float(ex.min()), p_fisher=pf,
             p=pf if small else float(pc), test="Fisher exact, two-sided" if small else "chi-square (Yates), two-sided")
    return r


def youden(p, yv):
    """Threshold maximising sensitivity + specificity - 1 (classes p >= thr); None if nothing separates."""
    p, yv = np.asarray(p, float), np.asarray(yv, int)
    if yv.min() == yv.max():
        return None
    best, thr = 0.0, None
    for c in np.unique(p)[::-1]:                         # highest threshold first: ties keep the highest,
        pr = p >= c                                      # as sklearn's roc_curve + argmax
        j = pr[yv == 1].mean() - pr[yv == 0].mean()
        if j > best + 1e-12:
            best, thr = j, float(c)
    return thr


def auc_cols(yv, M):
    """AUC of every column of M (patients x subsets)."""
    yv = np.asarray(yv, int)
    R = stats.rankdata(M, axis=0)
    n1 = yv.sum()
    return (R[yv == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(yv) - n1))


def boot_p(d):
    """Two-sided bootstrap p for a difference of 0."""
    B = len(d)
    return float(min(1.0, 2 * min(((d <= 0).sum() + 1) / (B + 1), ((d >= 0).sum() + 1) / (B + 1))))


def auc(yv, p):
    yv = np.asarray(yv, int)
    r = stats.rankdata(p)
    n1 = yv.sum()
    return float((r[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yv) - n1)))


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────
raw, MODELS = read_ours(A.pred)
for spec in A.baseline:
    if "=" not in spec:
        sys.exit(f'STOP: --baseline "{spec}": use NAME=path')
    nm, fp = spec.split("=", 1)
    if not os.path.exists(fp):
        sys.exit(f"STOP: {nm}: file not found: {fp}")
    MODELS[nm.strip()] = read_baseline(fp, nm.strip())
say(f"{VERSION}: cohort {A.cohort}; {A.pred}")
say(f"  models: {', '.join(MODELS)}")
held = set(raw.pid.astype(str))
THR_SRC = {}
for spec in A.baseline_val:
    nm, fp = [x.strip() for x in spec.split("=", 1)]
    if nm not in MODELS:
        sys.exit(f'STOP: --baseline-val "{nm}" has no matching --baseline "{nm}=..."')
    if not os.path.exists(fp):
        sys.exit(f"STOP: {nm}: validation file not found: {fp}")
    v = read_baseline(fp, nm + " (validation)")
    if v.y.isna().all():
        sys.exit(f"STOP: {nm}: the validation file has no label column (y), needed for its thresholds")
    both = sorted(set(v.pid) & held)
    if both:
        sys.exit(f"STOP: {nm}: {len(both)} validation patients are also held-out patients (e.g. {both[:3]}): "
                 f"thresholds would be chosen on the test set")
    thr = {}
    for (t, c), g in v.dropna(subset=["y"]).groupby(["task", "combo"]):
        h = youden(g.prob.values, g.y.values.astype(int))
        thr[(t, c)] = h if h is not None else A.baseline_thr
    m = MODELS[nm]
    m["thr"] = [thr.get((t, c), h) for t, c, h in zip(m.task, m.combo, m.thr)]
    THR_SRC[nm] = f"Youden on {v.pid.nunique()} validation patients"
for nm in MODELS:
    if nm not in (OURS, "Deep head (ours)") and nm not in THR_SRC:
        THR_SRC[nm] = "threshold column of its file" if "thr" in MODELS[nm] and MODELS[nm].thr.ne(
            A.baseline_thr).any() else f"fixed {A.baseline_thr}"
say("  classes: Proposed (stacked model, p_stacked) at its dev-Youden thresholds per task and subset; "
    + "; ".join(f"{k}: {v}" for k, v in THR_SRC.items()))
T1, T2, T3, T4, T5a, T5b, T6, PP = [], [], [], [], [], [], [], []
AUCS, T7 = [], []
BA = {}

for t in TASKS:
    lab = raw[(raw.task == t) & (raw.y >= 0)].drop_duplicates("pid").set_index("pid").y.astype(int)
    if lab.empty:
        continue
    pids = lab.index.tolist()
    y = lab.values
    mats = {}
    for nm, d in MODELS.items():
        q = d[d.task == t]
        if q.empty:
            say(f"  [{TN[t]}] {nm}: no {TN[t]} predictions - left out")
            continue
        P = q.pivot_table(index="pid", columns="combo", values="prob", aggfunc="first").reindex(columns=ORDER)
        H = q.pivot_table(index="pid", columns="combo", values="thr", aggfunc="first").reindex(columns=ORDER)
        cover = np.mean([p in P.index for p in pids])
        if cover < A.min_overlap:
            ex_o, ex_b = pids[:3], P.index[:3].tolist()
            sys.exit(f"STOP: {nm} covers {100 * cover:.0f}% of our {len(pids)} {TN[t]} patients "
                     f"(ours e.g. {ex_o}, theirs e.g. {ex_b}): different ids or a different cohort")
        if nm not in (OURS, "Deep head (ours)") and q.y.notna().any():
            yy = q.dropna(subset=["y"]).drop_duplicates("pid").set_index("pid").y
            common = [p for p in pids if p in yy.index]
            mism = int(np.sum(yy.loc[common].values.astype(int) != lab.loc[common].values))
            if mism:
                sys.exit(f"STOP: {nm}: {mism}/{len(common)} {TN[t]} labels differ from ours "
                         f"(positive class must be {POS[t]})")
        P = P.reindex(index=pids)
        H = H.reindex(index=pids)
        have = [c for c in ORDER if P[c].notna().any()]
        absent = [c for c in ORDER if c not in have]
        if absent and A.missing == "fill":
            P[absent] = A.no_input_prob
            H[absent] = H[have].stack().median() if have else A.baseline_thr
        rows_ok = P[have if A.missing == "skip" else ORDER].notna().all(axis=1).values
        mats[nm] = dict(P=P.values.astype(float), H=H.values.astype(float), ok=rows_ok,
                        have=have if A.missing == "skip" else ORDER, filled=absent if A.missing == "fill" else [])
        if absent:
            say(f"  [{TN[t]}] {nm}: no predictions for {', '.join(LAB[c] for c in absent)} -> "
                + (f"filled with p = {A.no_input_prob}" if A.missing == "fill" else "those subsets skipped"))
        auc4 = stats.mannwhitneyu(P[FULL].values[y == 1], P[FULL].values[y == 0]).statistic / (
            (y == 1).sum() * (y == 0).sum()) if P[FULL].notna().all() else np.nan
        if auc4 == auc4 and auc4 < 0.4:
            say(f"  [!] {TN[t]} {nm}: ALL4 AUC {auc4:.3f} < 0.4 - check that its probability is of {POS[t]}")
    if OURS not in mats:
        continue
    say(f"\n{'=' * 100}\n{TN[t]}: {len(pids)} patients, {int(y.sum())} {POS[t]}\n{'=' * 100}")
    say("Check: Mean-15 AUC of every file (compare with Table 7; subsets without input count 0.500)")
    for nm, M in mats.items():
        ix = np.where(M["ok"])[0]
        cols = [ORDER.index(c) for c in M["have"]]
        a = [auc(y[ix], M["P"][ix, k]) for k in cols]
        AUCS.append({"task": TN[t], "model": nm, "n": len(ix), **{LAB[ORDER[k]]: v for k, v in zip(cols, a)},
                     "Mean-15": float(np.mean(a)), "filled": ";".join(LAB[c] for c in M["filled"])})
        say(f"   {nm[:28]:<29} Mean-15 {np.mean(a):.3f}   ALL4 {auc(y[ix], M['P'][ix, ORDER.index(FULL)]):.3f}"
            f"   patients {len(ix)}")
    D = mats[OURS]
    K = {c: i for i, c in enumerate(ORDER)}

    def err(M, idx, subs):
        cols = [K[c] for c in subs]
        return ((M["P"][idx][:, cols] - y[idx, None]) ** 2).mean(1)

    def rob(M, idx, subs):
        cols = [K[c] for c in subs if c != FULL]
        return np.abs(M["P"][idx][:, cols] - M["P"][idx][:, [K[FULL]]]).mean(1)

    idx_all = np.where(D["ok"])[0]
    for nm, M in mats.items():
        PP.append(pd.DataFrame({"task": t, "model": nm, "pid": np.array(pids)[idx_all], "y": y[idx_all],
                                "sq_error_mean15": err(M, idx_all, ORDER) if M["ok"][idx_all].all() else np.nan,
                                "abs_shift_mean14": rob(M, idx_all, ORDER) if M["ok"][idx_all].all() else np.nan}))

    # 1 and 2: paired t-tests, ours vs each other model, on the patients both models cover
    r1, r2 = [], []
    for nm, M in mats.items():
        if nm == OURS:
            continue
        idx = np.where(D["ok"] & M["ok"])[0]
        subs = [c for c in ORDER if c in M["have"]]
        a1 = paired_t(err(D, idx, subs), err(M, idx, subs))
        r1.append({"task": TN[t], "other": nm, "subsets": len(subs), **a1,
                   "filled_subsets": ";".join(LAB[c] for c in M["filled"])})
        if FULL in subs:
            a2 = paired_t(rob(D, idx, subs), rob(M, idx, subs))
            r2.append({"task": TN[t], "other": nm, "incomplete_subsets": len(subs) - 1, **a2,
                       "filled_subsets": ";".join(LAB[c] for c in M["filled"])})
    for r, adj in ((r1, holm([x["p_two_sided"] for x in r1])), (r2, holm([x["p_two_sided"] for x in r2]))):
        for x, h in zip(r, adj):
            x["p_holm"] = h
    T1 += r1
    T2 += r2
    say(f"\n1. Prediction error, squared error averaged over the 15 subsets per patient (lower is better)")
    say(f"   {'vs':<22}{'ours':>8}{'other':>8}{'diff':>9}{'95% CI':>20}{'t':>8}{'p':>10}{'p Holm':>10}")
    for x in r1:
        say(f"   {x['other'][:21]:<22}{x['mean_ours']:8.4f}{x['mean_other']:8.4f}{x['mean_diff']:9.4f}"
            f"   [{x['ci_lo']:7.4f}, {x['ci_hi']:7.4f}]{x['t']:8.2f}{x['p_two_sided']:10.2e}{x['p_holm']:10.2e}")
    say(f"\n2. Robustness, |p(subset) - p(ALL4)| averaged over the 14 incomplete subsets (lower is better)")
    say(f"   {'vs':<22}{'ours':>8}{'other':>8}{'diff':>9}{'95% CI':>20}{'t':>8}{'p':>10}{'p Holm':>10}")
    for x in r2:
        say(f"   {x['other'][:21]:<22}{x['mean_ours']:8.4f}{x['mean_other']:8.4f}{x['mean_diff']:9.4f}"
            f"   [{x['ci_lo']:7.4f}, {x['ci_hi']:7.4f}]{x['t']:8.2f}{x['p_two_sided']:10.2e}{x['p_holm']:10.2e}")

    # 3: Bland-Altman, p(subset) - p(ALL4), per model and incomplete subset, plus all 14 pooled
    say(f"\n3. Bland-Altman, p(subset) - p(ALL4): mean bias [95% limits of agreement]")
    BA[t] = {}
    for nm, M in mats.items():
        idx = np.where(M["ok"])[0]
        if FULL not in M["have"]:
            continue
        p4 = M["P"][idx, K[FULL]]
        allx, alld = [], []
        for c in INC:
            if c not in M["have"]:
                continue
            ps = M["P"][idx, K[c]]
            dd = ps - p4
            bias, sd = float(dd.mean()), float(dd.std(ddof=1))
            T3.append({"task": TN[t], "model": nm, "subset": LAB[c], "combo": c, "n": len(dd), "bias": bias,
                       "sd": sd, "loa_lo": bias - 1.96 * sd, "loa_hi": bias + 1.96 * sd,
                       "filled": c in M["filled"]})
            allx.append((ps + p4) / 2)
            alld.append(dd)
        dd = np.concatenate(alld)
        bias, sd = float(dd.mean()), float(dd.std(ddof=1))
        T3.append({"task": TN[t], "model": nm, "subset": "all 14 pooled", "combo": "", "n": len(dd), "bias": bias,
                   "sd": sd, "loa_lo": bias - 1.96 * sd, "loa_hi": bias + 1.96 * sd, "filled": bool(M["filled"])})
        BA[t][nm] = (np.concatenate(allx), dd, bias, sd)
        say(f"   {nm[:21]:<22} pooled {bias:+.3f} [{bias - 1.96 * sd:+.3f}, {bias + 1.96 * sd:+.3f}]; "
            f"widest subset: " + max((r for r in T3 if r["task"] == TN[t] and r["model"] == nm and r["combo"]),
                                     key=lambda r: r["loa_hi"] - r["loa_lo"])["subset"])

    # 4: McNemar per subset, ours vs each other model, Holm over the 15 subsets
    say(f"\n4. McNemar per subset (b = only ours correct, c = only the other correct); Holm over 15 subsets")
    for nm, M in mats.items():
        if nm == OURS:
            continue
        idx = np.where(D["ok"] & M["ok"])[0]
        rr = []
        for c in ORDER:
            if c not in M["have"]:
                continue
            k = K[c]
            ca = (D["P"][idx, k] >= D["H"][idx, k]).astype(int) == y[idx]
            cb = (M["P"][idx, k] >= M["H"][idx, k]).astype(int) == y[idx]
            b, cc, chi, p, how = mcnemar(ca, cb)
            rr.append({"task": TN[t], "other": nm, "subset": LAB[c], "combo": c, "n": len(idx),
                       "acc_ours": float(ca.mean()), "acc_other": float(cb.mean()), "b_only_ours": b,
                       "c_only_other": cc, "chi2": chi, "p": p, "test": how, "filled": c in M["filled"]})
        for x, h in zip(rr, holm([x["p"] for x in rr])):
            x["p_holm"] = h
        T4 += rr
        win = sum(x["p_holm"] < 0.05 and x["b_only_ours"] > x["c_only_other"] for x in rr)
        lose = sum(x["p_holm"] < 0.05 and x["b_only_ours"] < x["c_only_other"] for x in rr)
        say(f"   vs {nm[:21]:<22} mean accuracy {np.mean([x['acc_ours'] for x in rr]):.3f} vs "
            f"{np.mean([x['acc_other'] for x in rr]):.3f}; ours significantly better in {win}/{len(rr)} subsets, "
            f"worse in {lose}/{len(rr)} (Holm)")

    # 5: Cohen's kappa
    say(f"\n5. Cohen's kappa: (a) vs ground truth, mean over 15 subsets [range]; (b) ALL4 vs incomplete, mean [range]")
    for nm, M in mats.items():
        idx = np.where(M["ok"])[0]
        cls = (M["P"][idx] >= M["H"][idx]).astype(int)
        ka, kb = [], []
        for c in ORDER:
            if c not in M["have"]:
                continue
            k, se, lo, hi, po = kappa(cls[:, K[c]], y[idx])
            T5a.append({"task": TN[t], "model": nm, "subset": LAB[c], "combo": c, "n": len(idx), "kappa": k,
                        "se": se, "ci_lo": lo, "ci_hi": hi, "agreement": po, "filled": c in M["filled"]})
            T6.append({"task": TN[t], "model": nm, "subset": LAB[c], "combo": c, "n": len(idx),
                       **assoc(cls[:, K[c]], y[idx]), "kappa": k, "kappa_lo": lo, "kappa_hi": hi,
                       "filled": c in M["filled"]})
            ka.append(k)
            if c != FULL and FULL in M["have"]:
                k, se, lo, hi, po = kappa(cls[:, K[FULL]], cls[:, K[c]])
                T5b.append({"task": TN[t], "model": nm, "subset": LAB[c], "combo": c, "n": len(idx), "kappa": k,
                            "se": se, "ci_lo": lo, "ci_hi": hi, "agreement": po, "filled": c in M["filled"]})
                kb.append(k)
        f = lambda v: (f"{np.nanmean(v):.3f} [{np.nanmin(v):.3f}, {np.nanmax(v):.3f}]" if np.isfinite(v).any()
                       else "n/a")
        say(f"   {nm[:21]:<22} (a) {f(np.array(ka, float)):<26} (b) {f(np.array(kb, float))}")

    # 6: predicted vs actual class, chi-square / Fisher and kappa (Holm over the 15 subsets per model)
    for nm in mats:
        rr = [x for x in T6 if x["task"] == TN[t] and x["model"] == nm]
        for x, h in zip(rr, holm([x["p"] for x in rr])):
            x["p_holm"] = h
    say(f"\n6. Predicted vs actual class, {OURS}: 2 x 2 table, two-sided chi-square (Yates) or Fisher exact "
        f"when an expected count < 5; Cohen's kappa")
    say(f"   {'subset':<10}{'TP':>4}{'FN':>4}{'FP':>4}{'TN':>4}{'acc':>7}{'sens':>7}{'spec':>7}{'chi2':>8}"
        f"{'p':>10}{'p Holm':>10}  {'test':<9}{'kappa [95% CI]':>22}")
    for x in [x for x in T6 if x["task"] == TN[t] and x["model"] == OURS]:
        tst = "Fisher" if x["test"].startswith("Fisher") else ("chi2" if x["test"].startswith("chi") else "n/a")
        say(f"   {x['subset']:<10}{x['TP']:4d}{x['FN']:4d}{x['FP']:4d}{x['TN']:4d}{x['accuracy']:7.3f}"
            f"{x['sensitivity']:7.3f}{x['specificity']:7.3f}{x['chi2']:8.2f}{x['p']:10.2e}{x['p_holm']:10.2e}  "
            f"{tst:<9}{x['kappa']:8.3f} [{x['kappa_lo']:.3f}, {x['kappa_hi']:.3f}]")
    for nm in mats:
        rr = [x for x in T6 if x["task"] == TN[t] and x["model"] == nm]
        sig = sum(x["p_holm"] < 0.05 for x in rr)
        say(f"   {nm[:21]:<22} association significant (Holm) in {sig}/{len(rr)} subsets; "
            f"mean kappa {np.nanmean([x['kappa'] for x in rr]):.3f}")

    # 7: AUC difference, proposed minus other, paired class-stratified patient bootstrap
    say(f"\n7. AUC difference (proposed - other), paired patient bootstrap, {A.n_boot} class-stratified draws")
    say(f"   {'vs':<22}{'Mean-15 ours':>13}{'other':>8}{'diff':>8}{'95% CI':>18}{'p':>10}{'p Holm':>10}"
        f"   subsets: CI > 0 / CI < 0")
    r7 = []
    for nm, M in mats.items():
        if nm == OURS:
            continue
        idx = np.where(D["ok"] & M["ok"])[0]
        cols = [K[c] for c in M["have"]]
        yv = y[idx]
        PD, PM = D["P"][idx][:, cols], M["P"][idx][:, cols]
        a_d, a_m = auc_cols(yv, PD), auc_cols(yv, PM)
        rng = np.random.default_rng(A.seed)
        pos, neg = np.where(yv == 1)[0], np.where(yv == 0)[0]
        dif = np.empty((A.n_boot, len(cols)))
        for b in range(A.n_boot):
            ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            dif[b] = auc_cols(yv[ix], PD[ix]) - auc_cols(yv[ix], PM[ix])
        sub = []
        for j, k in enumerate(cols):
            lo, hi = np.percentile(dif[:, j], [2.5, 97.5])
            sub.append({"task": TN[t], "other": nm, "subset": LAB[ORDER[k]], "combo": ORDER[k], "n": len(idx),
                        "auc_ours": float(a_d[j]), "auc_other": float(a_m[j]), "diff": float(a_d[j] - a_m[j]),
                        "ci_lo": float(lo), "ci_hi": float(hi), "p": boot_p(dif[:, j]),
                        "filled": ORDER[k] in M["filled"]})
        for x, h in zip(sub, holm([x["p"] for x in sub])):
            x["p_holm"] = h
        m = dif.mean(1)
        lo, hi = np.percentile(m, [2.5, 97.5])
        r7.append({"task": TN[t], "other": nm, "subset": "Mean-15", "combo": "", "n": len(idx),
                   "auc_ours": float(a_d.mean()), "auc_other": float(a_m.mean()), "diff": float(a_d.mean() - a_m.mean()),
                   "ci_lo": float(lo), "ci_hi": float(hi), "p": boot_p(m), "filled": bool(M["filled"]),
                   "subsets_ci_above_0": sum(x["ci_lo"] > 0 for x in sub),
                   "subsets_ci_below_0": sum(x["ci_hi"] < 0 for x in sub)})
        T7.extend(sub)
    for x, h in zip(r7, holm([x["p"] for x in r7])):
        x["p_holm"] = h
        say(f"   {x['other'][:21]:<22}{x['auc_ours']:13.3f}{x['auc_other']:8.3f}{x['diff']:8.3f}"
            f"   [{x['ci_lo']:6.3f}, {x['ci_hi']:6.3f}]{x['p']:10.4f}{x['p_holm']:10.4f}"
            f"   {x['subsets_ci_above_0']:2d} / {x['subsets_ci_below_0']:2d}")
    T7.extend(r7)

# ── outputs ──────────────────────────────────────────────────────────────────────────────────────────────────
for name, rows in (("t1_error_ttest", T1), ("t2_robustness_ttest", T2), ("t3_bland_altman", T3),
                   ("t4_mcnemar", T4), ("t5_kappa_truth", T5a), ("t5_kappa_full_vs_incomplete", T5b),
                   ("t6_predicted_vs_actual", T6), ("auc_per_subset", AUCS), ("t7_auc_bootstrap", T7)):
    pd.DataFrame(rows).to_csv(os.path.join(A.out, f"{name}.csv"), index=False)
if PP:
    pd.concat(PP).to_csv(os.path.join(A.out, "per_patient_scores.csv"), index=False)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight"})
for t, d in BA.items():
    n = len(d)
    nc = min(n, 4)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 1.9 * nr + 0.3), sharex=True, sharey=True, squeeze=False)
    for ax, (nm, (x, dd, bias, sd)) in zip(axs.flat, d.items()):
        ax.scatter(x, dd, s=3, alpha=0.25, color="#1F4E79" if nm == OURS else "#7F7F7F", linewidths=0)
        for v, ls in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
            ax.axhline(v, color="#C55A11", lw=0.9, ls=ls)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(f"{nm}\nbias {bias:+.3f}, LoA [{bias - 1.96 * sd:+.2f}, {bias + 1.96 * sd:+.2f}]",
                     fontsize=7.5, loc="left")
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 1)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    for i, ax in enumerate(axs.flat[:n]):
        if i + nc >= n:                                  # nothing drawn below this panel: show its x ticks
            ax.tick_params(labelbottom=True)
    for ax in axs[:, 0]:
        ax.set_ylabel("p(subset) - p(ALL4)")
    fig.suptitle(f"{TN[t]}: Bland-Altman, 14 incomplete subsets pooled ({A.cohort})", fontsize=9, x=0.01,
                 ha="left")
    fig.supxlabel("mean of p(subset) and p(ALL4)", fontsize=8)
    fig.tight_layout(h_pad=1.5)
    for ext in A.formats.split(","):
        fig.savefig(os.path.join(A.out, f"bland_altman_{t}.{ext.strip()}"))
    plt.close(fig)

say(f"\nNotes: p = two-sided paired t-test (one-sided p for ours lower and Wilcoxon p are in the csv files); "
    f"Holm over the compared methods (tests 1-2) or over the 15 subsets (test 4). Test 2 rewards a model whose "
    f"output does not change: read it with test 1. Kappa CIs use the large-sample standard error.")
open(os.path.join(A.out, "summary.txt"), "w").write("\n".join(L) + "\n")
print(f"\n-> {A.out}: t1-t6 csv files, per_patient_scores.csv, summary.txt, bland_altman_<task>.{A.formats}")
