#!/usr/bin/env python3
"""
collect_paper_data.py 1.0 - gather what the manuscript's tables and figures are built from, after the
stacker refit, into one folder laid out like jbhi_manuscript/data/ (+ a zip).

    python collect_paper_data.py --out <refit out> --arm x_impute+dcls_e150 --zip /kaggle/working/paper_data.zip

<refit out> is the --out of head_arms_study.py --stage refit (then ablation_lock, figdata) and of
robust_analysis.py (<out>/robust). Writes <out>/paper_data/:
  pooled_locked_deep_ens.csv, deep_lock_probs_ens.csv   held-out, final model (refit), seed ensemble
  deep_head/pooled_locked_deep_ens.csv, deep_lock_probs_ens.csv   held-out, deep head alone (unchanged)
  external_per_subset_metrics.csv   UCSF-PDGM, every arm with an external folder, deep head and refit
                                    stacked model (format of the earlier file: metric, task, model, ...)
  variants.csv          Mean-15 of every head variant, deep head and stacked, held-out and UCSF (Table S8)
  ablation_lock/        the held-out component ablation (Table XI, S4-S7, Fig. S2)
  figdata/<arm>__es+hc/ the input of tools/stacked_figures.py (Figs. 3-8, S1), without the deep XAI head
  robust/               robust_analysis.py outputs (report.txt, csv, tex/)
  refit_summary.csv, MANIFEST.json (statistics files, their sha, blinding, reproduction checks)
  stacker_inputs.npz    everything robust_analysis.py / all4_diagnostic.py need, for re-analysis offline
"""
import argparse
import glob
import json
import os
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="--out of the refit")
ap.add_argument("--arm", default="x_impute+dcls_e150", help="the reported model")
ap.add_argument("--dest", default=None, help="default <out>/paper_data")
ap.add_argument("--zip", default=None, help="also write this zip")
A = ap.parse_args()
dest = A.dest or os.path.join(A.out, "paper_data")
os.makedirs(dest, exist_ok=True)
ORDER = ["0001", "0100", "0010", "1000", "0101", "0110", "1010", "0011", "1001", "1100",
         "1110", "1011", "1101", "0111", "1111"]
COLS = ["T2", "T1ce", "T1", "FLAIR", "Tc+T2", "Tc+T1", "F+T1", "T1+T2", "F+T2", "F+Tc",
        "F+Tc+T1", "F+T1+T2", "F+Tc+T2", "Tc+T1+T2", "ALL4"]
TASK = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q"}
METRICS = ["auc", "bacc", "sens", "spec", "f1", "acc", "ppv", "npv"]
problems = []


def cp(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        return True
    problems.append(f"missing: {src}")
    return False


# ── held-out, reported model
ld = os.path.join(A.out, "lock", f"{A.arm}__es__es+hc")
meta = json.load(open(os.path.join(ld, "meta.json"))) if os.path.exists(os.path.join(ld, "meta.json")) else {}
if not meta.get("refit"):
    problems.append(f"{ld}/meta.json is not a refit (run head_arms_study.py --stage refit first)")
if not meta.get("hc_egd_blinded"):
    problems.append("the statistics of the refit are not marked as blinded (hc_egd_blinded)")
cp(os.path.join(ld, "pooled_locked_deep_ens.csv"), os.path.join(dest, "pooled_locked_deep_ens.csv"))
cp(os.path.join(ld, "deep_lock_probs_ens.csv"), os.path.join(dest, "deep_lock_probs_ens.csv"))
cp(os.path.join(ld, "plain_es", "pooled_locked_deep_ens.csv"), os.path.join(dest, "deep_head", "pooled_locked_deep_ens.csv"))
cp(os.path.join(ld, "stacker_inputs.npz"), os.path.join(dest, "stacker_inputs.npz"))   # for local re-analysis
cp(os.path.join(ld, "plain_es", "deep_lock_probs_ens.csv"), os.path.join(dest, "deep_head", "deep_lock_probs_ens.csv"))

# ── UCSF-PDGM per subset (pivot of every external_metrics.csv under <out>/lock)
rows = []
for f in sorted(glob.glob(os.path.join(A.out, "lock", "*", "plain_es", "external_ucsf", "**", "external_metrics.csv"),
                          recursive=True)):
    arm = f.split(os.sep + "lock" + os.sep)[1].split("__")[0]
    stacked = os.path.basename(os.path.dirname(f)) == "hc"
    if stacked:
        mj = os.path.join(os.path.dirname(f), "meta.json")
        if not (os.path.exists(mj) and json.load(open(mj)).get("refit")):
            problems.append(f"{f}: stacked external result that is not a refit (skipped)")
            continue
    d = pd.read_csv(f, dtype={"combo": str})
    d["combo"] = d.combo.str.zfill(4)
    for t, gq in d.groupby("task"):
        gq = gq.set_index("combo").reindex(ORDER)
        for met in METRICS:
            if met not in gq:
                continue
            v = gq[met]
            rows.append({"metric": met, "task": TASK.get(t, t), "model": arm + ("@es+hc" if stacked else "@es"),
                         "n": int(gq.n.iloc[0]), "pos": int(gq.n_pos.iloc[0]),
                         **dict(zip(COLS, v.round(3).values)), "Mean-15": round(float(v.mean()), 3)})
if rows:
    W = pd.DataFrame(rows)
    W["metric"] = pd.Categorical(W.metric, METRICS, ordered=True)
    W["task"] = pd.Categorical(W.task, ["IDH", "1p/19q", "Grade"], ordered=True)
    W.sort_values(["metric", "task", "model"]).to_csv(os.path.join(dest, "external_per_subset_metrics.csv"), index=False)
else:
    problems.append("no external_metrics.csv under <out>/lock/*/plain_es/external_ucsf (no UCSF results)")

# ── variants (Table S8)
var = []
for d in sorted(glob.glob(os.path.join(A.out, "lock", "*__es__es+hc"))):
    arm = os.path.basename(d).split("__")[0]
    for v, f in (("es", os.path.join(d, "plain_es", "pooled_locked_deep_ens.csv")),
                 ("es+hc", os.path.join(d, "pooled_locked_deep_ens.csv"))):
        if not os.path.exists(f):
            continue
        q = pd.read_csv(f, dtype={"combo": str})
        rec = {"arm": arm, "variant": v, "model": f"{arm}@{v}"}
        for t in ("idh", "grade", "codel"):
            rec[f"lock_{t}"] = float(q[q.task == t].lock_auc.mean())
        if rows:
            for t in ("idh", "grade", "codel"):
                e = W[(W.metric == "auc") & (W.task == TASK[t]) & (W.model == f"{arm}@{v}")]
                rec[f"ucsf_{t}"] = float(e["Mean-15"].iloc[0]) if len(e) else np.nan
        var.append(rec)
pd.DataFrame(var).to_csv(os.path.join(dest, "variants.csv"), index=False)

# ── ablation, figure data, robust analysis, summaries
al = os.path.join(A.out, "ablation_lock")
if os.path.isdir(al):
    for f in glob.glob(os.path.join(al, "*")):
        if os.path.isfile(f):
            cp(f, os.path.join(dest, "ablation_lock", os.path.basename(f)))
    am = json.load(open(os.path.join(al, "meta.json"))) if os.path.exists(os.path.join(al, "meta.json")) else {}
    if not am.get("hc_egd_blinded"):
        problems.append("ablation_lock/meta.json has no hc_egd_blinded = true (was it run with the new statistics "
                        "and head_arms_study.py v1.6.3?)")
else:
    problems.append(f"no {al}: run --stage ablation_lock on the refit")
fd = os.path.join(A.out, "figdata", f"{A.arm}__es+hc")
if os.path.isdir(fd):
    for f in glob.glob(os.path.join(fd, "*")):
        if os.path.isfile(f):
            cp(f, os.path.join(dest, "figdata", f"{A.arm}__es+hc", os.path.basename(f)))
else:
    problems.append(f"no {fd}: run --stage figdata on the refit")
rb = os.path.join(A.out, "robust")
if os.path.isdir(rb):
    for f in glob.glob(os.path.join(rb, "**", "*"), recursive=True):
        if os.path.isfile(f):
            cp(f, os.path.join(dest, "robust", os.path.relpath(f, rb)))
else:
    problems.append(f"no {rb}: run robust_analysis.py")
cp(os.path.join(A.out, "refit", "refit_summary.csv"), os.path.join(dest, "refit_summary.csv"))
man = {"arm": A.arm, "refit_meta": {k: meta.get(k) for k in ("hc_files", "hc_sha", "hc_egd_blinded",
                                                              "hc_absent_share", "original_hc_egd",
                                                              "reproduction_check", "cv_seed_of_stacker",
                                                              "lock_seeds", "folds_sha", "written")},
       "problems": problems}
json.dump(man, open(os.path.join(dest, "MANIFEST.json"), "w"), indent=1)
if A.zip:
    with zipfile.ZipFile(A.zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(os.path.join(dest, "**", "*"), recursive=True):
            if os.path.isfile(f):
                z.write(f, os.path.join("paper_data", os.path.relpath(f, dest)))
print(f"paper data -> {dest}" + (f" (+ {A.zip})" if A.zip else ""))
for p in problems:
    print("  [!]", p)
sys.exit(1 if any("not a refit" in p or "not marked as blinded" in p for p in problems) else 0)
