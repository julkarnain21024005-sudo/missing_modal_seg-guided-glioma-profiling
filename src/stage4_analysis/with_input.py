#!/usr/bin/env python3
"""
with_input.py - the "With input" columns of Table 7: for every baseline, its mean AUC over the subsets in
which it receives at least one of its input sequences (Base.), and the proposed model's mean AUC over the
same subsets (Prop.), from the per-subset AUCs of subset_compare.py.

    python with_input.py [--compare $FINAL_OUT/subset_compare/subset_compare.csv] [--out <csv>]

Input sequences (bits FLAIR, T1ce, T1, T2): RISEN FLAIR, T1ce, T1; SSL-MISS-Net and Wu et al. FLAIR and
T1ce; GMMAS, PS-Net and the two baselines retrained with random-subset sampling all four. A baseline
given to subset_compare.py with its probabilities has its own column (source "probabilities"); otherwise
its "(table)" column holds the published AUCs typed into subset_compare.py (source "typed table").
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--compare", default=os.path.join(os.environ.get("FINAL_OUT", "."), "subset_compare",
                                                  "subset_compare.csv"))
ap.add_argument("--out", default=None, help="default: with_input.csv next to --compare")
A = ap.parse_args()

INPUT = {"RISEN": "1110", "GMMAS": "1111", "SSL-MISS-Net": "1100", "Wu et al.": "1100", "PS-Net": "1111",
         "Wu et al. (random subsets)": "1111", "PS-Net (random subsets)": "1111"}
OURS = "Final model (refit)"
d = pd.read_csv(A.compare, dtype={"combo": str})
d["combo"] = d.combo.str.zfill(4)
rows = []
for name in INPUT:
    # a baseline given with its probabilities has its own column (its "(table)" column then repeats it)
    col = name if name in d.columns else f"{name} (table)"
    if col not in d.columns:
        continue
    for t, g in d.groupby("task", sort=False):
        if g[col].isna().all():
            continue
        has = g.combo.map(lambda c: any(c[i] == "1" and INPUT[name][i] == "1" for i in range(4)))
        rows.append({"task": t, "method": name, "source": "typed table" if col != name else "probabilities",
                     "n_subsets_with_input": int(has.sum()), "mean15": g[col].mean(),
                     "with_input_base": g.loc[has, col].mean(), "with_input_prop": g.loc[has, OURS].mean(),
                     "proposed_mean15": g[OURS].mean()})
R = pd.DataFrame(rows)
out = A.out or os.path.join(os.path.dirname(os.path.abspath(A.compare)), "with_input.csv")
R.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
print(f"-> {out}")
