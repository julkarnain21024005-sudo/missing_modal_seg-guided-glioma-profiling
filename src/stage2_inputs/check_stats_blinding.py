"""check_stats_blinding.py — do the per-subset handcrafted statistics hide absent sequences?

For every statistics file (pid, combo, <SEQ>_mean, <SEQ>_std, ...; combo bits = FLAIR, T1ce, T1, T2)
it reports, per subset, the share of rows in which the statistics of an ABSENT sequence hold a
value. All shares must be 0: the stacker reads a value there as evidence from a sequence the
patient does not have. It also reports whether the statistics of a present sequence change with
the subset (they should, because the mask is predicted from the subset).

    python check_stats_blinding.py handcrafted_pred_15.csv utsw_stats_15.csv [ucsf_stats_15.csv]
Without arguments it checks the two Kaggle training files below, if they exist.
"""
import os
import sys

import numpy as np
import pandas as pd

SEQ = ("FLAIR", "T1ce", "T1", "T2")
LAB = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2", "1100": "F+Tc", "1010": "F+T1",
       "1001": "F+T2", "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1",
       "1101": "F+Tc+T2", "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}


def cols_of(d, s):
    return [c for c in d.columns if c.startswith(s + "_")]


def check(fp):
    d = pd.read_csv(fp, dtype={"pid": str, "combo": str})
    d["combo"] = d.combo.astype(str).str.zfill(4)
    print(f"\n== {fp}: {d.pid.nunique()} patients, {len(d)} rows, combos {sorted(d.combo.unique())[:3]}...")
    bad = 0
    for c in LAB:
        r = d[d.combo == c]
        if r.empty:
            print(f"   {LAB[c]:9s} no rows")
            continue
        out = []
        for b, s in enumerate(SEQ):
            cs = cols_of(d, s)
            if not cs or c[b] == "1":
                continue
            share = float(r[cs].notna().any(axis=1).mean())
            bad += share > 0
            out.append(f"{s} {100 * share:.0f}%")
        if out:
            print(f"   {LAB[c]:9s} rows with values for absent sequences: " + ", ".join(out))
    a4 = d[d.combo == "1111"].set_index("pid")
    for c, s in (("0001", "T2"), ("1000", "FLAIR")):
        col = f"{s}_mean"
        if col in d:
            x = d[d.combo == c].set_index("pid")[col]
            diff = (x - a4[col].reindex(x.index)).abs()
            print(f"   {col} at {LAB[c]} vs ALL4: median |difference| {np.nanmedian(diff):.4f} "
                  f"(0 for every patient = statistics do not follow the subset's mask)")
    print("   RESULT:", "absent sequences are blinded (NaN)" if not bad else
          "VALUES FOR ABSENT SEQUENCES: regenerate this file with the blinded extractor")
    return bad == 0


DEFAULT = [os.environ.get("EGD_STATS", "egd_stats_15.csv"), os.environ.get("UTSW_STATS", "utsw_stats_15.csv")]

if __name__ == "__main__":
    files = sys.argv[1:] or [f for f in DEFAULT if os.path.exists(f)]
    if not files:
        print(__doc__)
        sys.exit(2)
    ok = [check(f) for f in files]
    sys.exit(0 if all(ok) else 1)
