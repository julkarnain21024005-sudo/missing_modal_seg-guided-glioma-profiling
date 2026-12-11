"""
ablation_figures.py — figure of the component ablation (Fig. 12): change in AUC at every sequence
subset when one part of the head or its training is removed, for the deep head alone and for the stacked
model, on the held-out set.

  python ablation_figures.py [--abl <ablation_lock folder>] [--out abl_delta.pdf]

Reads ablation_long.csv (table, row, task, combo, auc, delta, delta_lo, delta_hi, p) written by
head_arms_study.py --stage ablation_lock. A dot marks a subset whose 95% paired bootstrap CI excludes zero
(no multiplicity correction). Colours: red = AUC lower without the part, blue = higher; grey = no change.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--abl", default=os.path.join(os.environ.get("FINAL_OUT", "."), "ablation_lock"))
ap.add_argument("--out", default=os.path.join(os.environ.get("FIG_OUT", "."), "abl_delta.pdf"))
ap.add_argument("--vmax", type=float, default=0.10, help="colour scale clipped at +-vmax")
args = ap.parse_args()

ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
         "1110", "1101", "1011", "0111", "1111"]
NAMES = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2", "1100": "F+Tc", "1010": "F+T1",
         "1001": "F+T2", "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1",
         "1101": "F+Tc+T2", "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}
TASKS = [("idh", "IDH"), ("grade", "Grade"), ("codel", "1p/19q")]
# (prefix of the code label, paper label); groups separated by a gap
ROWS = [[("w/o mask attention", "Without mask attention"),
         ("w/o segmentation stream", "Without segmentation stream"),
         ("w/o tumour-weighted pooling", "Without tumour-weighted pooling"),
         ("w/o any segmentation guidance", "Without all three (segmentation guidance)")],
        [("w/o DCLS", r"Plain $3^3$ fusion instead of DCLS"),
         ("w/o SSM refinement", "Without state-space refinement"),
         ("w/o task gate", "Without task gate"),
         ("w/o subset code in the head", "Without subset code"),
         ("w/o auxiliary heads", "Without auxiliary heads")],
        [("w/o random subset sampling", "Trained on all four sequences only"),
         ("w/o ALL4 distillation", "Without ALL4 distillation"),
         ("w/o codel label imputation", "Without 1p/19q label imputation")]]
COLS = [("deep", "Deep head alone"), ("main", "Stacked model")]

L = pd.read_csv(os.path.join(args.abl, "ablation_long.csv"), dtype={"combo": str})
L["combo"] = L.combo.str.zfill(4)

# diverging: red (lower) - neutral grey - blue (higher)
cmap = LinearSegmentedColormap.from_list("div", ["#b2182b", "#e8a08f", "#efefef", "#92b6d8", "#2166ac"])
norm = TwoSlopeNorm(vcenter=0.0, vmin=-args.vmax, vmax=args.vmax)

flat = [r for g in ROWS for r in g]
gaps = []                                   # row positions with a gap after a group
pos, y = [], 0.0
for gi, g in enumerate(ROWS):
    for _ in g:
        pos.append(y)
        y += 1.0
    if gi < len(ROWS) - 1:
        gaps.append(y)
        y += 0.45
n_y = y

plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.5})
fig, axes = plt.subplots(len(TASKS), len(COLS), figsize=(7.1, 7.6), sharex=True, sharey=True,
                         gridspec_kw=dict(hspace=0.16, wspace=0.04, left=0.315, right=0.875, top=0.955,
                                          bottom=0.085))
im = None
for i, (t, tn) in enumerate(TASKS):
    for j, (tab, cn) in enumerate(COLS):
        ax = axes[i, j]
        for k, (prefix, lab) in enumerate(flat):
            q = L[(L.table == tab) & L.row.str.startswith(prefix) & (L.task == t)].set_index("combo")
            if q.empty:
                continue
            for c_i, c in enumerate(ORDER):
                d = float(q.loc[c, "delta"])
                rect = plt.Rectangle((c_i, pos[k]), 1, 1, facecolor=cmap(norm(np.clip(d, -args.vmax, args.vmax))),
                                     edgecolor="white", linewidth=0.6)
                ax.add_patch(rect)
                lo, hi = float(q.loc[c, "delta_lo"]), float(q.loc[c, "delta_hi"])
                if lo > 0 or hi < 0:
                    ax.plot(c_i + 0.5, pos[k] + 0.5, marker="o", ms=1.6, color="#1a1a1a", lw=0)
        ax.set_xlim(0, len(ORDER))
        ax.set_ylim(n_y, 0)
        ax.set_xticks(np.arange(len(ORDER)) + 0.5)
        ax.set_xticklabels([NAMES[c] for c in ORDER], rotation=65, ha="right", rotation_mode="anchor")
        ax.set_yticks([p + 0.5 for p in pos])
        ax.set_yticklabels([lab for _, lab in flat])
        ax.tick_params(length=0, pad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            ax.text(0.5, 1.03, cn, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
        if j == 0:
            ax.text(-1.02, 1.035 if i == 0 else 1.02, tn, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.5, fontweight="bold")
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cax = fig.add_axes([0.895, 0.30, 0.014, 0.40])
cb = fig.colorbar(sm, cax=cax, extend="both")
cb.set_label("Change in AUC without the part", fontsize=7, labelpad=3)
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=6.5, length=2)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out)
fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=200)
print("wrote", args.out)
