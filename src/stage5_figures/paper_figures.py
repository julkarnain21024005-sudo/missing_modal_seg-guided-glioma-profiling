"""
paper_figures.py 1.0 - two figures of the proposed model (x_impute+dcls_e150 @ es + hc) on the held-out
set, from the paper data of the refit notebook (paper_data_wt.zip). CPU only, under a minute.

  cm_selected     confusion matrices, three tasks (rows) x six subsets (columns), at the development
                  thresholds: per task the best and the worst subset with a missing sequence (balanced
                  accuracy, ties broken by AUC), then one subset with one, two and three sequences that
                  is not shown already (the one with the median balanced accuracy of its size; the lower
                  of the two middle ones for an even count), and all four sequences. Counts and row %.
  seq_robustness  how the model behaves as sequences go missing, per task (columns):
                  (a-c) exact Shapley value of each sequence on the AUC, v(S) = AUC(S) - 0.5, with 95% CI,
                        final model and deep head alone, and the AUC lost when that sequence is removed from
                        all four (final model);
                  (d-f) confidence: mean max(p, 1 - p) against the AUC at each of the 15 subsets (does the
                        model become less certain as it loses evidence?), with the agreement of the decisions
                        with those from all four sequences and the rank correlation of the log-odds;
                  (g-i) calibration slope at each subset (logistic regression of the label on the log-odds;
                        1 = calibrated, > 1 underconfident, < 1 overconfident), final model with 95% CI
                        (class-stratified patient bootstrap) and deep head alone.

    python paper_figures.py --data <paper_data> --out <folder> [--formats pdf] [--n-boot 2000]

Inputs, inside --data (the folder of paper_data_wt.zip):
  figdata/<arm>__es+hc/lock_predictions.csv   per patient, subset and task: label, stacked and deep-head
                                              probabilities (seed ensembles), development thresholds
  robust/missing_seq_stats.json               Shapley values with CIs, leave-one-out losses, decision
                                              agreement, rank correlation, calibration slopes
                                              (robust_analysis.py)
The calibration slopes are recomputed from the probabilities; the script stops if they differ from
robust_analysis.py's, so the figure and the numbers in the text come from the same predictions.
Positive class = label 1: IDH-mutant, grade 2-3, 1p/19q-codeleted.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

VERSION = "paper_figures 1.0"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder of paper_data_wt.zip (holds figdata/ and robust/)")
ap.add_argument("--arm", default="x_impute+dcls_e150")
ap.add_argument("--out", default=".")
ap.add_argument("--formats", default="pdf", help="comma list, e.g. pdf or pdf,png")
ap.add_argument("--dpi", type=int, default=400)
ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap draws for the calibration-slope CIs")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--only", default="cm_selected,seq_robustness")
ap.add_argument("--width", type=float, default=7.16, help="figure width in inches (IEEE text width)")
args = ap.parse_args()

TASKS = ["idh", "grade", "codel"]                       # the paper's task order
TNAME = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q"}
CLS = {"idh": ("wt", "mut"), "grade": ("4", "2–3"), "codel": ("intact", "codel")}
CLS_LONG = {"idh": "wt = wildtype, mut = mutant", "grade": "WHO grade", "codel": "codel = codeleted"}
ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
         "1110", "1101", "1011", "0111", "1111"]                       # column order of the paper's tables
LAB = dict(zip(ORDER, ["FLAIR", "T1ce", "T1", "T2", "F+Tc", "F+T1", "F+T2", "Tc+T1", "Tc+T2", "T1+T2",
                       "F+Tc+T1", "F+Tc+T2", "F+T1+T2", "Tc+T1+T2", "ALL4"]))
SEQ = ["FLAIR", "T1ce", "T1", "T2"]
C_STK, C_DEEP = "#1F3A68", "#9AA6B8"                    # as stacked_figures.py
C_NSEQ = {1: "#C6DBEF", 2: "#6BAED6", 3: "#2171B5", 4: "#08306B"}   # one-hue ramp: number of sequences
FMT = [f.strip() for f in args.formats.split(",") if f.strip()]
ONLY = {n.strip() for n in args.only.split(",") if n.strip()}
S_BASE, S_SEC, S_TICK = 8.0, 7.5, 7.0                   # size ladder: titles/labels, legend/notes, ticks


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": S_BASE, "axes.labelsize": S_BASE, "axes.titlesize": S_BASE,
        "legend.fontsize": S_SEC, "xtick.labelsize": S_TICK, "ytick.labelsize": S_TICK,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelweight": "normal",
        "lines.linewidth": 1.2, "savefig.dpi": args.dpi, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s, dx=-6, dy=4):
    """Bold (a), (b), ... at the top left, outside the axes."""
    ax.annotate(f"({s})", xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                ha="right", va="bottom", fontsize=S_BASE + 1, fontweight="bold")


def save(fig, name):
    os.makedirs(args.out, exist_ok=True)
    for f in FMT:
        fig.savefig(os.path.join(args.out, f"{name}.{f}"))
    plt.close(fig)
    print("  ->", os.path.join(args.out, name), "(" + ", ".join(FMT) + ")")


# ── data ──────────────────────────────────────────────────────────────────────────────────────────
FD = os.path.join(args.data, "figdata", f"{args.arm}__es+hc")
LP = pd.read_csv(os.path.join(FD, "lock_predictions.csv"), dtype={"pid": str, "combo": str})
LP["combo"] = LP.combo.astype(str).str.zfill(4)
RJ = json.load(open(os.path.join(args.data, "robust", "missing_seq_stats.json")))


def task_arrays(t):
    """y (n,), stacked and deep probabilities (n, 15) in ORDER, development thresholds (15,)."""
    g = LP[(LP.task == t) & (LP.y >= 0)]
    pids = list(dict.fromkeys(g.pid))
    piv = {c: g.pivot_table(index="pid", columns="combo", values=c).reindex(index=pids)[ORDER].values
           for c in ("p_stacked", "p_deep")}
    th = g.drop_duplicates("combo").set_index("combo")
    y = g.drop_duplicates("pid").set_index("pid").y.reindex(pids).values.astype(int)
    return y, piv["p_stacked"], piv["p_deep"], th.thr_stacked.reindex(ORDER).values


def auc(y, p):
    from scipy.stats import rankdata
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def counts(y, p, thr):
    pr = (p >= thr).astype(int)
    tn, fp = int(((pr == 0) & (y == 0)).sum()), int(((pr == 1) & (y == 0)).sum())
    fn, tp = int(((pr == 0) & (y == 1)).sum()), int(((pr == 1) & (y == 1)).sum())
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return np.array([[tn, fp], [fn, tp]]), (se + sp) / 2, se, sp


def logodds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def slopes(Y, X, lam=1e-6, iters=60):
    """Calibration slope b of P(y=1) = sigmoid(a + b x) for many samples at once (rows of Y and X), by
    Newton's method; lam = the ridge that LogisticRegression(C=1e6) puts on b (robust_analysis.py)."""
    Y, X = np.atleast_2d(Y).astype(float), np.atleast_2d(X).astype(float)
    a, b = np.zeros(len(Y)), np.zeros(len(Y))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * X)))
        w = p * (1 - p)
        ga, gb = (p - Y).sum(1), ((p - Y) * X).sum(1) + lam * b
        haa, hab, hbb = w.sum(1), (w * X).sum(1), (w * X * X).sum(1) + lam
        det = haa * hbb - hab ** 2
        a = a - (hbb * ga - hab * gb) / det
        b = b - (haa * gb - hab * ga) / det
    return b


# ── figure 1: confusion matrices at selected subsets ───────────────────────────────────────────────
def pick_subsets(t):
    y, S, _, TH = task_arrays(t)
    rows = []
    for k, c in enumerate(ORDER):
        M, ba, se, sp = counts(y, S[:, k], TH[k])
        rows.append({"combo": c, "nseq": c.count("1"), "bacc": ba, "auc": auc(y, S[:, k]), "M": M,
                     "se": se, "sp": sp})
    T = pd.DataFrame(rows)
    inc = T[T.combo != "1111"]
    best = inc.sort_values(["bacc", "auc"], ascending=False).iloc[0]
    worst = inc.sort_values(["bacc", "auc"], ascending=True).iloc[0]
    used = {best.combo, worst.combo}
    picks = [best, worst]
    for k in (1, 2, 3):
        cand = inc[(inc.nseq == k) & ~inc.combo.isin(used)].sort_values(["bacc", "auc"])
        if cand.empty:                                   # cannot happen with 14 subsets; kept for safety
            cand = inc[inc.nseq == k].sort_values(["bacc", "auc"])
        r = cand.iloc[(len(cand) - 1) // 2]
        used.add(r.combo)
        picks.append(r)
    picks.append(T[T.combo == "1111"].iloc[0])
    return y, picks


def fig_cm():
    cols = ["Best,\nsequence missing", "Worst,\nsequence missing", "One\nsequence", "Two\nsequences",
            "Three\nsequences", "All four\nsequences"]
    fig, axes = plt.subplots(3, 6, figsize=(args.width, 4.95))
    fig.subplots_adjust(left=0.125, right=0.99, top=0.865, bottom=0.075, wspace=0.40, hspace=0.78)
    rec = []
    for i, t in enumerate(TASKS):
        y, picks = pick_subsets(t)
        for j, r in enumerate(picks):
            ax = axes[i, j]
            M = r.M
            Rp = M / np.maximum(M.sum(1, keepdims=True), 1)
            ax.imshow(Rp, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{M[a, b]}\n{100 * Rp[a, b]:.0f}%", ha="center", va="center",
                            fontsize=S_TICK, color="white" if Rp[a, b] > 0.55 else "#1B1F2A", linespacing=1.1)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(CLS[t])
            ax.set_yticklabels(CLS[t] if j == 0 else ["", ""], rotation=90, va="center")
            ax.tick_params(length=0, pad=2)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.set_title(f"{LAB[r.combo]}\nbAcc {100 * r.bacc:.1f}%", loc="center", fontsize=S_SEC, pad=3)
            if j == 0:
                ax.set_ylabel("True", labelpad=1)
            if i == 2:
                ax.set_xlabel("Predicted", labelpad=2)
            letter(ax, chr(ord("a") + 6 * i + j), dx=-3, dy=14)
            rec.append({"task": t, "column": cols[j].replace("\n", " "), "subset": LAB[r.combo], "bacc": r.bacc, "sens": r.se,
                        "spec": r.sp, "auc": r.auc, "tn": M[0, 0], "fp": M[0, 1], "fn": M[1, 0], "tp": M[1, 1]})
        pos = axes[i, 0].get_position()
        fig.text(0.004, (pos.y0 + pos.y1) / 2, f"{TNAME[t]}\nn = {len(y)}", ha="left", va="center",
                 fontsize=S_BASE, fontweight="bold", linespacing=1.3)
    for j, c in enumerate(cols):
        pos = axes[0, j].get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.985, c, ha="center", va="top", fontsize=S_BASE, linespacing=1.15)
    # Methods: cm_selected
    # 1. Held-out patients (EGD + UTSW) with a label for the task; stacked model = seed ensemble of the
    #    three final heads + the statistics stacker, probabilities from lock_predictions.csv.
    # 2. Decision at the development threshold of each subset (dev out-of-fold Youden), as in Table VI.
    # 3. Columns per task: best and worst of the 14 subsets with a missing sequence by balanced accuracy
    #    (ties: AUC), then the median-bAcc subset of one, two and three sequences not shown, then ALL4.
    # 4. Cells: counts and row percentages (rows = true class); colour = row percentage.
    save(fig, "cm_selected")
    pd.DataFrame(rec).to_csv(os.path.join(args.out, "cm_selected.csv"), index=False)


# ── figure 2: sequence contributions, confidence and calibration ───────────────────────────────────
def fig_robust():
    rng = np.random.default_rng(args.seed)
    fig = plt.figure(figsize=(args.width, 6.9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.05, 1.0], hspace=0.58, wspace=0.30,
                          left=0.085, right=0.985, top=0.93, bottom=0.115)
    out_rows = []
    ax_sh = [fig.add_subplot(gs[0, j]) for j in range(3)]
    ax_cf = [fig.add_subplot(gs[1, j]) for j in range(3)]
    ax_sl = [fig.add_subplot(gs[2, j]) for j in range(3)]
    for ax in ax_sh[1:]:
        ax.sharey(ax_sh[0])
    for ax in ax_sl[1:]:
        ax.sharey(ax_sl[0])
    for j, t in enumerate(TASKS):
        y, S, Dp, TH = task_arrays(t)
        js, jd = RJ[f"Held-out|stacked|{t}"], RJ[f"Held-out|deep|{t}"]
        # (a-c) Shapley values
        ax = ax_sh[j]
        x = np.arange(4)
        for off, d, col, nm in ((-0.19, js, C_STK, "Final model"), (0.19, jd, C_DEEP, "Deep head alone")):
            v = np.array([d["shapley"][s] for s in SEQ])
            lo = np.array([d["shapley_ci"][s][0] for s in SEQ])
            hi = np.array([d["shapley_ci"][s][1] for s in SEQ])
            ax.bar(x + off, v, 0.36, color=col, label=nm, zorder=2)
            ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#1B1F2A", elinewidth=0.6,
                        capsize=1.6, zorder=3)
        loo = np.array([js["loo_loss_from_all4"][s] for s in SEQ])
        ax.scatter(x - 0.19, loo, marker="D", s=16, facecolor="white", edgecolor="#1B1F2A", linewidth=0.8,
                   zorder=4, label="AUC lost without it (final model)")
        ax.axhline(0, color="0.55", lw=0.6, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(SEQ)
        a4 = auc(y, S[:, ORDER.index("1111")])
        ax.set_title(f"{TNAME[t]} (n = {len(y)}): ALL4 AUC {a4:.3f}", loc="left")
        if j == 0:
            ax.set_ylabel("Shapley value\n(AUC above chance)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        letter(ax, "abc"[j])
        for s in SEQ:
            out_rows.append({"panel": "shapley", "task": t, "sequence": s,
                             "shapley_final": js["shapley"][s], "lo": js["shapley_ci"][s][0],
                             "hi": js["shapley_ci"][s][1], "shapley_deep": jd["shapley"][s],
                             "loo_loss_final": js["loo_loss_from_all4"][s]})
        # (d-f) confidence against accuracy
        ax = ax_cf[j]
        conf = np.maximum(S, 1 - S).mean(0)
        aucs = np.array([auc(y, S[:, k]) for k in range(15)])
        for k, c in enumerate(ORDER):
            ax.scatter(aucs[k], conf[k], s=26, color=C_NSEQ[c.count("1")], edgecolor="#1B1F2A", linewidth=0.4,
                       zorder=3)
            out_rows.append({"panel": "confidence", "task": t, "subset": LAB[c], "auc": aucs[k],
                             "mean_confidence": conf[k]})
        k4, kw = ORDER.index("1111"), int(np.argmin(aucs))
        ax.annotate("ALL4", (aucs[k4], conf[k4]), xytext=(0, 6), textcoords="offset points",
                    fontsize=S_TICK, ha="center", va="bottom")
        ax.annotate(LAB[ORDER[kw]], (aucs[kw], conf[kw]), xytext=(-6, 0), textcoords="offset points",
                    fontsize=S_TICK, ha="right", va="center")
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0.6, 1.0)
        ax.set_xlabel("AUC at the subset")
        if j == 0:
            ax.set_ylabel("Mean confidence,\nmax(p, 1 − p)")
        ax.set_title(f"ALL4 agreement {100 * js['agreement']:.0f}%, ρ {js['rho_mean']:.2f}", loc="left")
        letter(ax, "def"[j])
        # (g-i) calibration slope at every subset
        ax = ax_sl[j]
        L = logodds(S)
        b0 = slopes(np.repeat(y[None], 15, 0), L.T)
        bd = slopes(np.repeat(y[None], 15, 0), logodds(Dp).T)
        ref = np.array([js["calibration_slope"][LAB[c]] for c in ORDER])
        if np.abs(b0 - ref).max() > 1e-3:
            raise SystemExit(f"STOP: {t}: calibration slopes differ from robust/missing_seq_stats.json "
                             f"(max {np.abs(b0 - ref).max():.2e}): not the same predictions")
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        B = np.empty((args.n_boot, 15))
        for i_ in range(args.n_boot):
            ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            B[i_] = slopes(np.repeat(y[ix][None], 15, 0), L[ix].T)
        lo, hi = np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)
        xs = np.arange(15)
        ax.axhline(1.0, color="0.55", lw=0.8, ls=":", zorder=1)
        ax.axvline(13.5, color="0.85", lw=0.6, zorder=1)
        ax.errorbar(xs, b0, yerr=[b0 - lo, hi - b0], fmt="o", ms=3.6, color=C_STK, ecolor=C_STK, elinewidth=0.7,
                    capsize=1.4, zorder=3, label="Final model (95% CI)")
        ax.plot(xs, bd, "o", ms=3.6, mfc="white", mec=C_DEEP, mew=1.0, zorder=2, label="Deep head alone")
        ax.set_xticks(xs)
        ax.set_xticklabels([LAB[c] for c in ORDER], rotation=90)
        ax.set_xlim(-0.6, 14.6)
        ax.set_title(f"Median {np.median(b0):.2f} (deep head {np.median(bd):.2f})", loc="left")
        if j == 0:
            ax.set_ylabel("Calibration slope\n(1 = calibrated)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        letter(ax, "ghi"[j])
        for k, c in enumerate(ORDER):
            out_rows.append({"panel": "calibration_slope", "task": t, "subset": LAB[c], "slope_final": b0[k],
                             "lo": lo[k], "hi": hi[k], "slope_deep": bd[k]})
    sl_rows = [r for r in out_rows if r["panel"] == "calibration_slope"]
    top = float(np.ceil(max(max(r["hi"], r["slope_deep"]) for r in sl_rows) * 2) / 2)
    bot = min(0.0, float(np.floor(min(min(r["lo"], r["slope_deep"]) for r in sl_rows) * 2) / 2))
    ax_sl[0].set_ylim(bot, top)
    # legends: row 1 above the figure; rows 2 and 3 inside their first panel, where it holds no data
    h1 = [Patch(color=C_STK), Patch(color=C_DEEP),
          Line2D([], [], marker="D", ls="none", mfc="white", mec="#1B1F2A", ms=4)]
    fig.legend(h1, ["Final model", "Deep head alone", "AUC lost without the sequence (final model)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.965), handlelength=1.2, columnspacing=1.4)
    h2 = [Line2D([], [], marker="o", ls="none", mfc=C_NSEQ[k], mec="#1B1F2A", mew=0.4, ms=5) for k in (1, 2, 3, 4)]
    ax_cf[0].legend(h2, ["1 sequence", "2 sequences", "3 sequences", "all 4"], loc="upper left",
                    handlelength=1.0, borderaxespad=0.2, labelspacing=0.3, fontsize=S_TICK)
    h3 = [Line2D([], [], marker="o", ls="none", color=C_STK, ms=4),
          Line2D([], [], marker="o", ls="none", mfc="white", mec=C_DEEP, mew=1.0, ms=4)]
    ax_sl[0].legend(h3, ["Final model (95% CI)", "Deep head alone"], loc="upper left", handlelength=1.0,
                    borderaxespad=0.2, labelspacing=0.3, fontsize=S_TICK)
    # Methods: seq_robustness
    # 1. Held-out patients (EGD + UTSW), final model = seed ensemble of the three final heads + statistics
    #    stacker; deep head alone = the same heads without the stacker (lock_predictions.csv).
    # 2. (a-c) exact Shapley values of v(S) = AUC(S) - 0.5 over the 15 subsets with 95% CIs (class-stratified
    #    patient bootstrap, robust_analysis.py); diamonds: ALL4 AUC minus the AUC without that sequence.
    # 3. (d-f) per subset, mean of max(p, 1 - p) over the patients against the AUC; decision agreement with
    #    ALL4 (development thresholds) and mean rank correlation of the log-odds from robust_analysis.py.
    # 4. (g-i) slope of a logistic regression of the label on the log-odds at each subset; 95% CI from a
    #    class-stratified patient bootstrap (--n-boot draws); the line at 1 marks calibration.
    save(fig, "seq_robustness")
    pd.DataFrame(out_rows).to_csv(os.path.join(args.out, "seq_robustness.csv"), index=False)


if __name__ == "__main__":
    style()
    print(f"{VERSION}: {args.arm} held-out set, from {args.data}")
    if "cm_selected" in ONLY:
        fig_cm()
    if "seq_robustness" in ONLY:
        style()
        fig_robust()
