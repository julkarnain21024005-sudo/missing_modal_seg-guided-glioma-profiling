"""
═══════════════════════════════════════════════════════════════════════════════
stacked_figures.py v1.2 — figures of the stacked model (deep head + handcrafted-statistics
stacker, e.g. x_impute+dcls_e150 @ es + hc) on the lock and on the external cohort

v1.2 (2026-12-04): panel letters on roc_main, continuing across the cohorts of the paper's ROC figure;
      roc_main title: line 1 task and n, line 2 AUC [95% CI] and the deep head's AUC, as two texts;
      new roc_lock_external: the held-out row (a)-(c) over the UCSF-PDGM row (d)-(f) in one figure
v1.3 (2026-12-04): ROC band from a class-stratified patient bootstrap (the protocol's CI method); the panel
      gives the AUCs without a CI, so no number in the figure can differ from the CIs in the text and tables
(--panel-letters, default lock=a,external=d: held-out (a)-(c), UCSF-PDGM (d)-(f)); --only <names> writes
just those figures (e.g. --only roc_main). Nothing else changes.
v1.1 (2026-11-28): paper defaults. Subsets in the column order of the paper's tables (FLAIR, T1ce,
T1, T2, F+Tc, ...); tasks IDH, grade, 1p/19q; no title above a figure (--suptitle restores it);
ROC legends below the panels; more room between confusion-matrix rows. xai_share_by_subset now
uses --share centred (default): per patient, the net contribution of each input group, centred
at each subset, so inputs that shift every patient of a subset alike (the subset code, any
constant) have no share; --share raw gives the v1.0 figure (sum of |contribution| of the single
inputs). A check prints how many patients receive a non-zero contribution from the statistics of
a sequence that is absent in the subset: it must be 0 (absent statistics are NaN -> 0).
═══════════════════════════════════════════════════════════════════════════════
Input: the folder written by  head_arms_study.py --stage figdata --arm <arm>
       (lock_predictions.csv, stacker_lock.npz, stacker_coef.npz, meta.json and, when the external
       test was run, external_predictions.csv + stacker_external.npz). CPU only, seconds to minutes.

FIGURES (<out>/<cohort>/..., PNG at --dpi + vector PDF)
  roc_lock_external     (in <out>) roc_main of both cohorts in one figure, panels (a)-(f) (v1.2)
  roc_main              ALL4 ROC per task: stacked model with 95% bootstrap band, the deep head alone
                        (dashed) and the four single sequences; operating point at the frozen threshold
  roc_subsets_<task>    all 15 subsets, stacked vs deep head
  cm_main               ALL4 confusion matrices, stacked (top) and deep head (bottom), counts + row %
  cm_subsets_<task>     all 15 subsets (stacked)
  ci_auc                AUC with 95% CI at every subset + Mean-15, stacked vs deep head (bar chart)
  ci_metrics            AUC, bAcc, sensitivity, specificity, PPV, NPV, F1 with 95% CIs at ALL4 and the
                        mean over the 15 subsets, stacked vs deep head
  xai_coefficients      the stacker: effect of +1 SD of every input on the log-odds, 95% CI from the
                        dev bootstrap refits (largest 18 per task)
  xai_share_by_subset   which inputs decide, at each of the 15 subsets: share of the mean |contribution|
                        of the deep head, each sequence's statistics, ratios, tumour shape, subset code
  xai_class_means       mean signed contribution of every input group by true class (ALL4)
  xai_waterfall_<task>  four lock patients (TP, TN, FP, FN at ALL4): the inputs that moved their log-odds
  xai_missing_<task>    the same TP patient at all 15 subsets: how the contributions change when sequences
                        are missing
  tables: metrics_ci.csv, stacker_coefficients.csv, contribution_share.csv
Contribution of input j for a patient = w_j (x_j - mean_j over the stacker's dev training rows): an exact
additive decomposition of the stacker's log-odds (linear SHAP); x_deep = mean log-odds of the final heads.
CIs: patient bootstrap with the seed and number of draws of the tables (meta.json), so the AUC CIs equal
the ones in pooled_locked_deep_ens.csv. Thresholds are fixed (dev Youden).

USAGE
  python stacked_figures.py --figdata <out>/figdata/x_impute+dcls_e150__es+hc [--out <folder>]
         [--cohorts lock,external] [--font-scale 1.0] [--size-scale 1.0] [--dpi 300] [--formats png,pdf]
         [--suptitle] [--task-order idh,grade,codel] [--share centred|raw]
  For the manuscript: --out <paper>/tex/figs --size-scale 0.8 (figures then print at about 6.5 pt
  when scaled to the text width; the files land in figs/lock/ and figs/external/).
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--figdata", required=True)
ap.add_argument("--out", default=None, help="default <figdata>/figs")
ap.add_argument("--cohorts", default="lock,external")
ap.add_argument("--n-boot", type=int, default=0, help="0 = as the tables (meta.json lock_n_boot)")
ap.add_argument("--font-scale", type=float, default=1.0)
ap.add_argument("--size-scale", type=float, default=1.0)
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--formats", default="png,pdf")
ap.add_argument("--task-order", default="idh,grade,codel", help="panel order, e.g. idh,codel,grade")
ap.add_argument("--suptitle", action="store_true",
                help="draw a title above each figure (default: none; the LaTeX caption carries it)")
ap.add_argument("--no-suptitle", action="store_true", help="accepted for v1.0 command lines (now the default)")
ap.add_argument("--share", choices=["centred", "raw"], default="centred",
                help="xai_share_by_subset: centred net group contribution (default) or v1.0 sum of |contribution|")
ap.add_argument("--panel-letters", default="lock=a,external=d",
                help="first panel letter of roc_main per cohort (letters continue along the panels); "
                     "'none' = no letters")
ap.add_argument("--only", default="", help="comma list of figure names to write (default: all), e.g. roc_main")
ap.add_argument("--class-names", default="idh=IDH-wildtype|IDH-mutant;codel=1p/19q intact|codeleted;"
                "grade=Grade 4|Grade 2-3", help="label 0 | label 1 per task")
args = ap.parse_args()
if not args.suptitle:   # the manuscript figures: the LaTeX caption replaces the figure title
    import matplotlib.figure  # noqa: E402
    matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None

ONLY = {n.strip() for n in args.only.split(",") if n.strip()}
LETTER0 = ({} if args.panel_letters.strip().lower() == "none" else
           {kv.split("=")[0].strip(): kv.split("=")[1].strip() for kv in args.panel_letters.split(",") if "=" in kv})
FD = args.figdata
META = json.load(open(os.path.join(FD, "meta.json")))
OUT = args.out or os.path.join(FD, "figs")
NB = args.n_boot or int(META.get("lock_n_boot", 2000))
SEED = int(META.get("boot_seed", 42))
FMT = [f.strip() for f in args.formats.split(",") if f.strip()]
TASKS = [t.strip() for t in args.task_order.split(",") if t.strip()]
assert sorted(TASKS) == ["codel", "grade", "idh"], TASKS
TNAME = {"idh": "IDH", "codel": "1p/19q", "grade": "Grade"}
CLS = {kv.split("=")[0]: kv.split("=")[1].split("|") for kv in args.class_names.split(";")}
ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
         "1110", "1101", "1011", "0111", "1111"]                       # column order of the paper's tables
LAB = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2", "1100": "F+Tc", "1010": "F+T1",
       "1001": "F+T2", "0110": "Tc+T1", "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1",
       "1101": "F+Tc+T2", "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}
SINGLES = ["1000", "0100", "0010", "0001"]
C_STK, C_DEEP = "#1F3A68", "#9AA6B8"
C_SEQ = {"1000": "#2E86AB", "0100": "#C0392B", "0010": "#27AE60", "0001": "#8E44AD"}
GROUPS = ["Deep head", "FLAIR statistics", "T1ce statistics", "T1 statistics", "T2 statistics",
          "Sequence ratios", "Tumour shape", "Subset code"]
C_GRP = dict(zip(GROUPS, ["#1F3A68", "#2E86AB", "#C0392B", "#27AE60", "#8E44AD", "#E67E22", "#7F8C8D",
                          "#D5B942"]))
SHAPE = ("mask_vox", "mask_frac", "et_frac", "et_present")
plt.rcParams.update({"font.size": 8 * args.font_scale, "axes.titlesize": 9 * args.font_scale,
                     "axes.labelsize": 8 * args.font_scale, "legend.fontsize": 7 * args.font_scale,
                     "xtick.labelsize": 7 * args.font_scale, "ytick.labelsize": 7 * args.font_scale,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def group_of(name):
    if name.startswith("deep"):
        return "Deep head"
    if name.startswith("ratio_"):
        return "Sequence ratios"
    if name in SHAPE:
        return "Tumour shape"
    if name.startswith("subset") or name.startswith("no statistics"):
        return "Subset code"
    for s in ("T1ce", "FLAIR", "T1", "T2"):            # T1ce before T1
        if name.startswith(s + "_"):
            return f"{s} statistics"
    return "Tumour shape"


def panel_label(ax, letter, dy=13.0):
    """Bold (a), (b), ... at the top left, outside the axes, on the baseline of the title's first line."""
    ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction", xytext=(-8, dy), textcoords="offset points",
                ha="right", va="baseline", fontsize=9 * args.font_scale, fontweight="bold")


def save(fig, folder, name):
    if ONLY and name not in ONLY:
        plt.close(fig)
        return
    os.makedirs(folder, exist_ok=True)
    for f in FMT:
        fig.savefig(os.path.join(folder, f"{name}.{f}"), dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print("  ", os.path.join(folder, name))


def fs(w, h):
    return (w * args.size_scale, h * args.size_scale)


# ── metrics ───────────────────────────────────────────────────────────────────
def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def thr_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    se = tp / (tp + fn) if tp + fn else np.nan
    sp = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * ppv * se / (ppv + se) if (ppv == ppv and se == se and ppv + se > 0) else np.nan
    return {"bAcc": np.nanmean([se, sp]), "Sens": se, "Spec": sp, "PPV": ppv, "NPV": npv, "F1": f1,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def draws(n):
    rng = np.random.default_rng(SEED)                 # = boot_auc_ci of the tables
    return [rng.integers(0, n, n) for _ in range(NB)]


def draws_strat(y):
    """v1.3: class-stratified patient bootstrap (positives and negatives resampled separately), the CI method of
    the manuscript's protocol; used for the ROC band."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(NB)]


def ci(v):
    v = np.asarray([x for x in v if x == x])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 20 else (np.nan, np.nan)


def roc_xy(y, p):
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(y, p)
    return f, t


GRID = np.linspace(0, 1, 101)


def roc_band(y, p, D):
    T = []
    for ix in D:
        yy = y[ix]
        if len(np.unique(yy)) < 2:
            continue
        f, t = roc_xy(yy, p[ix])
        T.append(np.interp(GRID, f, t))
    T = np.array(T)
    return np.percentile(T, 2.5, 0), np.percentile(T, 97.5, 0)


# ── data ──────────────────────────────────────────────────────────────────────
def load_cohort(name):
    fp = os.path.join(FD, "lock_predictions.csv" if name == "lock" else "external_predictions.csv")
    if not os.path.exists(fp):
        return None
    d = pd.read_csv(fp, dtype={"pid": str, "combo": str})
    d["combo"] = d.combo.astype(str).str.zfill(4)
    R = {}
    for t in TASKS:
        g = d[(d.task == t) & (d.y >= 0)]
        if g.empty:
            continue
        pids = list(dict.fromkeys(g.pid))
        piv = {c: g.pivot_table(index="pid", columns="combo", values=c).reindex(index=pids)[ORDER].values
               for c in ("p_stacked", "p_deep")}
        th = g.drop_duplicates("combo").set_index("combo")
        R[t] = {"pids": pids, "y": g.drop_duplicates("pid").set_index("pid").y.reindex(pids).values.astype(int),
                "S": piv["p_stacked"], "D": piv["p_deep"],
                "thS": th.thr_stacked.reindex(ORDER).values, "thD": th.thr_deep.reindex(ORDER).values}
    return R


def label(cohort):
    return "lock (held-out)" if cohort == "lock" else "external (UCSF-PDGM)"


def exploratory(cohort, t, R):
    return R[t]["y"].sum() < 15


# ── ROC panels (roc_main per cohort; roc_lock_external = both cohorts in one figure) ──────────────────
ROCD = {}                                        # cohort -> task -> what one ROC panel needs
PAD2 = 4.0                                       # baseline of title line 2 above the axes (points)
PAD1 = PAD2 + 9.0 * args.font_scale              # baseline of title line 1 (and of the panel letter)


def roc_panel(ax, t, d, letter=None):
    """ALL4 ROC of the stacked model with its 95% bootstrap band, the deep head alone, the stacked model
    with each single sequence, the operating point at the development threshold; title line 1 = task and
    n, line 2 = AUC of the stacked model and of the deep head (v1.3: no CI in the panel, the text and tables
    carry the CIs; band = class-stratified bootstrap) (two texts, so the next panel's
    letter sits level with line 1 only)."""
    y, k4 = d["y"], ORDER.index("1111")
    if letter:
        panel_label(ax, letter, dy=PAD1)
    ax.fill_between(GRID, d["lo"], d["hi"], color=C_STK, alpha=0.15, lw=0)
    for P, col, ls, nm in ((d["S"], C_STK, "-", "Stacked model, ALL4"), (d["D"], C_DEEP, "--", "Deep head alone, ALL4")):
        f, tp = roc_xy(y, P[:, k4])
        ax.plot(f, tp, ls, color=col, lw=1.6, label=nm)
    for c in SINGLES:
        f, tp = roc_xy(y, d["S"][:, ORDER.index(c)])
        ax.plot(f, tp, color=C_SEQ[c], lw=0.8, alpha=0.85, label=f"{LAB[c]} only")
    ax.plot(1 - d["m"]["Spec"], d["m"]["Sens"], "o", color=C_STK, ms=5, mfc="white", mew=1.4)
    ax.plot([0, 1], [0, 1], ":", color="0.6", lw=0.8)
    ax.set(xlabel="1 \u2212 specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticks([0.25, 0.75], minor=True)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticks([0.25, 0.75], minor=True)
    ax.set_title(f"{TNAME[t]} (n = {len(y)}, {int(y.sum())} positive" + ("; exploratory)" if d["expl"] else ")"),
                 loc="left", fontsize=7.5 * args.font_scale, pad=PAD1)
    rr = d["rr"]
    ax.annotate(f"AUC {rr['-'].value:.3f} (deep head {rr['--'].value:.3f})",
                xy=(0, 1), xycoords="axes fraction", xytext=(0, PAD2), textcoords="offset points",
                ha="left", va="baseline", fontsize=7 * args.font_scale)
    ax.set_aspect("equal")


def roc_legend(fig, ax, ncol=4, y0=-0.01):
    hs, ls_ = ax.get_legend_handles_labels()
    hs = [Patch(color=C_STK, alpha=0.15)] + hs + [plt.Line2D([], [], marker="o", color=C_STK, mfc="white", mew=1.4,
                                                              ls="none")]
    ls_ = ["95% band (stacked, ALL4)"] + ls_ + ["operating point (development threshold)"]
    fig.legend(hs, ls_, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y0),
               fontsize=7 * args.font_scale, handlelength=1.8, columnspacing=1.2)


def roc_both():
    """Held-out row (a)-(c) over the UCSF-PDGM row (d)-(f): one figure, one size, one legend."""
    if not all(c in ROCD for c in ("lock", "external")) or (ONLY and "roc_lock_external" not in ONLY):
        return
    tasks = [t for t in TASKS if t in ROCD["lock"] and t in ROCD["external"]]
    fig, axes = plt.subplots(2, len(tasks), figsize=fs(3.1 * len(tasks), 6.1))
    for i, (coh, row) in enumerate((("lock", "Held-out (EGD + UTSW)"), ("external", "External (UCSF-PDGM)"))):
        for j, t in enumerate(tasks):
            roc_panel(axes[i, j], t, ROCD[coh][t], "abcdefghi"[i * len(tasks) + j])
        axes[i, 0].annotate(row, xy=(0, 0.5), xycoords="axes fraction", xytext=(-44, 0), textcoords="offset points",
                            ha="center", va="center", rotation=90, fontsize=8 * args.font_scale, fontweight="bold")
    roc_legend(fig, axes[0, 0], ncol=4)
    fig.tight_layout(rect=(0.02, 0.085, 1, 1), w_pad=1.6, h_pad=1.0)
    save(fig, OUT, "roc_lock_external")


# ── performance figures ───────────────────────────────────────────────────────
def perf(cohort, R, od):
    rows = []
    Dr = {t: draws(len(R[t]["y"])) for t in R}
    for t in R:
        y = R[t]["y"]
        for mname, P, TH in (("stacked", R[t]["S"], R[t]["thS"]), ("deep head", R[t]["D"], R[t]["thD"])):
            A = np.array([[auc(y[ix], P[ix, k]) if len(np.unique(y[ix])) == 2 else np.nan
                           for k in range(15)] for ix in Dr[t]])
            pt = np.array([auc(y, P[:, k]) for k in range(15)])
            for k, c in enumerate(ORDER):
                lo, hi = ci(A[:, k])
                rows.append({"task": t, "model": mname, "subset": LAB[c], "metric": "AUC", "value": pt[k],
                             "lo": lo, "hi": hi})
                m0 = thr_metrics(y, P[:, k], TH[k])
                Bm = [thr_metrics(y[ix], P[ix, k], TH[k]) for ix in Dr[t]]
                for mk in ("bAcc", "Sens", "Spec", "PPV", "NPV", "F1"):
                    lo, hi = ci([b[mk] for b in Bm])
                    rows.append({"task": t, "model": mname, "subset": LAB[c], "metric": mk, "value": m0[mk],
                                 "lo": lo, "hi": hi})
            lo, hi = ci(np.nanmean(A, 1))
            rows.append({"task": t, "model": mname, "subset": "Mean-15", "metric": "AUC",
                         "value": float(np.nanmean(pt)), "lo": lo, "hi": hi})
    M = pd.DataFrame(rows)
    # Mean-15 of the thresholded metrics (point = mean over subsets; CI from the same draws)
    extra = []
    for t in R:
        y = R[t]["y"]
        for mname, P, TH in (("stacked", R[t]["S"], R[t]["thS"]), ("deep head", R[t]["D"], R[t]["thD"])):
            for mk in ("bAcc", "Sens", "Spec", "PPV", "NPV", "F1"):
                v = M[(M.task == t) & (M.model == mname) & (M.metric == mk) & (M.subset != "Mean-15")].value.mean()
                B = [np.nanmean([thr_metrics(y[ix], P[ix, k], TH[k])[mk] for k in range(15)]) for ix in Dr[t][:400]]
                lo, hi = ci(B)
                extra.append({"task": t, "model": mname, "subset": "Mean-15", "metric": mk, "value": v,
                              "lo": lo, "hi": hi})
    M = pd.concat([M, pd.DataFrame(extra)], ignore_index=True)
    M.to_csv(os.path.join(od, "metrics_ci.csv"), index=False)

    # ROC main
    fig, axes = plt.subplots(1, len(R), figsize=fs(3.1 * len(R), 3.2))
    for j, (ax, t) in enumerate(zip(np.atleast_1d(axes), R)):
        y = R[t]["y"]
        k4 = ORDER.index("1111")
        lo, hi = roc_band(y, R[t]["S"][:, k4], draws_strat(y))
        rr = {ls: M[(M.task == t) & (M.model == ("stacked" if ls == "-" else "deep head")) & (M.metric == "AUC")
                    & (M.subset == "ALL4")].iloc[0] for ls in ("-", "--")}
        m = thr_metrics(y, R[t]["S"][:, k4], R[t]["thS"][k4])
        ROCD.setdefault(cohort, {})[t] = {"y": y, "S": R[t]["S"], "D": R[t]["D"], "lo": lo, "hi": hi, "rr": rr,
                                          "m": m, "expl": exploratory(cohort, t, R)}
        roc_panel(ax, t, ROCD[cohort][t], chr(ord(LETTER0[cohort]) + j) if cohort in LETTER0 else None)
    roc_legend(fig, np.atleast_1d(axes)[0], ncol=4)
    fig.suptitle(f"ROC, {label(cohort)} — AUC [95% CI]; circle = operating point at the frozen threshold",
                 x=0.01, ha="left", fontsize=9 * args.font_scale)
    fig.tight_layout(rect=(0, 0.17, 1, 0.97), w_pad=1.6)
    save(fig, od, "roc_main")

    for t in R:
        y = R[t]["y"]
        fig, axes = plt.subplots(3, 5, figsize=fs(11, 6.9), sharex=True, sharey=True)
        for ax, (k, c) in zip(axes.ravel(), enumerate(ORDER)):
            for P, col, ls in ((R[t]["S"], C_STK, "-"), (R[t]["D"], C_DEEP, "--")):
                f, tp = roc_xy(y, P[:, k])
                ax.plot(f, tp, ls, color=col, lw=1.2)
            ax.plot([0, 1], [0, 1], ":", color="0.6", lw=0.7)
            ax.set_title(f"{LAB[c]}: {auc(y, R[t]['S'][:, k]):.3f} / {auc(y, R[t]['D'][:, k]):.3f}", fontsize=8 * args.font_scale)
            ax.set_aspect("equal")
        fig.legend([plt.Line2D([], [], color=C_STK), plt.Line2D([], [], color=C_DEEP, ls="--")],
                   ["Stacked model", "Deep head alone"], loc="upper right", frameon=False)
        fig.suptitle(f"{TNAME[t]}: ROC at every sequence subset, {label(cohort)} (AUC stacked / deep head)",
                     x=0.01, ha="left")
        fig.supxlabel("1 - specificity")
        fig.supylabel("Sensitivity")
        fig.tight_layout()
        save(fig, od, f"roc_subsets_{t}")

    # confusion matrices
    def cm_ax(ax, y, p, thr, t, title):
        m = thr_metrics(y, p, thr)
        Mx = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        Rp = Mx / np.maximum(Mx.sum(1, keepdims=True), 1)
        ax.imshow(Rp, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{Mx[i, j]}\n{100 * Rp[i, j]:.1f}%", ha="center", va="center",
                        color="white" if Rp[i, j] > 0.55 else "black", fontsize=8 * args.font_scale)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLS[t], fontsize=7 * args.font_scale)
        ax.set_yticklabels(CLS[t], fontsize=7 * args.font_scale, rotation=90, va="center")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title}\nbAcc {100 * m['bAcc']:.1f} · Se {100 * m['Sens']:.1f} · Sp {100 * m['Spec']:.1f}",
                     fontsize=7.5 * args.font_scale)
        for s_ in ax.spines.values():
            s_.set_visible(False)

    fig, axes = plt.subplots(2, len(R), figsize=fs(3.0 * len(R), 6.0))
    axes = np.array(axes).reshape(2, -1)
    k4 = ORDER.index("1111")
    for j, t in enumerate(R):
        cm_ax(axes[0, j], R[t]["y"], R[t]["S"][:, k4], R[t]["thS"][k4], t, f"{TNAME[t]}: stacked model, ALL4")
        cm_ax(axes[1, j], R[t]["y"], R[t]["D"][:, k4], R[t]["thD"][k4], t, f"{TNAME[t]}: deep head alone, ALL4")
    fig.suptitle(f"Confusion matrices, {label(cohort)} — counts and row % at the frozen (development) threshold",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, od, "cm_main")
    for t in R:
        fig, axes = plt.subplots(3, 5, figsize=fs(11, 7.8))
        for ax, (k, c) in zip(axes.ravel(), enumerate(ORDER)):
            cm_ax(ax, R[t]["y"], R[t]["S"][:, k], R[t]["thS"][k], t, LAB[c])
        fig.suptitle(f"{TNAME[t]}: confusion matrices of the stacked model at every subset, {label(cohort)}",
                     x=0.01, ha="left")
        fig.tight_layout(h_pad=1.6)
        save(fig, od, f"cm_subsets_{t}")

    # CI bars: AUC per subset
    fig, axes = plt.subplots(len(R), 1, figsize=fs(10, 2.3 * len(R)), sharex=True)
    xs = np.arange(16)
    for ax, t in zip(np.atleast_1d(axes), R):
        for off, mname, col in ((-0.2, "stacked", C_STK), (0.2, "deep head", C_DEEP)):
            g = M[(M.task == t) & (M.model == mname) & (M.metric == "AUC")].set_index("subset")
            g = g.reindex([LAB[c] for c in ORDER] + ["Mean-15"])
            ax.bar(xs + off, g.value, 0.38, color=col, label=mname.capitalize() if mname == "stacked" else "Deep head alone",
                   yerr=[g.value - g.lo, g.hi - g.value], capsize=1.8, error_kw={"lw": 0.7})
        ax.axhline(0.5, color="0.5", ls=":", lw=0.8)
        ax.axvline(14.5, color="0.7", lw=0.6)
        ax.set_ylim(0.3, 1.0)
        ax.set_ylabel("AUC")
        ax.set_title(f"{TNAME[t]} (n = {len(R[t]['y'])}, positive {int(R[t]['y'].sum())})"
                     + ("  exploratory" if exploratory(cohort, t, R) else ""), loc="left")
    np.atleast_1d(axes)[0].legend(ncol=2, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                                  borderaxespad=0.1)
    np.atleast_1d(axes)[-1].set_xticks(xs)
    np.atleast_1d(axes)[-1].set_xticklabels([LAB[c] for c in ORDER] + ["Mean-15"], rotation=45, ha="right")
    fig.suptitle(f"AUC with 95% CI at every sequence subset, {label(cohort)}", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, od, "ci_auc")

    # CI bars: thresholded metrics at ALL4 and Mean-15
    mets = ["AUC", "bAcc", "Sens", "Spec", "PPV", "NPV", "F1"]
    for sub in ("ALL4", "Mean-15"):
        fig, axes = plt.subplots(1, len(R), figsize=fs(3.4 * len(R), 2.8), sharey=True)
        for ax, t in zip(np.atleast_1d(axes), R):
            for off, mname, col in ((-0.2, "stacked", C_STK), (0.2, "deep head", C_DEEP)):
                g = M[(M.task == t) & (M.model == mname) & (M.subset == sub)].set_index("metric").reindex(mets)
                ax.bar(np.arange(7) + off, g.value, 0.38, color=col,
                       label="Stacked model" if mname == "stacked" else "Deep head alone",
                       yerr=[g.value - g.lo, g.hi - g.value], capsize=1.8, error_kw={"lw": 0.7})
            ax.set_xticks(range(7))
            ax.set_xticklabels(mets, rotation=45, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_title(TNAME[t] + ("  (exploratory)" if exploratory(cohort, t, R) else ""), loc="left")
        np.atleast_1d(axes)[0].set_ylabel("value (95% CI)")
        np.atleast_1d(axes)[0].legend(frameon=False, loc="lower left")
        fig.suptitle(f"Performance at {'all four sequences' if sub == 'ALL4' else 'the mean of the 15 subsets'}, "
                     f"{label(cohort)} — frozen thresholds", x=0.01, ha="left")
        fig.tight_layout()
        save(fig, od, f"ci_metrics_{'all4' if sub == 'ALL4' else 'mean15'}")
    return M


# ── stacker XAI ───────────────────────────────────────────────────────────────
def coef_fig(od):
    Z = np.load(os.path.join(FD, "stacker_coef.npz"), allow_pickle=True)
    names = [str(n) for n in Z["names"]]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=fs(11, 5.2))
    for ax, t in zip(axes, TASKS):
        w, sd, Wb = Z[f"{t}__w"], Z[f"{t}__sdx"], Z[f"{t}__w_boot"]
        eff = w * sd
        lo, hi = (np.percentile(Wb * sd, 2.5, 0), np.percentile(Wb * sd, 97.5, 0)) if len(Wb) > 20 else (eff, eff)
        for j, n in enumerate(names):
            rows.append({"task": t, "feature": n, "group": group_of(n), "coef": w[j], "sd_input": sd[j],
                         "effect_per_sd": eff[j], "lo": lo[j], "hi": hi[j]})
        top = np.argsort(-np.abs(eff))[:18][::-1]
        ax.barh(range(len(top)), eff[top], color=[C_GRP[group_of(names[j])] for j in top],
                xerr=[eff[top] - lo[top], hi[top] - eff[top]], error_kw={"lw": 0.7}, capsize=1.5)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([names[j] for j in top], fontsize=6.5 * args.font_scale)
        ax.axvline(0, color="0.4", lw=0.7)
        ax.set_title(f"{TNAME[t]}", loc="left")
        ax.set_xlabel("change in log-odds per +1 SD (95% CI)")
    fig.legend([Patch(color=C_GRP[g]) for g in GROUPS], GROUPS, ncol=4, loc="lower center",
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Stacker inputs: effect on the log-odds (largest 18 per task; CI from development bootstrap refits)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, od, "xai_coefficients")
    pd.DataFrame(rows).to_csv(os.path.join(od, "stacker_coefficients.csv"), index=False)


SEQ_OF_BIT = ("FLAIR", "T1ce", "T1", "T2")             # bit order of the subset keys


def absent_check(t, Cn, pids, names, grp):
    """Statistics of a sequence that is absent in a subset must contribute nothing (NaN -> 0 after
    z-scoring). Prints the patients for whom they do, by ID prefix (site)."""
    bad = {}
    for k, c in enumerate(ORDER):
        absent = [f"{SEQ_OF_BIT[b]} statistics" for b in range(4) if c[b] == "0"]
        cols = np.isin(grp, absent)
        if not cols.any():
            continue
        hit = np.abs(Cn[:, k][:, cols]).max(1) > 1e-9
        for p_ in np.asarray(pids)[hit]:
            bad.setdefault(str(p_).split("-")[0].rstrip("0123456789") or "?", set()).add(str(p_))
    if bad:
        print(f"  [!!] {t}: statistics of ABSENT sequences change the log-odds of "
              + ", ".join(f"{len(v)} {k} patients" for k, v in bad.items())
              + ". Their statistics file has values where the sequence is missing (it should hold NaN); "
                "the stacked results at reduced subsets are then optimistic for them.")
    else:
        print(f"  {t}: absent-sequence check passed (no contribution from statistics of absent sequences)")


def contrib_figs(cohort, R, od):
    fp = os.path.join(FD, "stacker_lock.npz" if cohort == "lock" else "stacker_external.npz")
    if not os.path.exists(fp):
        print(f"  [skip] {os.path.basename(fp)} missing: no stacker XAI for {cohort}")
        return
    Z = np.load(fp, allow_pickle=True)
    names = [str(n) for n in Z["names"]]
    grp = np.array([group_of(n) for n in names])
    pids_all = [str(p) for p in Z["pids"]]
    ck = [str(c).zfill(4) for c in Z["combos"]]
    kpos = [ck.index(c) for c in ORDER]                 # npz subset order -> paper order
    share_rows = []
    fig, axes = plt.subplots(len(R), 1, figsize=fs(10, 2.4 * len(R)), sharex=True)
    for ax, t in zip(np.atleast_1d(axes), R):
        Cn = Z[f"{t}__contrib"][:, kpos]                # (n, 15, F)
        yy = Z[f"{t}__y"]
        lab = yy >= 0
        absent_check(t, Cn[lab], np.array(pids_all)[lab], names, grp)
        if args.share == "centred":
            Gp = np.stack([Cn[lab][..., grp == g].sum(2) for g in GROUPS], 2)   # (n_lab, 15, groups), net
            Gp = Gp - Gp.mean(0, keepdims=True)                                # centred at each subset
            G = np.abs(Gp).mean(0)                                              # (15, groups)
        else:
            A = np.abs(Cn[lab])                         # (n_lab, 15, F)
            G = np.stack([A[..., grp == g].sum(2) for g in GROUPS], 2).mean(0)   # (15, groups)
        Sh = G / G.sum(1, keepdims=True)
        bottom = np.zeros(15)
        for gi, g in enumerate(GROUPS):
            if Sh[:, gi].max() < 1e-9:                  # e.g. the subset code in the centred share
                continue
            ax.bar(range(15), 100 * Sh[:, gi], bottom=100 * bottom, color=C_GRP[g], width=0.8, label=g,
                   edgecolor="white", linewidth=0.4)
            bottom += Sh[:, gi]
            for k in range(15):
                share_rows.append({"task": t, "subset": LAB[ORDER[k]], "group": g, "share": Sh[k, gi],
                                   "mean_abs_contribution": G[k, gi]})
        ax.set_ylim(0, 100)
        ax.set_ylabel("share (%)")
        ax.set_title(f"{TNAME[t]}", loc="left")
    np.atleast_1d(axes)[-1].set_xticks(range(15))
    np.atleast_1d(axes)[-1].set_xticklabels([LAB[c] for c in ORDER], rotation=45, ha="right")
    hs, ls_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
    for a_ in np.atleast_1d(axes)[1:]:
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            if l_ not in ls_:
                hs.append(h_)
                ls_.append(l_)
    np.atleast_1d(axes)[0].legend(hs, ls_, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.suptitle(f"What the stacked model relies on at each sequence subset, {label(cohort)}", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, od, "xai_share_by_subset")
    pd.DataFrame(share_rows).to_csv(os.path.join(od, "contribution_share.csv"), index=False)

    # class means at ALL4
    k4 = ORDER.index("1111")
    fig, axes = plt.subplots(1, len(R), figsize=fs(3.6 * len(R), 3.0), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), R):
        Cn = Z[f"{t}__contrib"][:, kpos][:, k4]
        yy = Z[f"{t}__y"]
        for off, cls_, col in ((-0.2, 0, "#9AA6B8"), (0.2, 1, "#1F3A68")):
            v = [Cn[yy == cls_][:, grp == g].sum(1).mean() if (yy == cls_).any() else np.nan for g in GROUPS]
            ax.barh(np.arange(len(GROUPS)) + off, v, 0.38, color=col, label=CLS[t][cls_])
        ax.set_yticks(range(len(GROUPS)))
        ax.set_yticklabels(GROUPS)
        ax.axvline(0, color="0.4", lw=0.7)
        ax.invert_yaxis()
        ax.set_xlabel("mean contribution to the log-odds")
        ax.set_title(TNAME[t], loc="left")
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle(f"Mean contribution by true class, all four sequences, {label(cohort)}", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, od, "xai_class_means")

    # waterfalls + missing-sequence trajectory
    for t in R:
        Cn = Z[f"{t}__contrib"][:, kpos]
        base = float(Z[f"{t}__base"])
        L = Z[f"{t}__logit_mean"][:, kpos]
        yy = Z[f"{t}__y"]
        P = 1 / (1 + np.exp(-L))
        th = R[t]["thS"]
        thl = np.log(th / (1 - th))
        pred = (P[:, k4] >= th[k4]).astype(int)
        picks = {}
        for nm, cond in (("TP", (yy == 1) & (pred == 1)), ("TN", (yy == 0) & (pred == 0)),
                         ("FP", (yy == 0) & (pred == 1)), ("FN", (yy == 1) & (pred == 0))):
            ix = np.where(cond)[0]
            if len(ix):
                picks[nm] = ix[np.argmin(np.abs(P[ix, k4] - np.median(P[ix, k4])))]
        if not picks:
            continue
        fig, axes = plt.subplots(1, len(picks), figsize=fs(3.3 * len(picks), 3.6))
        for ax, (nm, i) in zip(np.atleast_1d(axes), picks.items()):
            c = Cn[i, k4]
            top = np.argsort(-np.abs(c))[:9]
            rest = c.sum() - c[top].sum()
            vals = list(c[top]) + [rest]
            labs = [names[j] for j in top] + ["all other inputs"]
            cols = [C_GRP[group_of(names[j])] for j in top] + ["#CCCCCC"]
            cum = base
            for r_, (v, lb, cl) in enumerate(zip(vals, labs, cols)):
                ax.barh(r_, v, left=cum, color=cl, height=0.7)
                cum += v
            path = base + np.concatenate([[0], np.cumsum(vals)])
            lo_, hi_ = min(path.min(), thl[k4], base), max(path.max(), thl[k4], base)
            pad = 0.08 * (hi_ - lo_ + 1e-9)
            ax.set_xlim(lo_ - pad, hi_ + pad)
            ax.axvline(base, color="0.5", lw=0.7, ls=":")
            ax.axvline(thl[k4], color="#C00000", lw=1.0, ls="--")
            ax.plot(cum, len(vals), "D", color="black", ms=5)
            ax.set_yticks(list(range(len(vals))) + [len(vals)])
            ax.set_yticklabels(labs + ["final log-odds"], fontsize=6.5 * args.font_scale)
            ax.invert_yaxis()
            ax.set_xlabel("log-odds (red dashed = threshold)")
            ax.set_title(f"{nm}: {pids_all[i]}\np = {P[i, k4]:.2f} ({CLS[t][int(yy[i])]})", loc="left",
                         fontsize=8 * args.font_scale)
        fig.suptitle(f"{TNAME[t]}: inputs that moved four patients' log-odds (ALL4), {label(cohort)}",
                     x=0.01, ha="left")
        fig.tight_layout()
        save(fig, od, f"xai_waterfall_{t}")

        i = picks.get("TP", list(picks.values())[0])
        G = np.stack([Cn[i][:, grp == g].sum(1) for g in GROUPS], 1)      # (15, groups)
        fig, ax = plt.subplots(figsize=fs(10, 3.3))
        pos_b, neg_b = np.zeros(15), np.zeros(15)
        for gi, g in enumerate(GROUPS):
            v = G[:, gi]
            ax.bar(range(15), np.where(v > 0, v, 0), bottom=pos_b, color=C_GRP[g], width=0.75, label=g)
            ax.bar(range(15), np.where(v < 0, v, 0), bottom=neg_b, color=C_GRP[g], width=0.75)
            pos_b += np.where(v > 0, v, 0)
            neg_b += np.where(v < 0, v, 0)
        ax.plot(range(15), L[i] - base, "D", color="black", ms=4, label="log-odds - baseline")
        ax.plot(range(15), thl - base, "_", color="#C00000", ms=14, mew=2, label="threshold")
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_xticks(range(15))
        ax.set_xticklabels([LAB[c] for c in ORDER], rotation=45, ha="right")
        ax.set_ylabel("contribution to the log-odds")
        ax.legend(ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
        ax.set_title(f"{TNAME[t]}, patient {pids_all[i]} ({CLS[t][int(yy[i])]}): contributions at every subset, "
                     f"{label(cohort)}", loc="left", pad=28)
        fig.tight_layout()
        save(fig, od, f"xai_missing_{t}")


# ── main ──────────────────────────────────────────────────────────────────────
print(f"stacked_figures: {META.get('model')} from {FD}; bootstrap {NB} draws (seed {SEED})")
os.makedirs(OUT, exist_ok=True)
coef_fig(OUT)
for cohort in [c.strip() for c in args.cohorts.split(",") if c.strip()]:
    R = load_cohort(cohort)
    if R is None:
        print(f"[skip] no {cohort} predictions in {FD}")
        continue
    od = os.path.join(OUT, cohort)
    os.makedirs(od, exist_ok=True)
    print(f"{cohort}: " + ", ".join(f"{TNAME[t]} n {len(R[t]['y'])} (pos {int(R[t]['y'].sum())})" for t in R))
    M = perf(cohort, R, od)
    contrib_figs(cohort, R, od)
    s = M[(M.model == "stacked") & (M.metric == "AUC") & (M.subset.isin(["ALL4", "Mean-15"]))]
    for r in s.itertuples():
        print(f"   {TNAME[r.task]:<7} {r.subset:<8} AUC {r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]")
roc_both()
print("done ->", OUT)
