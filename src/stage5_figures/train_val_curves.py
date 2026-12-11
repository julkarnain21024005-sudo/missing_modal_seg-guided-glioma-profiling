"""
train_val_curves.py 1.1 - training against validation curves of the proposed model (x_impute+dcls_e150 @ es+hc)
on the five development folds and three seeds; one figure of 2 x 4 panels, (a)-(h).

  row 1 (a-d)  loss for IDH, grade, 1p/19q and the mean of the three
  row 2 (e-h)  balanced accuracy for the same tasks

Two models, built the way the final model is built (v1.1):
  deep head       trained by gradient descent. Training = the four training folds, validation = the fifth; both
                  evaluated in eval mode with the EMA weights over every patient at all 15 subsets (the rows that
                  head_arms_study.py writes during cross-validation). Loss: logit-adjusted cross-entropy of the
                  main output (the early-stopping criterion); balanced accuracy of p >= 0.5 (the balanced rule of a
                  logit-adjusted head).
  complete model  the deep head plus the handcrafted statistics through the logistic stacker (es+hc), rebuilt at
                  every validation epoch exactly as the final model is built: the stacker (= head_arms_study.Stacker:
                  deep log-odds, statistics z-scored on the training rows with absent sequences at 0, a
                  no-statistics flag, the subset code and |subset| / 4; L2 logistic regression, C = 0.5) is fitted
                  on the out-of-fold deep log-odds and statistics of four folds and applied to the fifth
                  (= head_arms_study.hc_nested). Training = the four folds it was fitted on, validation = the fifth.
                  Loss: cross-entropy of its probabilities; balanced accuracy of p >= the positive share of its
                  training rows (the balanced rule of a calibrated model).
  The stacker is fitted on out-of-fold deep log-odds only (in cross-validation as in the final model), so the
  gap between the two complete-model curves is the stacker's own overfitting and the gap between the two
  deep-head curves is the deep head's. The epochs are the deep head's: the stacker has no epochs of its own and
  is refitted once per epoch.
Lines: mean over the 15 fold-seed runs; bands: +- 1 SD over the runs (validation curves). Dashed line: the epoch
at which the final heads were stopped (minimum of the deep head's validation loss averaged over every fold and
seed, as head_arms_study.py --stage lock); grey band: range of the nested early-stopping epochs of the folds
(fold k: minimum over the other four folds).

    python train_val_curves.py --runs <folder with runs/<arm>__s<seed>/fold0..4.pkl> \\
        --stacker-inputs <paper data>/stacker_inputs.npz --out <folder>
  without --stacker-inputs: the deep head only (as v1.0); --curves <curves_long.csv> also gives the deep head only
  options: --arm x_impute+dcls_e150  --seeds 42,1042,2042  --xmax 60  --train-epochs 90  --eval-every 3
           --formats pdf  (pdf,png for both)

--runs is searched recursively for runs/<arm>__s<seed>/ (e.g. the four_cats output of the study). The saved runs
evaluate the deep head on the training folds less often than on the validation fold (every 9 and every 3 epochs
in the four-category study), so its training curve has fewer points.
--stacker-inputs (stacker_inputs.npz of head_arms_study.py --stage refit, in paper_data_wt) holds the development
patients, their statistics (absent sequences blinded), labels, and the out-of-fold deep probabilities that the
final stacker was fitted on. Every development patient's fold is recovered from those probabilities (they are
the runs' validation probabilities at the nested stopping epochs of seed cv_seed); the script stops with exit
code 3 if the runs do not reproduce them exactly, i.e. if --runs is not the run that the final model was built
from. Writes train_val_curves.<fmt>, train_val_curves.csv (mean, SD and number of runs per model, split, metric
and epoch), train_val_at_stop.csv (values and train - validation gaps at the stopping epoch) and, with
--stacker-inputs, complete_model_runs.csv (every seed, fold and epoch). Needs numpy, pandas, scipy,
scikit-learn and matplotlib (no torch, no GPU); about a minute with --stacker-inputs.
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

VERSION = "train_val_curves 1.1"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--runs", help="folder searched recursively for runs/<arm>__s<seed>/fold*.pkl")
src.add_argument("--curves", help="curves_long.csv of head_arms_study.py (deep head only)")
ap.add_argument("--stacker-inputs", default=None,
                help="stacker_inputs.npz of the paper data: adds the complete model (deep head + statistics)")
ap.add_argument("--arm", default="x_impute+dcls_e150")
ap.add_argument("--seeds", default="42,1042,2042")
ap.add_argument("--xmax", type=int, default=60, help="last epoch drawn")
ap.add_argument("--train-epochs", type=int, default=90, help="epochs the CV runs were compared on (the study)")
ap.add_argument("--eval-every", type=int, default=3, help="evaluation grid of the study")
ap.add_argument("--stop-epoch", type=int, default=None,
                help="draw this stopping epoch instead of the one computed from the curves")
ap.add_argument("--out", default=".")
ap.add_argument("--formats", default="pdf")
ap.add_argument("--dpi", type=int, default=400)
ap.add_argument("--width", type=float, default=7.16)
args = ap.parse_args()
if args.stacker_inputs and not args.runs:
    sys.exit("STOP: --stacker-inputs needs --runs (the validation probabilities are in the run files)")

TASKS = ["idh", "grade", "codel"]
TNAME = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q", "mean": "Mean of the three tasks"}
SEEDS = [int(s) for s in args.seeds.split(",") if s.strip()]
C_FULL, C_DEEP = "#1F3A68", "#8C9AB0"          # complete model (navy), deep head alone (grey-blue), as the
S_BASE, S_SEC, S_TICK = 8.0, 7.5, 7.0           # paper's other figures


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": S_BASE, "axes.labelsize": S_BASE, "axes.titlesize": S_BASE,
        "legend.fontsize": S_SEC, "xtick.labelsize": S_TICK, "ytick.labelsize": S_TICK,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titleweight": "normal", "axes.titlelocation": "left", "lines.linewidth": 1.3,
        "savefig.dpi": args.dpi, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s):
    ax.annotate(f"({s})", xy=(0, 1), xycoords="axes fraction", xytext=(-6, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=S_BASE + 1, fontweight="bold")


# ── the saved runs: curve rows and validation probabilities ───────────────────────────────────────────
def from_runs(root):
    recs, VP = [], {}
    for s in SEEDS:
        hits = sorted(glob.glob(os.path.join(root, "**", "runs", f"{args.arm}__s{s}"), recursive=True))
        hits = [h for h in hits if len(glob.glob(os.path.join(h, "fold*.pkl"))) >= 5]
        if not hits:
            sys.exit(f"STOP: no runs/{args.arm}__s{s}/fold0..4.pkl under {root}")
        d = hits[0]
        print(f"  seed {s}: {d}" + (f"   ({len(hits) - 1} more copies ignored)" if len(hits) > 1 else ""))
        for f in range(5):
            with open(os.path.join(d, f"fold{f}.pkl"), "rb") as fh:
                res = pickle.load(fh)
            for r in res["rows"]:
                recs.append({**r, "seed": s, "fold": f + 1})
            VP[(s, f)] = {int(e): v for e, v in res.get("vprobs", {}).items()}
    return pd.DataFrame(recs), VP


if args.runs:
    cv, VP = from_runs(args.runs)
else:
    cv, VP = pd.read_csv(args.curves), None
    cv = cv[(cv.arm == args.arm) & cv.seed.isin(SEEDS)].copy()
cv = cv[cv.split.isin(["train", "val"])].copy()
cap = min(int(cv.epoch.max()), args.train_epochs)
on_grid = (lambda e: e <= cap and (e % args.eval_every == 0 or e == cap))   # = head_arms_study._harmonise
cv = cv[cv.epoch.map(on_grid)]
if cv.empty:
    sys.exit("STOP: no train / val rows for this arm and these seeds")
cv["bacc_mean"] = cv[[f"bacc_{t}" for t in TASKS]].mean(axis=1)
n_runs = cv[cv.split == "val"].groupby(["seed", "fold"]).ngroups
print(f"{VERSION}: {args.arm}, seeds {SEEDS}: {n_runs} fold-seed runs, epochs to {cap}; validation every "
      f"{args.eval_every} epochs, deep-head training folds at "
      f"{[int(e) for e in sorted(cv[cv.split == 'train'].epoch.unique())[:4]]}...")

# ── stopping epochs (head_arms_study.py: criterion = the deep head's validation loss) ────────────────────
val = cv[cv.split == "val"]
e_final = int(val.groupby("epoch")["loss"].mean().idxmin())
NESTED = {}
for s in SEEDS:
    tab = val[val.seed == s].pivot_table(index="epoch", columns="fold", values="loss")
    NESTED[s] = {int(f): int(tab.drop(columns=f).mean(axis=1).idxmin()) for f in tab.columns}
nested = [e for s in SEEDS for e in NESTED[s].values()]
e_draw = args.stop_epoch or e_final
print(f"  final heads: epoch {e_final} (minimum of the validation loss over every fold and seed)"
      + (f"; drawn at --stop-epoch {args.stop_epoch}" if args.stop_epoch else ""))
print(f"  nested fold stops: {min(nested)}-{max(nested)} (median {int(np.median(nested))})")
xmax = args.xmax
if max(e_draw, max(nested)) > xmax:                  # never hide the stopping epoch off the right edge
    xmax = int(np.ceil((max(e_draw, max(nested)) + 3) / 6.0) * 6)
    print(f"  [note] the stopping epochs reach past --xmax {args.xmax}: drawn to epoch {xmax}")


# ── complete model: the stacker refitted at every validation epoch ─────────────────────────────────────
def lo(p):                                           # = head_arms_study._lo
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


class Stacker:
    """= head_arms_study.Stacker(use_head=True) of v1.6.4: rows (patient, subset) -> [deep log-odds, statistics
    z-scored on the training rows (absent = 0), no-statistics flag, subset code, |subset| / 4]; C = 0.5."""

    def __init__(self, delta):
        self.delta = np.asarray(delta, float)

    def _X(self, P, H):
        n, K = P.shape
        d = np.repeat(self.delta[None], n, 0)
        miss = (~np.isfinite(H)).all(2, keepdims=True).astype(float)
        with np.errstate(invalid="ignore"):
            Hz = (H - self.mu) / self.sd
        Hz = np.where(np.isfinite(Hz), Hz, 0.0)
        return np.concatenate([lo(P)[..., None], Hz, miss, d, d.sum(2, keepdims=True) / 4.0], 2).reshape(n * K, -1)

    def fit(self, P, H, yy):
        from sklearn.linear_model import LogisticRegression
        flat = H.reshape(H.shape[0] * H.shape[1], H.shape[2])
        with np.errstate(all="ignore"):
            mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0)
        self.mu = np.where(np.isfinite(mu), mu, 0.0)
        self.sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        self.lr = LogisticRegression(C=0.5, max_iter=5000).fit(self._X(P, H), np.repeat(yy, P.shape[1]))
        return self

    def predict(self, P, H):
        return self.lr.predict_proba(self._X(P, H))[:, 1].reshape(P.shape)


def auc_cols(yy, M):
    from scipy.stats import rankdata
    n1 = int((yy == 1).sum())
    n0 = len(yy) - n1
    R = rankdata(M, axis=0)
    return (R[yy == 1].sum(0) - n1 * (n1 + 1) / 2.0) / (n0 * n1)


def metrics(yv, p, thr):
    """Over every (patient, subset) row: cross-entropy, balanced accuracy of p >= thr, Mean-15 AUC."""
    yk = np.repeat(yv[:, None], p.shape[1], 1)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    loss = float(-np.mean(yk * np.log(pc) + (1 - yk) * np.log(1 - pc)))
    pred = (p >= thr).astype(int)
    bacc = float(np.mean([np.mean(pred[yk == c] == c) for c in (0, 1)]))
    return loss, bacc, float(np.mean(auc_cols(yv, p)))


def complete_model():
    Z = np.load(args.stacker_inputs, allow_pickle=True)
    if str(Z["arm"]) != args.arm:
        sys.exit(f"STOP: {args.stacker_inputs} is of arm {Z['arm']}, not {args.arm}")
    s0 = int(Z["cv_seed"])
    X, DELTA = Z["dev_X"].astype(float), Z["delta"]
    Y = {t: Z[f"dev_y__{t}"].astype(int) for t in TASKS}
    DP = {t: Z[f"dev_P__{t}"] for t in TASKS}
    n = X.shape[0]
    # fold of every development patient: the stored out-of-fold probabilities are the runs' validation
    # probabilities of seed s0 at the nested stopping epochs (head_arms_study.oof_variant, protocol es)
    key = {}
    for j in range(n):
        key.setdefault(np.concatenate([DP[t][j] for t in TASKS]).astype(np.float32).tobytes(), []).append(j)
    fold_of = np.full(n, -1)
    for f in range(5):
        e0 = NESTED[s0][f + 1]
        vp = VP[(s0, f)].get(e0)
        if vp is None:
            print(f"STOP: run of seed {s0}, fold {f + 1} has no validation probabilities at epoch {e0}")
            sys.exit(3)
        for i in range(vp[TASKS[0]].shape[0]):
            hit = key.get(np.concatenate([np.asarray(vp[t][i]) for t in TASKS]).astype(np.float32).tobytes())
            if not hit:
                print(f"STOP: the runs under {args.runs} do not reproduce the out-of-fold probabilities that the final "
                      f"stacker was fitted on (seed {s0}, fold {f + 1}, epoch {e0}): not the run the final model was "
                      f"built from; try another copy of the runs")
                sys.exit(3)
            fold_of[hit.pop(0)] = f
    if (fold_of < 0).any():
        print(f"STOP: {int((fold_of < 0).sum())} development patients are in no recovered fold")
        sys.exit(3)
    print(f"  folds recovered from the stored out-of-fold probabilities (seed {s0}, nested epochs "
          f"{[NESTED[s0][f + 1] for f in range(5)]}): sizes {np.bincount(fold_of).tolist()}, all {n} patients")
    # check: the nested stacker at the stored out-of-fold probabilities (= what the final model's stacker saw)
    out = []
    for t in TASKS:
        P = np.full(DP[t].shape, np.nan)
        for f in range(5):
            tr = np.where((fold_of != f) & (Y[t] >= 0))[0]
            va = np.where(fold_of == f)[0]
            P[va] = Stacker(DELTA).fit(DP[t][tr], X[tr], Y[t][tr]).predict(DP[t][va], X[va])
        m = Y[t] >= 0
        out.append(f"{TNAME[t]} {np.mean(auc_cols(Y[t][m], DP[t][m])):.3f} -> {np.mean(auc_cols(Y[t][m], P[m])):.3f}")
    print("  development Mean-15 AUC at the stored out-of-fold probabilities, deep head -> complete model "
          "(nested stacker): " + ", ".join(out))
    # every validation epoch up to the drawn range, every seed and fold
    eps = sorted({e for (s, f), v in VP.items() for e in v if on_grid(e) and e <= xmax} | {e_draw})
    recs = []
    for s in SEEDS:
        for e in eps:
            if any(e not in VP[(s, f)] for f in range(5)):
                continue
            P = {t: np.full(DP[t].shape, np.nan) for t in TASKS}
            for f in range(5):
                ix = np.where(fold_of == f)[0]
                for t in TASKS:
                    P[t][ix] = VP[(s, f)][e][t]
            for f in range(5):
                r = {"train": {"seed": s, "fold": f + 1, "epoch": e, "split": "train"},
                     "val": {"seed": s, "fold": f + 1, "epoch": e, "split": "val"}}
                for t in TASKS:
                    tr = np.where((fold_of != f) & (Y[t] >= 0))[0]
                    va = np.where((fold_of == f) & (Y[t] >= 0))[0]
                    st = Stacker(DELTA).fit(P[t][tr], X[tr], Y[t][tr])
                    thr = float(Y[t][tr].mean())
                    for sp, ix in (("train", tr), ("val", va)):
                        r[sp][f"loss_{t}"], r[sp][f"bacc_{t}"], r[sp][f"auc15_{t}"] = \
                            metrics(Y[t][ix], st.predict(P[t][ix], X[ix]), thr)
                for sp in ("train", "val"):
                    r[sp]["loss"] = float(np.mean([r[sp][f"loss_{t}"] for t in TASKS]))
                    r[sp]["bacc_mean"] = float(np.mean([r[sp][f"bacc_{t}"] for t in TASKS]))
                    recs.append(r[sp])
        print(f"  complete model, seed {s}: stacker refitted at {len(eps)} epochs x 5 folds x 3 tasks", flush=True)
    return pd.DataFrame(recs)


CM = complete_model() if args.stacker_inputs else None
if CM is not None:
    os.makedirs(args.out, exist_ok=True)
    CM.to_csv(os.path.join(args.out, "complete_model_runs.csv"), index=False)

# ── figure ───────────────────────────────────────────────────────────────────────────────────────────
METRIC = {0: [("loss_idh", "idh"), ("loss_grade", "grade"), ("loss_codel", "codel"), ("loss", "mean")],
          1: [("bacc_idh", "idh"), ("bacc_grade", "grade"), ("bacc_codel", "codel"), ("bacc_mean", "mean")]}
MODELS = [("deep head", cv, C_DEEP if CM is not None else C_FULL)] + \
         ([("complete model", CM, C_FULL)] if CM is not None else [])
style()
fig, axes = plt.subplots(2, 4, figsize=(args.width, 4.15 if CM is not None else 3.9), sharex=True)
fig.subplots_adjust(left=0.075, right=0.995, top=0.82 if CM is not None else 0.86, bottom=0.12, wspace=0.34,
                    hspace=0.32)
long, at_stop = [], []
for r in (0, 1):
    for c, (col, key) in enumerate(METRIC[r]):
        ax = axes[r, c]
        ax.axvspan(min(nested), max(nested), color="0.90", lw=0, zorder=0)
        ax.axvline(e_draw, color="0.35", ls="--", lw=0.9, zorder=1)
        scale = 100.0 if r == 1 else 1.0
        for mname, df, colr in MODELS:
            for split in ("train", "val"):
                g = df[(df.split == split) & (df.epoch <= xmax)].groupby("epoch")[col]
                m, sd, nn = g.mean() * scale, g.std() * scale, g.count()
                if split == "val":
                    ax.fill_between(m.index, m - sd, m + sd, color=colr, alpha=0.16, lw=0, zorder=2)
                    ax.plot(m.index, m.values, color=colr, lw=1.4, zorder=4)
                else:
                    sparse = mname == "deep head"
                    ax.plot(m.index, m.values, color=colr, lw=1.1, ls=(0, (4, 2)), zorder=3,
                            marker="o" if sparse else None, ms=2.6)
                for e in m.index:
                    long.append({"model": mname, "metric": col, "split": split, "epoch": int(e), "mean": m[e],
                                 "sd": sd[e], "n_runs": int(nn[e])})
            # values at the stopping epoch: validation at it, training at the nearest evaluated epoch
            allv = df[df.split == "val"].groupby("epoch")[col].mean() * scale
            allt = df[df.split == "train"].groupby("epoch")[col].mean() * scale
            et = int(allt.index[np.argmin(np.abs(allt.index - e_draw))])
            at_stop.append({"model": mname, "metric": col, "stop_epoch": e_draw, "val": allv.get(e_draw, np.nan),
                            "train": allt[et], "train_epoch": et,
                            "train_minus_val": allt[et] - allv.get(e_draw, np.nan)})
        ax.set_xlim(0, xmax)
        ax.set_title(TNAME[key], loc="left")
        if c == 0:
            ax.set_ylabel("Loss" if r == 0 else "Balanced accuracy (%)")
        if r == 1:
            ax.set_xlabel("Epoch of the deep head")
        letter(ax, "abcdefgh"[4 * r + c])
stop_h = [Line2D([], [], color="0.35", ls="--", lw=0.9), Patch(color="0.90")]
stop_l = [f"Final heads stopped (epoch {e_draw})", "Range of nested fold stops"]
if CM is not None:
    hdl = [Line2D([], [], color=C_FULL, lw=1.4), Line2D([], [], color=C_FULL, lw=1.1, ls=(0, (4, 2))),
           Line2D([], [], color=C_DEEP, lw=1.4), Line2D([], [], color=C_DEEP, lw=1.1, ls=(0, (4, 2)), marker="o",
                                                         ms=2.6)] + stop_h
    lab = ["Complete model, validation fold", "Complete model, training folds", "Deep head, validation fold",
           "Deep head, training folds"] + stop_l
    fig.legend(hdl, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.895), handlelength=2.2,
               columnspacing=1.4, handletextpad=0.5)
else:
    hdl = [Line2D([], [], color=C_FULL, lw=1.1, ls=(0, (4, 2)), marker="o", ms=2.6),
           Line2D([], [], color=C_FULL, lw=1.4)] + stop_h
    fig.legend(hdl, ["Training folds", "Validation fold"] + stop_l, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.94), handlelength=2.2, columnspacing=1.0, handletextpad=0.5)
os.makedirs(args.out, exist_ok=True)
for f in [x.strip() for x in args.formats.split(",") if x.strip()]:
    fig.savefig(os.path.join(args.out, f"train_val_curves.{f}"))
plt.close(fig)
pd.DataFrame(long).to_csv(os.path.join(args.out, "train_val_curves.csv"), index=False)
S = pd.DataFrame(at_stop)
S.to_csv(os.path.join(args.out, "train_val_at_stop.csv"), index=False)
print("  at the stopping epoch (training at its nearest evaluated epoch; mean of the fold-seed runs):")
for r in S.itertuples():
    print(f"    {r.model:<15} {r.metric:<11} train {r.train:7.3f} (epoch {r.train_epoch})  validation {r.val:7.3f}  "
          f"gap {r.train_minus_val:+.3f}")
print(f"  -> {os.path.join(args.out, 'train_val_curves')}.{{{args.formats}}}")
