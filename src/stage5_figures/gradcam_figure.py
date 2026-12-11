#!/usr/bin/env python3
"""
gradcam_figure.py 1.0 - Grad-CAM of the proposed model on one held-out patient at one, two, three and four
input sequences, for grade, IDH and 1p/19q: one figure of 3 x 5 panels, (a)-(o).

  column 1     (a) the four input sequences (FLAIR, T1ce, T1, T2) on one axial slice
               (f) the reference tumor (ground truth)
               (k) the backbone's predicted tumor with all four sequences, with its whole-tumor Dice
  columns 2-5  Grad-CAM of the deep heads at the chosen subsets (default FLAIR; FLAIR + T2; FLAIR + T1 + T2;
               all four): row 1 grade (b-e), row 2 IDH (g-j), row 3 1p/19q (l-o), over the FLAIR slice, with
               the outline of the reference tumor. Each panel gives the final model's probability of the
               positive class (grade 2-3, IDH-mutant, 1p/19q-codeleted), its decision at the development
               threshold, whether that is correct, and the share of the map that lies inside the reference
               tumor (3-D).

What the map is
  The deep heads (x_impute+dcls_e150, the final heads of seeds 42, 1042, 2042, as frozen at the held-out
  evaluation; the imaging input of the stacked model) read the cached backbone features on an 8 x 8 x 8 grid.
  Grad-CAM (Selvaraju et al., ICCV 2017) is taken at the head's last spatial map (head.explain, the map that
  the head pools) for the log-odds of the class that the FINAL model predicts at that subset (p_stacked >= its
  development threshold -> positive class):
      cam_h = sum_c mean_xyz(ds_h / dA_hc) * A_hc      (per head h, before ReLU)
      cam   = ReLU(mean_h cam_h), trilinear upsampling to the 128^3 volume for display only.
  --method hirescam: cam_h = sum_c g_hc * A_hc (Draelos & Carin 2020). The stacker's weight on the deep
  log-odds is read from stacker_coef.npz; if it is negative the target is flipped, so the map always shows the
  evidence for the final model's decision. Maps are scaled per task row (divided by the row's largest value),
  so the four columns of a row are on one scale. The deep heads also have a pooled imaging-only path that does
  not pass through the explained map; its share of each decision (1 - task_mix) is reported in the json.

Checks (each stops the script)
  * every head loads with all its tensors; all heads are the same arm
  * the heads, on the cached features of the patient, reproduce p_deep of lock_predictions.csv at all 15
    subsets (seed ensemble = mean probability), within --tol-prob
  * the backbone (--backbone), run on the patient's volume, reproduces the cached features of the patient at
    the subsets drawn, within --tol-cache: the predicted tumor and the maps come from the backbone behind
    the reported results (the one trained with L_MFD), not another checkpoint
  * the patient is one of the held-out patients (lock_predictions.csv lists those only)

Patient: --pid, or a fixed rule: held-out patients labelled for all three tasks and with a non-empty reference
mask, ranked by the number of correct final-model decisions over the 3 tasks x the subsets drawn, then by the
mean |logit p - logit threshold| over them; the first five candidates are printed and stored in the json.

    python gradcam_figure.py --heads <lock>/x_impute+dcls_e150__es__es+hc/plain_es \\
        --figdata <paper data>/figdata/x_impute+dcls_e150__es+hc \\
        --cache-egd <EGD cache folder> --cache-utsw <UTSW cache folder> \\
        --egd-dir <EGD preprocessed folder> --utsw-dir <UTSW preprocessed folder> \\
        --backbone <the reported backbone, e.g. latest.pt> --out <folder>
  options: --pid <id>  --subsets 1000,1001,1011,1111  --tasks grade,idh,codel  --method gradcam|hirescam
           --bg FLAIR  --slice <axial index>  --formats pdf  --support <folder of the study's modules>

A cache folder holds f_en.npy, seg_feat.npy, seg_pred.npy and meta.json (ids); a preprocessed folder holds
cases/<pid>.npz (x: 4 x 128^3 in the order FLAIR, T1ce, T1, T2; seg: 128^3). Writes gradcam_figure.<fmt>,
gradcam_patient.json (every number in the figure, the checks, the candidates) and gradcam_maps.npz.
Needs the study's modules (head_arms.py, mmtseg_multitask_heads.py, ab_common.py, ab_config.py,
rsmtmamba_radiomics.py) in --support (default: the working folder), torch, numpy, pandas, matplotlib.
A GPU is used when present; on a CPU the run takes a few minutes (one backbone pass).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

VERSION = "gradcam_figure 1.0"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--heads", required=True, help="folder with final_head_s<seed>.pt (the lock stage's plain_es)")
ap.add_argument("--seeds", default="42,1042,2042")
ap.add_argument("--figdata", required=True, help="folder with lock_predictions.csv (and stacker_coef.npz)")
ap.add_argument("--cache-egd", required=True)
ap.add_argument("--cache-utsw", required=True)
ap.add_argument("--egd-dir", required=True)
ap.add_argument("--utsw-dir", required=True)
ap.add_argument("--backbone", required=True, help="the backbone behind the reported results (old latest.pt)")
ap.add_argument("--pid", default=None)
ap.add_argument("--subsets", default="1000,1001,1011,1111", help="four subsets, bits = FLAIR, T1ce, T1, T2")
ap.add_argument("--tasks", default="grade,idh,codel", help="row order")
ap.add_argument("--method", choices=["gradcam", "hirescam"], default="gradcam")
ap.add_argument("--bg", default="FLAIR", choices=["FLAIR", "T1ce", "T1", "T2"],
                help="background of the map panels (used where present in the subset)")
ap.add_argument("--slice", type=int, default=None, help="axial slice (default: largest reference tumor area)")
ap.add_argument("--support", default=".", help="folder of head_arms.py, mmtseg_multitask_heads.py, ...")
ap.add_argument("--out", default=".")
ap.add_argument("--formats", default="pdf")
ap.add_argument("--dpi", type=int, default=400)
ap.add_argument("--width", type=float, default=7.16)
ap.add_argument("--tol-prob", type=float, default=2e-3)
ap.add_argument("--tol-cache", type=float, default=2e-3)
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.support))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import head_arms  # noqa: E402
from mmtseg_multitask_heads import MMTSeg, load_backbone, ALL_COMBOS, device  # noqa: E402
from ab_common import _avg_level  # noqa: E402

SEQ = ["FLAIR", "T1ce", "T1", "T2"]
KEYS = ("f_en", "seg_feat", "seg_pred")
COMBO_KEYS = ["".join(str(b) for b in c) for c in ALL_COMBOS]
TNAME = {"idh": "IDH", "grade": "Grade", "codel": "1p/19q"}
CLS = {"idh": ("wildtype", "mutant"), "grade": ("4", "2–3"), "codel": ("intact", "codeleted")}
DEC = {"idh": ("IDH-wildtype", "IDH-mutant"), "grade": ("grade 4", "grade 2–3"),
       "codel": ("1p/19q intact", "codeleted")}                     # decision text in the map panels
SEEDS = [int(s) for s in args.seeds.split(",") if s.strip()]
SUBS = [s.strip().zfill(4) for s in args.subsets.split(",") if s.strip()]
TASKS = [t.strip() for t in args.tasks.split(",") if t.strip()]
C_SEG = {"ED": "#F0E442", "NCR": "#D55E00", "ET": "#CC79A7", "WT": "#F0E442"}   # Okabe-Ito
C_OUT = "#4DD9FF"                                     # outline of the reference tumor on the map panels
S_BASE, S_SMALL = 8.0, 7.0
os.makedirs(args.out, exist_ok=True)


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    sys.exit(1)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def subset_name(c):
    return "All four" if c == "1111" else " + ".join(SEQ[m] for m in range(4) if c[m] == "1")


if len(SUBS) != 4 or any(c not in COMBO_KEYS for c in SUBS):
    stop(f"--subsets needs four of {COMBO_KEYS}, got {SUBS}")
if sorted(TASKS) != ["codel", "grade", "idh"]:
    stop(f"--tasks must order grade, idh, codel, got {TASKS}")
print(f"{VERSION}: device {device}; subsets {[subset_name(c) for c in SUBS]}; rows {TASKS}; {args.method}")

# ── final-model predictions of the held-out patients ──────────────────────────────────────────────────────
LP = pd.read_csv(os.path.join(args.figdata, "lock_predictions.csv"), dtype={"pid": str, "combo": str})
LP["combo"] = LP.combo.astype(str).str.zfill(4)
miss = {"pid", "site", "task", "combo", "y", "p_stacked", "p_deep", "thr_stacked"} - set(LP.columns)
if miss:
    stop(f"lock_predictions.csv lacks {sorted(miss)}")
W_DEEP = {t: 1.0 for t in TASKS}
fp = os.path.join(args.figdata, "stacker_coef.npz")
if os.path.exists(fp):
    z = np.load(fp, allow_pickle=True)
    if str(z["names"][0]) != "deep head log-odds":
        stop(f"{fp}: first stacker input is {z['names'][0]!r}, expected the deep head log-odds")
    W_DEEP = {t: float(z[f"{t}__w"][0]) for t in TASKS}
    print("  stacker weight on the deep log-odds: " + ", ".join(f"{TNAME[t]} {W_DEEP[t]:+.3f}" for t in TASKS))
else:
    print("  [note] no stacker_coef.npz: the stacker's weight on the deep log-odds is taken as positive")


def site_dirs(site):
    s = str(site).strip().upper()
    if s in ("0", "EGD"):
        return "EGD", args.cache_egd, args.egd_dir
    if s in ("1", "UTSW"):
        return "UTSW", args.cache_utsw, args.utsw_dir
    stop(f"unknown site {site!r} in lock_predictions.csv")


def load_case(site, pid):
    name, _, d = site_dirs(site)
    fp_ = os.path.join(d, "cases", f"{pid}.npz")
    if not os.path.exists(fp_):
        stop(f"{fp_} not found ({name} patient)")
    z_ = np.load(fp_)
    return z_["x"].astype(np.float32), z_["seg"].astype(np.int16)


# ── patient ──────────────────────────────────────────────────────────────────────────────────────────────
def candidates():
    g = LP[LP.combo.isin(SUBS) & LP.task.isin(TASKS)].copy()
    lab = g.drop_duplicates(["pid", "task"]).pivot(index="pid", columns="task", values="y")
    full = lab[(lab[TASKS] >= 0).all(axis=1)].index
    g = g[g.pid.isin(full)]
    g["dec"] = (g.p_stacked >= g.thr_stacked).astype(int)
    g["ok"] = (g.dec == g.y).astype(int)
    g["margin"] = np.abs(logit(g.p_stacked) - logit(g.thr_stacked))
    c = g.groupby("pid").agg(site=("site", "first"), n_correct=("ok", "sum"), n=("ok", "size"),
                             margin=("margin", "mean")).reset_index()
    c = c.join(lab.loc[c.pid, TASKS].reset_index(drop=True))
    return c.sort_values(["n_correct", "margin"], ascending=[False, False]).reset_index(drop=True)


CAND = candidates()
if args.pid:
    if args.pid not in set(LP.pid):
        stop(f"--pid {args.pid} is not a held-out patient of lock_predictions.csv")
    PID = args.pid
    rule = "given with --pid"
else:
    if CAND.empty:
        stop("no held-out patient is labelled for all three tasks")
    PID = None
    for r in CAND.itertuples():
        if (load_case(r.site, r.pid)[1] > 0).any():
            PID = r.pid
            break
    if PID is None:
        stop("no candidate has a non-empty reference mask")
    rule = ("held-out, labelled for all three tasks, non-empty reference mask; most correct final-model "
            "decisions over the panels, then largest mean |logit p - logit threshold|")
print("  candidates (first five): " + "; ".join(
    f"{r.pid} ({site_dirs(r.site)[0]}, correct {r.n_correct}/{r.n}, margin {r.margin:.2f}, "
    + ", ".join(f"{TNAME[t]} {CLS[t][int(getattr(r, t))]}" for t in TASKS) + ")"
    for r in CAND.head(5).itertuples()))
P = LP[LP.pid == PID]
SITE = P.site.iloc[0]
SITE_NAME, CACHE_DIR, _ = site_dirs(SITE)
Y = {t: int(P[P.task == t].y.iloc[0]) if (P.task == t).any() else -1 for t in TASKS}
print(f"  patient {PID} ({SITE_NAME}): " + ", ".join(
    f"{TNAME[t]} {CLS[t][Y[t]] if Y[t] >= 0 else 'unlabelled'}" for t in TASKS) + f"  [{rule}]")

# ── cached features of the patient ───────────────────────────────────────────────────────────────────────
meta = json.load(open(os.path.join(CACHE_DIR, "meta.json")))
ids = [str(i) for i in meta["ids"]]
if PID not in ids:
    stop(f"{PID} is not in the {SITE_NAME} cache {CACHE_DIR}")
ci = ids.index(PID)
R = {k: np.asarray(np.load(os.path.join(CACHE_DIR, f"{k}.npy"), mmap_mode="r")[ci], dtype=np.float32) for k in KEYS}
if R["f_en"].shape[0] != len(COMBO_KEYS):
    stop(f"cache rows have {R['f_en'].shape[0]} subsets, expected {len(COMBO_KEYS)}")
RES = int(meta.get("res", R["seg_pred"].shape[-1]))
K_SINGLE = [COMBO_KEYS.index(c) for c in ("1000", "0100", "0010", "0001")]


def feats(k, views=False):
    f_en = torch.from_numpy(R["f_en"][k][None]).to(device)
    if views:                                        # 'views' heads: the singleton views of the present sequences
        av = ALL_COMBOS[k]
        f_en = torch.cat([f_en] + [torch.from_numpy(R["f_en"][K_SINGLE[m]][None]).to(device) * float(av[m])
                                   for m in range(4)], 1)
    return (f_en, torch.from_numpy(R["seg_feat"][k][None]).to(device),
            torch.from_numpy(R["seg_pred"][k][None]).to(device),
            torch.tensor([ALL_COMBOS[k]], dtype=torch.float32, device=device))


# ── heads ────────────────────────────────────────────────────────────────────────────────────────────────
HEADS, ARMS, INFO = [], set(), []
for s in SEEDS:
    fp = os.path.join(args.heads, f"final_head_s{s}.pt")
    if not os.path.exists(fp):
        stop(f"{fp} not found")
    ck = torch.load(fp, map_location="cpu", weights_only=False)
    try:
        head = head_arms.build_head(ck["arm"], ck["tasks"], idh_mut=1)
    except Exception as e:                                   # an arm name this head_arms.py does not know
        print(f"  [note] build_head({ck['arm']!r}) failed ({type(e).__name__}); built from the stored arm_cfg")
        head = head_arms.EarlySegFusionHead(ck["tasks"], **ck["arm_cfg"]["kw"])
    mi, un = head.load_state_dict(ck["state"], strict=False)
    if mi or un:
        stop(f"{fp}: {len(mi)} missing / {len(un)} unexpected tensors (e.g. {(list(mi) + list(un))[:3]})")
    if not hasattr(head, "explain"):
        stop(f"{fp}: the head has no 'explain' map (arm {ck['arm']})")
    head.to(device).eval()
    HEADS.append(head)
    ARMS.add(ck["arm"])
    mix = {t: float(torch.sigmoid(head.task_mix_logit[t]).item()) for t in TASKS
           if hasattr(head, "task_mix_logit") and t in head.task_mix_logit}
    INFO.append({"seed": s, "arm": ck["arm"], "epochs_trained": ck.get("epochs_trained"),
                 "schedule_epochs": ck.get("schedule_epochs"), "protocol": ck.get("protocol"), "task_mix": mix})
if len(ARMS) != 1:
    stop(f"the heads are different arms: {sorted(ARMS)}")
print(f"  heads: {next(iter(ARMS))}, seeds {SEEDS}, stopped at epochs "
      f"{[i['epochs_trained'] for i in INFO]}; fused-path share of the decision (task_mix): "
      + ", ".join(f"{TNAME[t]} {np.mean([i['task_mix'].get(t, np.nan) for i in INFO]):.2f}" for t in TASKS))

# check 1: the heads reproduce the stored deep-head probabilities of this patient
with torch.no_grad():
    PD = {t: np.zeros((len(HEADS), len(COMBO_KEYS))) for t in TASKS}
    for h, head in enumerate(HEADS):
        for k in range(len(COMBO_KEYS)):
            o, _ = head(*feats(k, bool(getattr(head, "views", False))))
            for t in TASKS:
                PD[t][h, k] = float(torch.softmax(o[t].float(), -1)[0, 1])
worst = 0.0
for t in TASKS:
    st = P[P.task == t].set_index("combo").reindex(COMBO_KEYS).p_deep.values
    worst = max(worst, float(np.nanmax(np.abs(PD[t].mean(0) - st))))
CHECK1 = worst
print(f"  check 1, heads vs stored p_deep (15 subsets x {len(TASKS)} tasks): max |diff| {worst:.1e}")
if worst > args.tol_prob:
    stop("the heads do not reproduce the stored deep-head probabilities: wrong heads, wrong cache, or a cache "
         "of another backbone")


# ── backbone: predicted tumor + check 2 ─────────────────────────────────────────────────────────────────
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    mi_, un_ = MMTSeg().load_state_dict(sd, strict=False)
    if mi_ or un_:
        stop(f"{path}: {len(mi_)} missing / {len(un_)} unexpected keys: not an MMTSeg backbone of this code")
    del ck, sd
    return load_backbone(path)


X, SEG = load_case(SITE, PID)
model = load_model(args.backbone)
model.eval()
need = sorted(set(SUBS) | {"1111"}, key=COMBO_KEYS.index)
PRED, worst = {}, {}
with torch.no_grad():
    x = torch.from_numpy(X[None]).to(device)
    skips, enh = [], []
    for m in range(4):
        sk, bt = model.enc_m[m](x[:, m:m + 1])
        sk[0] = None
        skips.append([v.float() if v is not None else None for v in sk])
        enh.append(model.ufe[m](bt).float())
    sd_ = model.seg_dec
    for c in need:
        k = COMBO_KEYS.index(c)
        delta = torch.tensor([ALL_COMBOS[k]], dtype=torch.float32, device=device)
        present = [m for m in range(4) if ALL_COMBOS[k][m]]
        denom = delta.sum(1).clamp(min=1.0).view(-1, 1, 1, 1, 1)
        f_en = model.cmf(enh, delta)
        x5 = sd_.up5(f_en, _avg_level(skips, 4, present, denom))
        x4 = sd_.up4(x5, _avg_level(skips, 3, present, denom))
        x3 = sd_.up3(x4, _avg_level(skips, 2, present, denom))
        x2 = sd_.up2(x3, _avg_level(skips, 1, present, denom))
        pred = sd_.head_final(sd_.up1(x2)).float()
        new = {"f_en": f_en[0].float().cpu().numpy(),
               "seg_feat": F.adaptive_avg_pool3d(x5.float(), RES)[0].cpu().numpy(),
               "seg_pred": F.adaptive_avg_pool3d(pred, RES)[0].cpu().numpy()}
        worst[c] = max(float(np.abs(new[kk] - R[kk][k]).max()) / max(float(np.abs(R[kk][k]).max()), 1e-6)
                       for kk in KEYS)
        p_ = pred[0].cpu().numpy()
        PRED[c] = {"WT": p_[0] >= 0.5, "TC": p_[1] >= 0.5, "ET": p_[2] >= 0.5}
        del f_en, x5, x4, x3, x2, pred
    del skips, enh, model
print("  check 2, backbone vs cached features of the patient (max relative difference): "
      + ", ".join(f"{subset_name(c)} {worst[c]:.1e}" for c in need))
if max(worst.values()) > args.tol_cache:
    stop(f"--backbone {args.backbone} does not reproduce the cached features: it is not the backbone behind "
         f"the reported results")
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ── Grad-CAM ─────────────────────────────────────────────────────────────────────────────────────────────
def cam_head(head, k, t, sign):
    store = {}
    hk = head.explain.register_forward_hook(lambda mod, inp, out: store.__setitem__("A", out))
    try:
        with torch.enable_grad():
            o, _ = head(*feats(k, bool(getattr(head, "views", False))))
            s = sign * (o[t][0, 1] - o[t][0, 0])
            A = store["A"]
            g, = torch.autograd.grad(s, A)
    finally:
        hk.remove()
    A, g = A.detach().double()[0], g.detach().double()[0]
    cam = (g.mean((1, 2, 3), keepdim=True) * A).sum(0) if args.method == "gradcam" else (g * A).sum(0)
    return cam.cpu().numpy()


GT = SEG > 0
WT3 = {c: PRED[c]["WT"] for c in need}
BRAIN = np.zeros(X.shape[1:], bool)
for m in range(4):
    BRAIN |= np.abs(X[m] - X[m].flat[0]) > 1e-6
CHANCE = float(GT.sum() / max(BRAIN.sum(), 1))
CAM8, CAMUP, PAN = {}, {}, {}
for t in TASKS:
    g = P[P.task == t].set_index("combo")
    for c in SUBS:
        k = COMBO_KEYS.index(c)
        p_s, thr = float(g.loc[c, "p_stacked"]), float(g.loc[c, "thr_stacked"])
        dec = int(p_s >= thr)
        sign = (1.0 if dec == 1 else -1.0) * (1.0 if W_DEEP[t] >= 0 else -1.0)
        cam = np.mean([cam_head(h, k, t, sign) for h in HEADS], 0)
        cam = np.maximum(cam, 0.0)
        CAM8[(t, c)] = cam
        up = F.interpolate(torch.from_numpy(cam)[None, None].float(), size=X.shape[1:], mode="trilinear",
                           align_corners=False)[0, 0].numpy()
        up = np.maximum(up, 0.0) * BRAIN
        CAMUP[(t, c)] = up
        PAN[(t, c)] = {"p_stacked": p_s, "thr_stacked": thr, "decision": CLS[t][dec],
                       "correct": (dec == Y[t]) if Y[t] >= 0 else None, "p_deep_stored": float(g.loc[c, "p_deep"]),
                       "p_deep_heads": float(PD[t][:, k].mean()), "explained_class": CLS[t][dec],
                       "share_in_reference_tumor": float((up * GT).sum() / max(up.sum(), 1e-12)),
                       "map_max_8": float(cam.max())}
ROWMAX = {t: max(CAM8[(t, c)].max() for c in SUBS) for t in TASKS}
for t in TASKS:
    if ROWMAX[t] <= 0:
        print(f"  [note] {TNAME[t]}: every map is zero after ReLU (no positive evidence on the explained map)")


# ── display ──────────────────────────────────────────────────────────────────────────────────────────────
def dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


Z = args.slice if args.slice is not None else int(np.argmax(GT.sum((0, 1)) if GT.any() else WT3["1111"].sum((0, 1))))
DICE = dice(WT3["1111"], GT) if GT.any() else float("nan")
b2 = BRAIN[:, :, Z]
rr, cc = np.where(b2)
if rr.size == 0:
    stop(f"slice {Z} holds no brain")
r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
side = min(max(r1 - r0, c1 - c0) + 6, X.shape[1], X.shape[2])
rm, cm = (r0 + r1) // 2, (c0 + c1) // 2
r0, c0 = int(np.clip(rm - side // 2, 0, X.shape[1] - side)), int(np.clip(cm - side // 2, 0, X.shape[2] - side))
CROP = (slice(r0, r0 + side), slice(c0, c0 + side))


def sl(a):
    """Axial slice Z, cropped; displayed as a.T with origin 'lower' (axis 0 sagittal, 1 coronal, 2 axial)."""
    return a[:, :, Z][CROP].T


def norm(img, mask):
    v = img[mask] if mask.any() else img.ravel()
    lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


IMG = {m: norm(sl(X[SEQ.index(m)]), sl(BRAIN)) for m in SEQ}
labels_gt = sorted(int(v) for v in np.unique(SEG) if v > 0)
SUBREG = len(labels_gt) > 1


def seg_layers(kind):
    """{class: 2-D mask}: subregions when the reference has them, else the whole tumor."""
    if kind == "gt":
        if not SUBREG:
            return {"WT": sl(GT)}
        return {"ED": sl(SEG == 2), "NCR": sl(SEG == 1), "ET": sl((SEG == 3) | (SEG == 4))}
    p = PRED["1111"]
    if not SUBREG:
        return {"WT": sl(p["WT"])}
    tc, et = p["TC"] & p["WT"], p["ET"] & p["TC"] & p["WT"]
    return {"ED": sl(p["WT"] & ~tc), "NCR": sl(tc & ~et), "ET": sl(et)}


plt.rcdefaults()
plt.rcParams.update({"font.family": "sans-serif", "font.size": S_BASE, "axes.titlesize": S_BASE,
                     "axes.labelsize": S_BASE, "legend.fontsize": S_SMALL, "savefig.dpi": args.dpi,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
                     "axes.titlelocation": "center", "legend.frameon": False})
OUTLINE = [pe.withStroke(linewidth=1.6, foreground="black")]
wr = [1, 0.24, 1, 1, 1, 1]
fig = plt.figure(figsize=(args.width, args.width * 0.69))
gs = fig.add_gridspec(3, 6, width_ratios=wr, left=0.005, right=0.995, top=0.90, bottom=0.115,
                      wspace=0.04, hspace=0.20)
AX = [[fig.add_subplot(gs[r, 0])] + [fig.add_subplot(gs[r, j]) for j in range(2, 6)] for r in range(3)]
for row in AX:
    for ax in row:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)


def letter(ax, s):
    ax.text(0.03, 0.97, f"({s})", transform=ax.transAxes, ha="left", va="top", color="white",
            fontsize=S_BASE + 1, fontweight="bold", path_effects=OUTLINE)


# column 1: the four sequences, the reference tumor, the prediction
n = IMG["FLAIR"].shape[0]
gap = 2
mos = np.zeros((2 * n + gap, 2 * n + gap))
for i, m in enumerate(SEQ):                      # FLAIR | T1ce over T1 | T2
    rr_, cc_ = (1 - i // 2) * (n + gap), (i % 2) * (n + gap)
    mos[rr_:rr_ + n, cc_:cc_ + n] = IMG[m]
ax = AX[0][0]
ax.imshow(mos, cmap="gray", origin="lower", interpolation="nearest", vmin=0, vmax=1)
for i, m in enumerate(SEQ):
    xq, yq = (i % 2) * 0.5 + 0.48, (1 - i // 2) * 0.5 + 0.02
    ax.text(xq, yq, m, transform=ax.transAxes, ha="right", va="bottom", color="white", fontsize=S_SMALL,
            path_effects=OUTLINE)
ax.set_title("Input sequences", pad=3)
for r, (kind, title) in enumerate((("gt", "Ground truth"), ("pred", "Predicted (all four)")), 1):
    ax = AX[r][0]
    ax.imshow(IMG["FLAIR"], cmap="gray", origin="lower", interpolation="nearest", vmin=0, vmax=1)
    for cl, msk in seg_layers(kind).items():
        if msk.any():
            rgba = np.zeros(msk.shape + (4,))
            rgba[..., :3] = matplotlib.colors.to_rgb(C_SEG[cl])
            rgba[..., 3] = 0.55 * msk
            ax.imshow(rgba, origin="lower", interpolation="nearest")
    ax.set_title(title, pad=3, linespacing=1.1)
    if kind == "pred" and DICE == DICE:
        ax.text(0.03, 0.03, f"WT Dice {DICE:.2f}", transform=ax.transAxes, ha="left", va="bottom", color="white",
                fontsize=S_SMALL, path_effects=OUTLINE)
for r, s in zip(range(3), "afk"):
    letter(AX[r][0], s)

# columns 2-5: Grad-CAM per task (row) and subset (column)
cmap = plt.get_cmap("inferno")
for r, t in enumerate(TASKS):
    for j, c in enumerate(SUBS):
        ax = AX[r][j + 1]
        bg = args.bg if c[SEQ.index(args.bg)] == "1" else next(m for m in ("FLAIR", "T2", "T1ce", "T1")
                                                                   if c[SEQ.index(m)] == "1")
        ax.imshow(IMG[bg], cmap="gray", origin="lower", interpolation="nearest", vmin=0, vmax=1)
        v = np.clip(sl(CAMUP[(t, c)]) / max(ROWMAX[t], 1e-12), 0, 1)
        rgba = cmap(v)
        rgba[..., 3] = 0.85 * v ** 0.8
        ax.imshow(rgba, origin="lower", interpolation="bilinear")
        if sl(GT).any():
            ax.contour(sl(GT).astype(float), levels=[0.5], colors=[C_OUT], linewidths=0.7)
        d = PAN[(t, c)]
        mark = "" if d["correct"] is None else ("  ✓" if d["correct"] else "  ✗")
        ax.text(0.03, 0.03, f"{DEC[t][int(d['p_stacked'] >= d['thr_stacked'])]}{mark}\n"
                f"p {d['p_stacked']:.2f} \u00b7 {100 * d['share_in_reference_tumor']:.0f}% in tumor",
                transform=ax.transAxes, ha="left", va="bottom", color="white", fontsize=S_SMALL,
                linespacing=1.15, path_effects=OUTLINE)
        if bg != args.bg:
            ax.text(0.97, 0.97, bg, transform=ax.transAxes, ha="right", va="top", color="white",
                    fontsize=S_SMALL, path_effects=OUTLINE)
        letter(ax, "bcdeghijlmno"[4 * r + j])
        if r == 0:
            nseq = c.count("1")
            ax.set_title(f"{subset_name(c)}\n({nseq} sequence{'s' if nseq > 1 else ''})", pad=3,
                         linespacing=1.1)
    AX[r][1].set_ylabel(f"{TNAME[t]}\ntrue: {CLS[t][Y[t]] if Y[t] >= 0 else 'n/a'}", fontsize=S_BASE,
                        fontweight="bold", labelpad=3, linespacing=1.15)

# legends: segmentation classes under column 1, map scale under columns 2-5
p0, p5 = AX[2][1].get_position(), AX[2][4].get_position()
cax = fig.add_axes([p0.x0 + 0.1 * (p5.x1 - p0.x0), 0.075, 0.8 * (p5.x1 - p0.x0), 0.018])
sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=cmap)
cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
cb.set_ticks([0, 0.5, 1])
cb.ax.tick_params(labelsize=S_SMALL, length=2, width=0.5)
cb.outline.set_linewidth(0.5)
cb.set_label(("Grad-CAM" if args.method == "gradcam" else "HiResCAM")
             + ", scaled to the largest value of each row", fontsize=S_SMALL, labelpad=2)
hs = ([Patch(color=C_SEG[k], alpha=0.8) for k in ("ED", "NCR", "ET")] if SUBREG
      else [Patch(color=C_SEG["WT"], alpha=0.8)])
ls_ = ["Edema", "Necrotic core", "Enhancing"] if SUBREG else ["Whole tumor"]
hs.append(matplotlib.lines.Line2D([], [], color=C_OUT, lw=1.0))
ls_.append("Reference outline")
q = AX[2][0].get_position()
fig.legend(hs, ls_, loc="upper center", bbox_to_anchor=((q.x0 + q.x1) / 2, 0.105), ncol=1,
           fontsize=S_SMALL, handlelength=1.2, handletextpad=0.4, labelspacing=0.25, borderaxespad=0)

for f in [s.strip() for s in args.formats.split(",") if s.strip()]:
    fig.savefig(os.path.join(args.out, f"gradcam_figure.{f}"))
plt.close(fig)

# ── record ───────────────────────────────────────────────────────────────────────────────────────────────
rec = {"version": VERSION, "pid": PID, "site": SITE_NAME, "selection_rule": rule,
       "labels": {t: (CLS[t][Y[t]] if Y[t] >= 0 else None) for t in TASKS},
       "subsets": SUBS, "method": args.method, "background": args.bg, "axial_slice": Z,
       "reference_has_subregions": SUBREG, "wt_dice_all_four": DICE,
       "wt_dice_by_subset": {c: dice(WT3[c], GT) for c in need} if GT.any() else None,
       "reference_tumor_share_of_brain": CHANCE, "stacker_w_deep": W_DEEP, "heads": INFO,
       "check_heads_vs_stored_p_deep_max_abs": CHECK1, "check_backbone_vs_cache_max_rel": worst, "backbone": os.path.abspath(args.backbone),
       "panels": {f"{t}|{c}": PAN[(t, c)] for t in TASKS for c in SUBS},
       "candidates_top5": CAND.head(5).assign(site=lambda d: d.site.map(lambda s: site_dirs(s)[0]))
       .to_dict(orient="records")}
json.dump(rec, open(os.path.join(args.out, "gradcam_patient.json"), "w"), indent=1, default=float)
np.savez_compressed(os.path.join(args.out, "gradcam_maps.npz"),
                    **{f"{t}__{c}": CAM8[(t, c)] for t in TASKS for c in SUBS}, pid=np.array(PID))
for t in TASKS:
    print(f"  {TNAME[t]:<7}" + "  ".join(
        f"{subset_name(c)}: p {PAN[(t, c)]['p_stacked']:.2f} ({PAN[(t, c)]['decision']}"
        f"{'' if PAN[(t, c)]['correct'] is None else (', correct' if PAN[(t, c)]['correct'] else ', wrong')}), "
        f"{100 * PAN[(t, c)]['share_in_reference_tumor']:.0f}% in tumor" for c in SUBS))
print(f"  reference tumor = {100 * CHANCE:.1f}% of the brain (the share a map spread evenly would have); "
      f"WT Dice all four {DICE:.3f}; slice {Z}")
print(f"  -> {os.path.join(args.out, 'gradcam_figure')}.{{{args.formats}}}, gradcam_patient.json, gradcam_maps.npz")
