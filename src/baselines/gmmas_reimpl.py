"""
═══════════════════════════════════════════════════════════════════════════════
GMMAS re-implementation — Liu et al., "GMMAS: Glioma Multiparametric MRI
Analysis System ...", Medicine Advances 2026;4:164–178 (doi 10.1002/med4.70064)
trained and evaluated on OUR pooled EGD + UTSW cohort with OUR locked test set,
so it can be compared head-to-head with MMTSeg + RadiomicsHead at all 15
sequence subsets.
═══════════════════════════════════════════════════════════════════════════════

No official code is available; everything below follows the paper text and
Fig. 2/4/5. Choices the paper leaves open are marked [ASSUMPTION] and are
listed in IMPLEMENTATION_NOTES at the bottom of this docstring.

WHAT IS IMPLEMENTED (paper section → code)
  §2.2 / Fig. 2  architecture                          → class GMMAS
     • per-sequence CNN encoders (3×3×3 conv, stride-2 down-sampling)
     • "Average layer": mean over the AVAILABLE sequences at every level
       (missing sequences are skipped, not zero-filled)
     • feature refinement: linear projection + position embedding +
       Transformer layers on the bottleneck tokens
     • global MRI feature extraction: U-Net on the down-sampled whole volume
       (also predicts a coarse tumour mask)
     • channel-attention fusion (global average + max pooling) of global
       and local features, at the bottleneck and two decoder levels
     • segmentation decoder with skip connections (cascaded up-sampling)
     • multi-task classifier: pooled "fused output" + pooled "U-Net encoder
       output" → fully connected network → IDH / 1p19q / grade heads
  §2.2  training: SGD, lr 1e-4 with decay, batch 2                → run_stage
  §2.3  uncertainty-based multitask loss, Eq. (2)–(4)         → UncertaintyLoss
  §2.4  dual-stage semi-supervised learning
     stage 1: distribution alignment + MC-dropout epistemic uncertainty,
              dual threshold τc ≥ 0.95 & τu ≤ 0.1, then self-training → ssl1
     stage 2: EMA teacher on weak views (crop/flip/resize) supervises two
              strong views (brightness/contrast, CutMix, Gaussian blur) with
              feature-level complementary channel dropout (UniMatch V2) → ssl2
  §2.5 / Fig. 5 adaptation module: SimSiam on two complementary sequence
              groups, 3-layer projector + predictor, Eq. (5)            → adapt
  §3.2  tumour voxel filter (post-processing of the segmentation)  → evaluate
  Missing-sequence evaluation: ALL 15 subsets (the paper reports only
  "drop one sequence", Fig. 7 / Table 4).

NOT IMPLEMENTED: MGMT head (three tasks only, as in our work), the
"Summarize and Separate" strategy (described only in the supplement),
Tumor-CutMix calibration, GMMAS-GPT / platform.

STAGES (run on Kaggle T4, resumable)
    python gmmas_reimpl.py --benchmark                 # speed + memory check, 10 its
    python gmmas_reimpl.py                             # sup → ssl1 → ssl2 → adapt → eval
    python gmmas_reimpl.py --resume-from /kaggle/input/<prev-version>/gmmas_out
    python gmmas_reimpl.py --stages eval --external-dir <UCSF 128^3 build>
    python gmmas_reimpl.py --selftest                  # CPU, synthetic, minutes
  Each stage saves <stage>_last.pt every epoch and <stage>_best.pt (best
  validation score). When --time-limit-h is reached the script saves and
  exits; commit the notebook version, attach its output as a dataset and
  rerun with --resume-from.

DATA (identical to run_pooled_locked_full.py)
  EGD cls_ids (ab_common.build_split) + UTSW cls_ids (utsw split.json),
  labels from ab_common.load_labels / UTSW labels.csv, tasks from
  mmtseg_multitask_heads.usable_tasks, the SAME lock_ids.json as test set.
  Inputs: the 128³ npz builds (x: FLAIR, T1ce, T1, T2; seg: WT). The lock is
  never used for training, SSL, model selection or thresholds. 15 % of the dev
  pool (stratified by site × grade × IDH) is held out for model selection and
  operating thresholds.

OUTPUT (--out, default /kaggle/working/gmmas_out)
  gmmas_lock_all_subsets.csv     arm × task × combo: AUC [95% CI], ACC, bAcc,
                                 Sens, Spec, PPV, NPV, F1 (val thresholds)
  gmmas_seg.csv                  WT Dice per combo (raw and voxel-filtered)
  gmmas_probs_<arm>_<set>.csv    per-patient probabilities (for paired tests)
  gmmas_vs_ours.csv              side-by-side with --ours-csv if given
  *_best.pt / *_last.pt, state.json, val_ids.json, pseudo_labels.json

CHANGES IN v2 (the v1 run is invalid and must not be reported)
  • Uncertainty weighting: σ = 0.5 + softplus(ρ), initialised at 2.0. In v1
    (σ = exp(s), s clamped at −3) σ collapsed to the clamp: each task CE was
    weighted ≈ 4·10^4 and the segmentation loss 0.44, so segmentation (and
    with it the tumour crop at inference) was badly under-trained.
  • Every epoch logs the raw segmentation / per-task losses and σ; a loss
    above 50 prints a warning.
  • Inference crop: centre on the global coarse mask, then re-centre on the
    main branch's own full-resolution tumour prediction.
  • gmmas_localisation.csv: fraction of the GT tumour inside the
    classification crop, per arm × subset (detects mis-localised crops).
  • v1 output folders are refused for resuming.

IMPLEMENTATION_NOTES  ([ASSUMPTION] = not specified in the paper)
  1. Input geometry: main branch on a 96³ tumour-centred crop of the 128³
     volume (training: GT centroid + jitter, "tumour-protect crop";
     inference: centroid of the global branch's coarse prediction); global
     branch on the whole volume down-sampled ×2 (64³). [ASSUMPTION sizes]
  2. Channel widths 16-32-64-128-256, 4 Transformer layers × 8 heads, MLP
     256→128 with dropout 0.3 (used for MC-dropout). [ASSUMPTION]
  3. Global features are aligned to the crop with ROI sampling before the
     channel-attention fusion (fusion = 1×1 conv on [local, global] →
     channel attention from avg+max pooling → residual add). [ASSUMPTION]
  4. SGD momentum 0.99, Nesterov, polynomial decay (0.9) from lr 1e-4;
     paper: "SGD ... gradually reducing learning rate, starting at 0.0001".
     500 epochs on 8 V100 are not feasible on one T4; epochs per stage are
     arguments (defaults 150 / 30 / 40 / 40). [ASSUMPTION momentum, schedule]
  5. Eq. (3)–(4) nested form (σ_cls over Σ task terms, log σ regularisers),
     σ learned with the network; a task term is used only when the batch
     holds a label for it. σ = 0.5 + softplus(ρ), σ0 = 2.0 (Fig. 3a): taken
     literally, the nested form has no finite minimum once the mean training
     CE drops below 1/e (L_cls becomes negative and σ_cls → 0), which is what
     wrecked v1. The bound caps every weight at 4. [ASSUMPTION bound] Segmentation loss = Dice + BCE
     on the crop + 0.5 × the same on the global coarse mask. [ASSUMPTION loss]
  6. SSL pool = dev-training patients whose label for a task is missing
     (incomplete annotation); --extra-unlabeled adds cohort npz files that
     are outside the classification cohort and outside the lock.
  7. Adaptation: SimSiam on the pooled encoder bottleneck of two random
     complementary sequence groups; the full-sequence supervised loss is
     kept during this fine-tuning so the heads stay calibrated. Projector
     uses LayerNorm (batch of 2 makes BatchNorm unusable). [ASSUMPTION]
  8. Model selection: mean validation AUC over tasks with all four
     sequences (sup, ssl1, ssl2); mean over all 15 subsets for adapt.
     [ASSUMPTION]
  9. Thresholds: Youden index on the validation predictions of the same
     subset (lock never used).
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import copy
import itertools
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
# data (Kaggle defaults = the paths used by run_pooled_locked_full.py)
ap.add_argument("--egd-dir", default=None, help="EGD 128^3 build; default ab_config.DATA_DIR")
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
ap.add_argument("--external-dir", default=None,
                help="independent test cohort, same npz format + labels.csv (e.g. UCSF-PDGM)")
ap.add_argument("--ours-csv", default=None,
                help="pooled_locked_all_subsets.csv of our model for the side-by-side table")
ap.add_argument("--extra-unlabeled", type=int, default=0,
                help="add up to N npz cases outside the cohort and the lock to the SSL pool")
ap.add_argument("--out", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "gmmas_out"))
ap.add_argument("--resume-from", default=None,
                help="folder of a previous run (e.g. an attached Kaggle output)")
ap.add_argument("--stages", default="sup,ssl1,ssl2,adapt,eval")
ap.add_argument("--eval-arms", default="sup,ssl2,adapt",
                help="checkpoints evaluated: sup = base GMMAS, ssl2 = + dual-stage SSL "
                     "(vanilla for missing sequences), adapt = + adaptation module")
# schedule
ap.add_argument("--epochs-sup", type=int, default=150)
ap.add_argument("--epochs-ssl1", type=int, default=30)
ap.add_argument("--epochs-ssl2", type=int, default=40)
ap.add_argument("--epochs-adapt", type=int, default=40)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--momentum", type=float, default=0.99)
ap.add_argument("--val-frac", type=float, default=0.15)
ap.add_argument("--val-every", type=int, default=5)
ap.add_argument("--time-limit-h", type=float, default=11.3)
ap.add_argument("--no-amp", action="store_true")
# model
ap.add_argument("--crop", type=int, default=96)
ap.add_argument("--base-ch", type=int, default=16)
ap.add_argument("--tf-layers", type=int, default=4)
ap.add_argument("--tf-heads", type=int, default=8)
# SSL / adaptation
ap.add_argument("--mc-passes", type=int, default=10)
ap.add_argument("--tau-c", type=float, default=0.95)
ap.add_argument("--tau-u", type=float, default=0.10)
ap.add_argument("--ema", type=float, default=0.99)
ap.add_argument("--lambda-u", type=float, default=1.0)
ap.add_argument("--lambda-simsiam", type=float, default=1.0)
ap.add_argument("--train-mod-drop", type=float, default=0.0,
                help="OPTIONAL stronger baseline (not in the paper): probability of training a "
                     "sample with a random incomplete sequence subset. 0 = paper protocol. "
                     "Use a separate --out folder (e.g. gmmas_out_md).")
ap.add_argument("--sigma-init", type=float, default=2.0,
                help="initial uncertainty σ for every term (paper Fig. 3a starts at 2.0)")
ap.add_argument("--sigma-min", type=float, default=0.5,
                help="lower bound of σ (keeps the loss weights bounded)")
# evaluation
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--seg-eval", default="all", choices=["all", "1111", "none"])
ap.add_argument("--filter-min-vox", type=int, default=100,
                help="tumour voxel filter: drop predicted components smaller than this")
# misc
ap.add_argument("--benchmark", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

if args.selftest:                              # always a fresh synthetic run
    args.out = os.path.join(os.getcwd(), "gmmas_selftest_out")
    shutil.rmtree(args.out, ignore_errors=True)
    args.crop, args.base_ch, args.tf_layers, args.tf_heads = 32, 4, 1, 2
    args.mc_passes, args.n_boot, args.val_every = 4, 50, 1
    for k in ("epochs_sup", "epochs_ssl1", "epochs_ssl2", "epochs_adapt"):
        setattr(args, k, 2)
    args.tau_c, args.tau_u = 0.5, 0.5          # so that pseudo-labels occur
    args.val_frac = 0.35                       # enough validation cases for an AUC

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = (DEV.type == "cuda") and not args.no_amp
T0 = time.time()
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
SHORT = ["F", "Tc", "T1", "T2"]
ALL_COMBOS = [tuple(int(i in c) for i in range(4))
              for r in range(1, 5) for c in itertools.combinations(range(4), r)]
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
MODS_LABEL = {k: ("ALL4" if k == "1111" else
                  "+".join(SHORT[i] for i in range(4) if k[i] == "1")) for k in COMBO_KEYS}
TASK_ORDER = ("idh", "codel", "grade")


def log(msg):
    el = (time.time() - T0) / 3600
    print(f"[{el:5.2f} h] {msg}", flush=True)


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ═════════════════════════════════════════════════════════════════════════════
# A. COHORT
# ═════════════════════════════════════════════════════════════════════════════
def case_path(d, pid):
    for p in (os.path.join(d, "cases", f"{pid}.npz"), os.path.join(d, f"{pid}.npz")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no npz for {pid} under {d}")


def load_cohort():
    """Same cohort, labels and lock as run_pooled_locked_full.py."""
    sys.path.insert(0, os.getcwd())
    try:
        import ab_config as C
        from ab_common import build_split, load_labels
        from mmtseg_multitask_heads import usable_tasks
    except ImportError as e:
        raise SystemExit(f"  STOP: {e}. Run next to ab_config.py / ab_common.py / "
                         f"mmtseg_multitask_heads.py (as run_pooled_locked_full.py does).")
    ids_e = build_split()["cls_ids"]
    lab_e = (load_labels()[lambda d: d.patient_id.isin(ids_e)]
             .set_index("patient_id").loc[ids_e])
    with open(args.utsw_split) as f:
        ids_u = json.load(f)["cls_ids"]
    lab_u = (pd.read_csv(os.path.join(args.utsw_dir, "labels.csv"), dtype={"patient_id": str})
             .set_index("patient_id").loc[ids_u])
    tasks_all = usable_tasks(lab_e.reset_index())
    tasks = {t: tasks_all[t] for t in TASK_ORDER if t in tasks_all}
    y = {t: pd.concat([lab_e[c["col"]], lab_u[c["col"]]]).values.astype(int)
         for t, c in tasks.items()}
    egd_dir = args.egd_dir or C.DATA_DIR
    ids = list(ids_e) + list(ids_u)
    paths = [case_path(egd_dir, p) for p in ids_e] + [case_path(args.utsw_dir, p) for p in ids_u]
    with open(args.lock_json) as f:
        lock_ids = set(json.load(f))
    extra = []
    if args.extra_unlabeled > 0:
        taken = set(ids) | lock_ids
        for d in (egd_dir, args.utsw_dir):
            cd = os.path.join(d, "cases") if os.path.isdir(os.path.join(d, "cases")) else d
            for fn in sorted(os.listdir(cd)):
                pid = fn[:-4]
                if fn.endswith(".npz") and not fn.startswith(".") and pid not in taken:
                    extra.append((pid, os.path.join(cd, fn)))
        extra = extra[:args.extra_unlabeled]
    return {"ids": ids, "paths": paths, "y": y, "tasks": tasks,
            "site": np.array([0] * len(ids_e) + [1] * len(ids_u)),
            "lock_ids": lock_ids, "extra": extra}


def make_synthetic(root, n=60, V=48):
    """Selftest cohort: tumour brightness / size carry the labels."""
    os.makedirs(os.path.join(root, "cases"), exist_ok=True)
    rng = np.random.default_rng(0)
    zz, yy, xx = np.mgrid[:V, :V, :V]
    brain = ((zz - V / 2) / (V * .42)) ** 2 + ((yy - V / 2) / (V * .45)) ** 2 + \
            ((xx - V / 2) / (V * .4)) ** 2 < 1
    ids, ys = [], {t: [] for t in TASK_ORDER}
    for i in range(n):
        idh, grade = int(rng.random() < .4), int(rng.random() < .5)
        codel = int(idh and rng.random() < .5) if rng.random() < .7 else -1
        c = rng.integers(V // 3, 2 * V // 3, 3)
        r = 4 + 3 * grade
        tum = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < r * r
        x = rng.normal(0, .3, (4, V, V, V)).astype(np.float32)
        for m in range(4):
            x[m] += tum * (1.0 + 0.8 * idh * (m == 0) + 0.8 * grade * (m == 1))
        x *= brain
        pid = f"S{i:03d}"
        np.savez_compressed(os.path.join(root, "cases", f"{pid}.npz"), x=x,
                            seg=tum.astype(np.uint8))
        ids.append(pid)
        ys["idh"].append(idh if rng.random() < .85 else -1)
        ys["grade"].append(grade)
        ys["codel"].append(codel)
    tasks = {t: {"col": t, "n": 2} for t in TASK_ORDER}
    lock = set(ids[-12:])
    pd.DataFrame({"patient_id": ids[-12:], **{t: ys[t][-12:] for t in TASK_ORDER}}).to_csv(
        os.path.join(root, "labels.csv"), index=False)
    return {"ids": ids, "paths": [os.path.join(root, "cases", f"{p}.npz") for p in ids],
            "y": {t: np.array(v) for t, v in ys.items()}, "tasks": tasks,
            "site": np.array([i % 2 for i in range(n)]), "lock_ids": lock, "extra": []}


class VolumeCache:
    """Volumes in RAM as float16 (+ uint8 tumour mask); ~19 MB per patient."""

    def __init__(self, paths):
        self.x, self.seg, self.cent = [], [], []
        for i, p in enumerate(paths):
            with np.load(p) as z:
                x = z["x"].astype(np.float16)
                s = (z["seg"] > 0).astype(np.uint8) if "seg" in z.files else \
                    np.zeros(x.shape[1:], np.uint8)
            self.x.append(x)
            self.seg.append(s)
            m = s if s.any() else (np.abs(x[0]) > 0)
            idx = np.argwhere(m)
            self.cent.append(idx.mean(0) if len(idx) else np.array(x.shape[1:]) / 2)
            if (i + 1) % 100 == 0:
                log(f"  cached {i + 1}/{len(paths)} volumes")
        self.V = self.x[0].shape[1]

    def __len__(self):
        return len(self.x)


# ═════════════════════════════════════════════════════════════════════════════
# B. MODEL
# ═════════════════════════════════════════════════════════════════════════════
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
        nn.LeakyReLU(0.01, inplace=True))


class Down(nn.Module):
    """3×3×3 stride-2 convolution + conv block (Fig. 2 legend)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.down = nn.Sequential(nn.Conv3d(cin, cout, 3, stride=2, padding=1, bias=False),
                                  nn.InstanceNorm3d(cout, affine=True),
                                  nn.LeakyReLU(0.01, inplace=True))
        self.block = conv_block(cout, cout)

    def forward(self, x):
        return self.block(self.down(x))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2)
        self.block = conv_block(cout + cskip, cout)

    def forward(self, x, skip):
        return self.block(torch.cat([self.up(x), skip], 1))


class ModalityEncoder(nn.Module):
    def __init__(self, chs):
        super().__init__()
        self.stem = conv_block(1, chs[0])
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(len(chs) - 1)])

    def forward(self, x):
        feats = [self.stem(x)]
        for d in self.downs:
            feats.append(d(feats[-1]))
        return feats


class GlobalUNet(nn.Module):
    """Global MRI feature extraction on the down-sampled whole volume."""

    def __init__(self, chs=(16, 32, 64, 128)):
        super().__init__()
        self.stem = conv_block(4, chs[0])
        self.d1, self.d2, self.d3 = Down(chs[0], chs[1]), Down(chs[1], chs[2]), Down(chs[2], chs[3])
        self.u3, self.u2, self.u1 = Up(chs[3], chs[2], chs[2]), Up(chs[2], chs[1], chs[1]), \
            Up(chs[1], chs[0], chs[0])
        self.head = nn.Conv3d(chs[0], 1, 1)
        self.chs = chs

    def forward(self, x):
        e0 = self.stem(x)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        u3 = self.u3(e3, e2)
        u2 = self.u2(u3, e1)
        u1 = self.u1(u2, e0)
        return {"bott": e3, "dec_q": u3, "dec_h": u2, "seg": self.head(u1)}


def roi_align(feat, roi, out, V):
    """Sample `feat` (whole-volume map) inside each sample's crop box.
    roi: (B, 4) = start z, y, x and size, in voxels of the V³ volume."""
    B = feat.shape[0]
    k = (torch.arange(out, device=feat.device, dtype=torch.float32) + 0.5) / out
    st, sz = roi[:, :3].float(), roi[:, 3:4].float()
    coord = (st[:, :, None] + k[None, None, :] * sz[:, :, None]) / V * 2 - 1     # (B,3,out)
    gz = coord[:, 0][:, :, None, None].expand(B, out, out, out)
    gy = coord[:, 1][:, None, :, None].expand(B, out, out, out)
    gx = coord[:, 2][:, None, None, :].expand(B, out, out, out)
    grid = torch.stack([gx, gy, gz], -1).to(feat.dtype)     # grid_sample order (W, H, D)
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="border",
                         align_corners=False)


class CAFusion(nn.Module):
    """Channel-attention fusion of local and (ROI-aligned) global features."""

    def __init__(self, c_local, c_global, r=4):
        super().__init__()
        self.proj = nn.Conv3d(c_local + c_global, c_local, 1)
        hid = max(4, c_local // r)
        self.mlp = nn.Sequential(nn.Linear(c_local, hid), nn.ReLU(inplace=True),
                                 nn.Linear(hid, c_local))

    def forward(self, loc, glob):
        f = self.proj(torch.cat([loc, glob.to(loc.dtype)], 1))
        w = torch.sigmoid(self.mlp(f.mean((2, 3, 4))) + self.mlp(f.amax((2, 3, 4))))
        return loc + f * w[:, :, None, None, None]


class TransformerRefine(nn.Module):
    def __init__(self, c, n_tokens, layers, heads):
        super().__init__()
        self.proj = nn.Linear(c, c)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, c))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(c, heads, 4 * c, dropout=0.1, batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        B, C, D, H, W = x.shape
        t = self.proj(x.flatten(2).transpose(1, 2)) + self.pos
        return self.tf(t).transpose(1, 2).reshape(B, C, D, H, W)


class GMMAS(nn.Module):
    def __init__(self, tasks, crop, base=16, layers=4, heads=8, V=128):
        super().__init__()
        chs = [base * m for m in (1, 2, 4, 8, 16)]
        self.chs, self.crop, self.V, self.tasks = chs, crop, V, list(tasks)
        self.enc = nn.ModuleList([ModalityEncoder(chs) for _ in range(4)])
        self.refine = TransformerRefine(chs[4], (crop // 16) ** 3, layers, heads)
        gch = (base, base * 2, base * 4, base * 8)
        self.glob = GlobalUNet(gch)
        self.fuse_b = CAFusion(chs[4], gch[3])
        self.up3, self.fuse3 = Up(chs[4], chs[3], chs[3]), CAFusion(chs[3], gch[2])
        self.up2, self.fuse2 = Up(chs[3], chs[2], chs[2]), CAFusion(chs[2], gch[1])
        self.up1 = Up(chs[2], chs[1], chs[1])
        self.up0 = Up(chs[1], chs[0], chs[0])
        self.seg_head = nn.Conv3d(chs[0], 1, 1)
        self.cls_mlp = nn.Sequential(nn.Linear(2 * chs[4], 256), nn.ReLU(inplace=True),
                                     nn.Dropout(0.3), nn.Linear(256, 128),
                                     nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.heads = nn.ModuleDict({t: nn.Linear(128, 2) for t in tasks})
        self.cls_dim = 2 * chs[4]

    # global branch is computed once per volume and reused for every crop/window
    def global_forward(self, xg):
        return self.glob(xg)

    def classify(self, feat):
        h = self.cls_mlp(feat)
        return {t: self.heads[t](h) for t in self.tasks}

    def forward(self, xc, delta, gout, roi, need_seg=True, feat_mask=None):
        B = xc.shape[0]
        present = [m for m in range(4) if bool(delta[:, m].any())]
        per_mod = {m: self.enc[m](xc[:, m:m + 1]) for m in present}
        w = delta.to(xc.dtype)
        den = w.sum(1).clamp(min=1.0).view(B, 1, 1, 1, 1)
        avg = []                                      # "Average layer" at each level
        for lev in range(5):
            acc = 0
            for m in present:
                acc = acc + per_mod[m][lev] * w[:, m].view(B, 1, 1, 1, 1)
            avg.append(acc / den)
        mod_pool = torch.stack([per_mod[m][4].mean((2, 3, 4)) if m in per_mod else
                                torch.zeros(B, self.chs[4], device=xc.device, dtype=avg[4].dtype)
                                for m in range(4)], 1)          # (B, 4, C) for SimSiam
        enc_out = avg[4]
        ref = self.refine(enc_out)
        s4 = enc_out.shape[-1]
        fused = self.fuse_b(ref, roi_align(gout["bott"], roi, s4, self.V))
        feat = torch.cat([fused.mean((2, 3, 4)), enc_out.mean((2, 3, 4))], 1)
        if feat_mask is not None:                     # complementary channel dropout
            feat = feat * feat_mask
        out = {"logits": self.classify(feat), "feat": feat, "mod_pool": mod_pool}
        if need_seg:
            d3 = self.fuse3(self.up3(fused, avg[3]), roi_align(gout["dec_q"], roi, s4 * 2, self.V))
            d2 = self.fuse2(self.up2(d3, avg[2]), roi_align(gout["dec_h"], roi, s4 * 4, self.V))
            d1 = self.up1(d2, avg[1])
            d0 = self.up0(d1, avg[0])
            out["seg"] = self.seg_head(d0)
        return out

    def mc_dropout(self, on):
        for m in self.cls_mlp:
            if isinstance(m, nn.Dropout):
                m.train(on)


class SimSiamHead(nn.Module):
    """3-layer projector + 2-layer predictor (Fig. 5); LayerNorm for batch 2."""

    def __init__(self, c, dim=256, pred=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(c, dim), nn.LayerNorm(dim), nn.ReLU(inplace=True),
                                  nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(inplace=True),
                                  nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.pred = nn.Sequential(nn.Linear(dim, pred), nn.LayerNorm(pred), nn.ReLU(inplace=True),
                                  nn.Linear(pred, dim))


class UncertaintyLoss(nn.Module):
    """Eq. (3)–(4): L = 1/(2σ_seg²)L_seg + 1/(2σ_cls²)L_cls + log(σ_seg σ_cls),
    L_cls = Σ_t 1/(2σ_t²) L_t + log Π σ_t.

    v2: σ = σ_min + softplus(ρ), initialised at σ0 = 2.0 and bounded below by
    σ_min = 0.5. v1 let σ run to ~0.01: as the training CE approaches 0, the
    log σ terms make the nested L_cls negative, which drives σ_cls → 0 and
    multiplied every classification loss by ~4·10^4 while segmentation was
    weighted 0.44 (loss 1e5, WT Dice 0.55). The paper's Fig. 3a shows the
    uncertainty values starting at 2.0 and staying ≈ 0.9–1.6 over training,
    i.e. bounded weights; σ0 / σ_min reproduce that behaviour.
    Largest possible effective weight on a task CE: (1/(2·σ_min²))² = 4."""

    def __init__(self, tasks, sigma0=2.0, sigma_min=0.5):
        super().__init__()
        self.smin = sigma_min
        r0 = math.log(math.expm1(sigma0 - sigma_min))
        self.r_seg = nn.Parameter(torch.tensor(r0))
        self.r_cls = nn.Parameter(torch.tensor(r0))
        self.r_t = nn.ParameterDict({t: nn.Parameter(torch.tensor(r0)) for t in tasks})

    def sig(self, r):
        return self.smin + F.softplus(r.float())

    @torch.no_grad()
    def _s(self, r):
        return round(float(self.sig(r.detach())), 3)

    def forward(self, l_seg, l_tasks):
        s_seg = self.sig(self.r_seg)
        total = 0.5 / s_seg ** 2 * l_seg + torch.log(s_seg)
        l_cls, any_t = 0.0, False
        for t, l in l_tasks.items():
            if l is None:
                continue
            s = self.sig(self.r_t[t])
            l_cls = l_cls + 0.5 / s ** 2 * l + torch.log(s)
            any_t = True
        if any_t:
            s_cls = self.sig(self.r_cls)
            total = total + 0.5 / s_cls ** 2 * l_cls + torch.log(s_cls)
        return total

    def sigmas(self):
        return {"seg": self._s(self.r_seg), "cls": self._s(self.r_cls),
                **{t: self._s(v) for t, v in self.r_t.items()}}


# ═════════════════════════════════════════════════════════════════════════════
# C. LOSSES
# ═════════════════════════════════════════════════════════════════════════════
def dice_bce(logits, target):
    logits, target = logits.float(), target.float()
    p = torch.sigmoid(logits)
    dims = tuple(range(1, p.ndim))
    dice = 1 - (2 * (p * target).sum(dims) + 1) / (p.sum(dims) + target.sum(dims) + 1)
    return dice.mean() + F.binary_cross_entropy_with_logits(logits, target)


def masked_ce(logits, y):
    m = y >= 0
    if not bool(m.any()):
        return None
    return F.cross_entropy(logits[m].float(), y[m])


def soft_ce(logits, q, mask):
    if not bool(mask.any()):
        return None
    lp = F.log_softmax(logits[mask].float(), 1)
    return -(q[mask] * lp).sum(1).mean()


def simsiam_loss(head, f1, f2):
    """Eq. (5) with stop-gradient (SimSiam)."""
    z1, z2 = head.proj(f1.float()), head.proj(f2.float())
    p1, p2 = head.pred(z1), head.pred(z2)
    return -0.5 * (F.cosine_similarity(p1, z2.detach(), dim=1).mean()
                   + F.cosine_similarity(p2, z1.detach(), dim=1).mean())


# ═════════════════════════════════════════════════════════════════════════════
# D. BATCHES AND AUGMENTATION (on the GPU)
# ═════════════════════════════════════════════════════════════════════════════
class Batcher:
    def __init__(self, cache, crop):
        self.c, self.crop, self.V = cache, crop, cache.V

    def volumes(self, idx):
        x = torch.stack([torch.from_numpy(self.c.x[i]) for i in idx]).to(DEV).float()
        s = torch.stack([torch.from_numpy(self.c.seg[i]) for i in idx]).to(DEV).float()[:, None]
        return x, s

    def train_batch(self, idx, jitter=8, scale=(0.9, 1.1), flip=True, mod_drop=None):
        """Weak view: flips, tumour-protect crop with jitter, resize.
        mod_drop (default --train-mod-drop): probability that a sample is shown
        with a random incomplete sequence subset (0 = paper protocol)."""
        x, s = self.volumes(idx)
        p_drop = args.train_mod_drop if mod_drop is None else mod_drop
        delta = torch.ones(len(idx), 4, device=DEV)
        if p_drop > 0:
            for b in range(len(idx)):
                if np.random.rand() < p_drop:
                    delta[b] = torch.tensor(ALL_COMBOS[np.random.randint(len(ALL_COMBOS) - 1)],
                                            device=DEV, dtype=torch.float32)
            x = x * delta.view(-1, 4, 1, 1, 1)
        B, V, c = len(idx), self.V, self.crop
        cents = np.stack([self.c.cent[i] for i in idx]).astype(float)
        if flip:
            for b in range(B):
                for ax in range(3):
                    if np.random.rand() < 0.5:
                        x[b] = torch.flip(x[b], [ax + 1])
                        s[b] = torch.flip(s[b], [ax + 1])
                        cents[b, ax] = V - 1 - cents[b, ax]
        xg = F.avg_pool3d(x, 2)
        sg = (F.avg_pool3d(s, 2) > 0.5).float()
        xc, sc, roi = [], [], []
        for b in range(B):
            size = int(round(c * np.random.uniform(*scale))) if scale else c
            size = min(max(size, 16), V)
            ctr = cents[b] + np.random.uniform(-jitter, jitter, 3)
            st = np.clip(np.round(ctr - size / 2), 0, V - size).astype(int)
            sl = (slice(None),) + tuple(slice(int(a), int(a) + size) for a in st)
            xb, sb = x[b][sl], s[b][sl]
            if size != c:
                xb = F.interpolate(xb[None], size=(c, c, c), mode="trilinear",
                                   align_corners=False)[0]
                sb = (F.interpolate(sb[None], size=(c, c, c), mode="trilinear",
                                    align_corners=False)[0] > 0.5).float()
            xc.append(xb)
            sc.append(sb)
            roi.append(list(st) + [size])
        return {"xc": torch.stack(xc), "sc": torch.stack(sc), "xg": xg, "sg": sg,
                "roi": torch.tensor(roi, device=DEV, dtype=torch.float32),
                "delta": delta}


def strong_aug(xc):
    """Brightness/contrast jitter within the brain, Gaussian blur, CutMix.
    Returns augmented crop, the CutMix partner index and the mixed fraction."""
    B = xc.shape[0]
    x = xc.clone()
    brain = (x.abs().sum(1, keepdim=True) > 0).float()
    a = torch.empty(B, 4, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    b = torch.empty(B, 4, 1, 1, 1, device=x.device).uniform_(-0.25, 0.25)
    x = (x * a + b) * brain + x * (1 - brain)
    if np.random.rand() < 0.5:
        sigma = np.random.uniform(0.1, 1.0)
        k = torch.arange(-2, 3, device=x.device, dtype=x.dtype)
        g = torch.exp(-k ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        C = x.shape[1]
        for dim in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[2 + dim] = 5
            pad = [0, 0, 0, 0, 0, 0]
            pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = 2
            x = F.conv3d(F.pad(x, pad, mode="replicate"), g.view(*shape).repeat(C, 1, 1, 1, 1),
                         groups=C)
    perm = torch.arange(B, device=x.device)
    lam = torch.zeros(B, device=x.device)
    if B > 1 and np.random.rand() < 0.5:
        perm = torch.roll(perm, 1)
        c = x.shape[-1]
        f = np.random.uniform(0.3, 0.6, 3)
        sz = [max(2, int(c * v)) for v in f]
        st = [np.random.randint(0, c - s + 1) for s in sz]
        sl = (slice(None), slice(None)) + tuple(slice(s0, s0 + s1) for s0, s1 in zip(st, sz))
        x2 = x.clone()
        x2[sl] = x[perm][sl]
        x = x2
        lam[:] = float(np.prod(sz)) / c ** 3
    return x, perm, lam


# ═════════════════════════════════════════════════════════════════════════════
# E. PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
def apply_combo(x, combo):
    d = torch.tensor([combo], dtype=torch.float32, device=DEV)
    return x * d.view(1, 4, 1, 1, 1), d


@torch.no_grad()
def centred_forward(model, xm, d, crop):
    """Tumour-centred crop at inference: (1) centre on the global branch's coarse
    mask (brain centre if empty); (2) run the main branch with segmentation and
    re-centre on its full-resolution tumour prediction if that moves the crop.
    Returns the classification output, the global output and the crop start."""
    V = xm.shape[-1]
    with torch.autocast("cuda", enabled=AMP):
        g = model.global_forward(F.avg_pool3d(xm, 2))
    m = torch.sigmoid(g["seg"].float())[0, 0] > 0.5
    if not bool(m.any()):
        m = F.avg_pool3d(xm.abs().sum(1, keepdim=True), 2)[0, 0] > 0
    idx = torch.nonzero(m).float()
    ctr = (idx.mean(0) + 0.5) * 2 - 0.5 if len(idx) else torch.full((3,), V / 2, device=DEV)
    st = torch.clamp(torch.round(ctr - crop / 2), 0, V - crop).long().tolist()

    def run(st_, need_seg):
        sl = (slice(None), slice(None)) + tuple(slice(a, a + crop) for a in st_)
        roi = torch.tensor([st_ + [crop]], device=DEV, dtype=torch.float32)
        with torch.autocast("cuda", enabled=AMP):
            return model(xm[sl], d, g, roi, need_seg=need_seg)
    out = run(st, True)
    pm = torch.sigmoid(out["seg"].float())[0, 0] >= 0.5
    if bool(pm.any()):
        c2 = torch.nonzero(pm).float().mean(0) + torch.tensor(st, device=DEV, dtype=torch.float32)
        st2 = torch.clamp(torch.round(c2 - crop / 2), 0, V - crop).long().tolist()
        if max(abs(a - b) for a, b in zip(st, st2)) > 2:
            st = st2
            out = run(st, False)
    return out, g, st


@torch.no_grad()
def predict_case(model, x, combo, crop, seg_mode=False):
    """x: (1,4,V,V,V) on DEV. Returns class probabilities, (optionally) the
    whole-volume tumour probability map, and the crop start used."""
    V = x.shape[-1]
    xm, d = apply_combo(x, combo)
    out, g, st = centred_forward(model, xm, d, crop)
    probs = {t: float(F.softmax(out["logits"][t].float(), 1)[0, 1]) for t in out["logits"]}
    if not seg_mode:
        return probs, None, st
    acc = torch.zeros((V, V, V), device=DEV)
    cnt = torch.zeros((V, V, V), device=DEV)
    starts = sorted({0, V - crop, *range(0, V - crop + 1, crop // 2)})
    for a in starts:
        for b_ in starts:
            for c_ in starts:
                sl = (slice(None), slice(None), slice(a, a + crop), slice(b_, b_ + crop),
                      slice(c_, c_ + crop))
                roi = torch.tensor([[a, b_, c_, crop]], device=DEV, dtype=torch.float32)
                with torch.autocast("cuda", enabled=AMP):
                    o = model(xm[sl], d, g, roi, need_seg=True)
                acc[sl[2:]] += torch.sigmoid(o["seg"].float())[0, 0]
                cnt[sl[2:]] += 1
    return probs, (acc / cnt.clamp(min=1)).cpu().numpy(), st


def voxel_filter(mask, min_vox):
    """Tumour voxel filter: keep connected components of >= min_vox voxels
    (multifocal tumours survive, small false positives are removed)."""
    from scipy.ndimage import label
    lab, n = label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = np.zeros_like(sizes, bool)
    keep[1:] = sizes[1:] >= min_vox
    if not keep[1:].any():
        keep[1 + int(np.argmax(sizes[1:]))] = True
    return keep[lab]


def dice_np(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


@torch.no_grad()
def predict_set(model, getter, n, combos, crop, seg_combos=()):
    """getter(i) -> (x numpy float16/32 (4,V,V,V), seg uint8)."""
    model.eval()
    probs = {c: {t: np.full(n, np.nan) for t in model.tasks} for c in combos}
    dice = {c: (np.full(n, np.nan), np.full(n, np.nan)) for c in seg_combos}
    hit = {c: np.full(n, np.nan) for c in combos}
    for i in range(n):
        xn, sn = getter(i)
        x = torch.from_numpy(np.asarray(xn, dtype=np.float32))[None].to(DEV)
        gidx = np.argwhere(np.asarray(sn) > 0)
        for c in combos:
            want_seg = c in dice
            pr, pmap, st = predict_case(model, x, ALL_COMBOS[COMBO_KEYS.index(c)], crop, want_seg)
            if len(gidx):   # fraction of GT tumour voxels inside the classification crop
                lo_, hi_ = np.asarray(st), np.asarray(st) + crop
                hit[c][i] = float(((gidx >= lo_) & (gidx < hi_)).all(1).mean())
            for t, v in pr.items():
                probs[c][t][i] = v
            if want_seg:
                gt = sn > 0
                pm = pmap >= 0.5
                dice[c][0][i] = dice_np(pm, gt)
                dice[c][1][i] = dice_np(voxel_filter(pm, args.filter_min_vox), gt)
        if (i + 1) % 25 == 0:
            log(f"    predicted {i + 1}/{n}")
    predict_set.last_hit = hit
    return probs, dice


# ═════════════════════════════════════════════════════════════════════════════
# F. METRICS
# ═════════════════════════════════════════════════════════════════════════════
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def boot_auc(y, p, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(auc(y[i], p[i]))
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else \
        (float("nan"), float("nan"))


def youden(y, p):
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 0, 1))


def thr_metrics(y, p, thr):
    pr = (p >= thr).astype(int)
    tp, tn = int(((pr == 1) & (y == 1)).sum()), int(((pr == 0) & (y == 0)).sum())
    fp, fn = int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    return {"acc": (tp + tn) / max(len(y), 1), "bacc": (sens + spec) / 2, "sens": sens,
            "spec": spec, "ppv": ppv, "npv": npv,
            "f1": 2 * ppv * sens / max(ppv + sens, 1e-12)}


# ═════════════════════════════════════════════════════════════════════════════
# G. TRAINING
# ═════════════════════════════════════════════════════════════════════════════
class Ctx:
    """Everything the stages share."""


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=AMP)


def save(path, **kw):
    tmp = path + ".tmp"
    torch.save(kw, tmp)
    os.replace(tmp, path)


LOSS_VERSION = 2   # v2 = bounded uncertainty weights; v1 checkpoints are refused


def load_state():
    p = os.path.join(args.out, "state.json")
    return json.load(open(p)) if os.path.exists(p) else {"done": [], "best": {}}


def save_state(st):
    json.dump(st, open(os.path.join(args.out, "state.json"), "w"), indent=1)


def time_up():
    return (time.time() - T0) / 3600 > args.time_limit_h


def labels_tensor(ctx, idx, y_dict):
    return torch.tensor(np.stack([y_dict[t][idx] for t in ctx.tasks], 1), device=DEV,
                        dtype=torch.long)


def sup_loss(ctx, out, batch, ylab):
    l_seg = dice_bce(out["seg"], batch["sc"]) + 0.5 * dice_bce(out["gseg"], batch["sg"])
    l_t = {t: masked_ce(out["logits"][t], ylab[:, k]) for k, t in enumerate(ctx.tasks)}
    parts = getattr(ctx, "parts", None)
    if parts is not None:
        parts.setdefault("seg", []).append(float(l_seg.detach()))
        for t, l in l_t.items():
            if l is not None:
                parts.setdefault(t, []).append(float(l.detach()))
    return ctx.uw(l_seg, l_t)


def forward_train(model, batch, feat_mask=None, need_seg=True):
    g = model.global_forward(batch["xg"])
    out = model(batch["xc"], batch["delta"], g, batch["roi"], need_seg=need_seg,
                feat_mask=feat_mask)
    out["gseg"] = g["seg"]
    return out


@torch.no_grad()
def validate(ctx, model, combos):
    probs, _ = predict_set(model, lambda i: (ctx.cache.x[ctx.val[i]], ctx.cache.seg[ctx.val[i]]),
                           len(ctx.val), combos, args.crop)
    scores = []
    for c in combos:
        for t in ctx.tasks:
            y = ctx.y[t][ctx.val]
            m = y >= 0
            if m.sum() >= 5 and len(np.unique(y[m])) == 2:
                scores.append(auc(y[m], probs[c][t][m]))
    return float(np.nanmean(scores)) if scores else float("nan"), probs


def run_stage(ctx, stage, epochs, step_fn, select_combos, extra_modules=()):
    """Generic resumable stage loop: SGD + poly decay, AMP, best-by-validation."""
    st = load_state()
    if stage in st["done"]:
        log(f"[{stage}] already done — loading its best checkpoint")
        load_best(ctx, stage)
        return
    model = ctx.model
    params = list(model.parameters()) + list(ctx.uw.parameters())
    for m in extra_modules:
        params += list(m.parameters())
    opt = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, nesterov=True,
                          weight_decay=3e-5)
    scaler = make_scaler()
    iters = max(1, len(ctx.train_pool) // args.batch)
    total = epochs * iters
    ep0, best = 0, -1.0
    last = os.path.join(args.out, f"{stage}_last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"])
        ctx.uw.load_state_dict(ck["uw"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        for m, sd in zip(extra_modules, ck.get("extra", [])):
            m.load_state_dict(sd)
        if ck.get("ema") is not None and getattr(ctx, "ema", None) is not None:
            ctx.ema.load_state_dict(ck["ema"])
        ep0, best = ck["epoch"] + 1, ck["best"]
        log(f"[{stage}] resumed at epoch {ep0}/{epochs} (best {best:.4f})")
    log(f"[{stage}] {epochs} epochs × {iters} iterations, train pool {len(ctx.train_pool)}")
    for ep in range(ep0, epochs):
        model.train()
        perm = np.random.permutation(ctx.train_pool)
        run, n = 0.0, 0
        ctx.parts = {}
        for it in range(iters):
            g_it = ep * iters + it
            for pg in opt.param_groups:
                pg["lr"] = args.lr * (1 - g_it / total) ** 0.9
            idx = perm[it * args.batch:(it + 1) * args.batch]
            with torch.autocast("cuda", enabled=AMP):
                loss = step_fn(idx)
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 12.0)
            scaler.step(opt)
            scaler.update()
            if getattr(ctx, "ema", None) is not None and stage == "ssl2":
                with torch.no_grad():
                    for pe, pm in zip(ctx.ema.parameters(), model.parameters()):
                        pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
                    for be, bm in zip(ctx.ema.buffers(), model.buffers()):
                        be.copy_(bm)
            run += float(loss.detach())
            n += 1
        msg = f"[{stage}] epoch {ep + 1}/{epochs} loss {run / max(n, 1):.4f}"
        msg += "  (" + " ".join(f"{k} {np.mean(v):.3f}" for k, v in ctx.parts.items()) + ")"
        if run / max(n, 1) > 50:
            msg += "  [WARN] loss scale implies collapsed weighting — check σ"
        if (ep + 1) % args.val_every == 0 or ep + 1 == epochs:
            score, _ = validate(ctx, model, select_combos)
            msg += f"  val AUC ({'ALL4' if select_combos == ['1111'] else 'Mean15'}) {score:.4f}"
            if score == score and score > best:
                best = score
                save(os.path.join(args.out, f"{stage}_best.pt"), model=model.state_dict(),
                     uw=ctx.uw.state_dict(), epoch=ep, score=score)
                msg += "  ← best"
            msg += f"  σ {ctx.uw.sigmas()}"
        log(msg)
        save(last, model=model.state_dict(), uw=ctx.uw.state_dict(), opt=opt.state_dict(),
             scaler=scaler.state_dict(), epoch=ep, best=best,
             extra=[m.state_dict() for m in extra_modules],
             ema=ctx.ema.state_dict() if getattr(ctx, "ema", None) is not None else None)
        if time_up() and ep + 1 < epochs:
            log(f"[{stage}] time limit reached after epoch {ep + 1}. Commit this version, "
                f"attach its output and rerun with --resume-from <that folder>.")
            sys.exit(0)
    if not os.path.exists(os.path.join(args.out, f"{stage}_best.pt")):
        save(os.path.join(args.out, f"{stage}_best.pt"), model=model.state_dict(),
             uw=ctx.uw.state_dict(), epoch=epochs - 1, score=best)
    st = load_state()
    st["done"].append(stage)
    st["best"][stage] = best
    save_state(st)
    load_best(ctx, stage)
    log(f"[{stage}] done — best validation {best:.4f}")


def load_best(ctx, stage):
    ck = torch.load(os.path.join(args.out, f"{stage}_best.pt"), map_location=DEV,
                    weights_only=False)
    ctx.model.load_state_dict(ck["model"])
    ctx.uw.load_state_dict(ck["uw"])


# ── stage: supervised (base GMMAS with global feature fusion) ────────────────
def stage_sup(ctx):
    def step(idx):
        b = ctx.batcher.train_batch(idx)
        out = forward_train(ctx.model, b)
        return sup_loss(ctx, out, b, labels_tensor(ctx, idx, ctx.y_aug))
    run_stage(ctx, "sup", args.epochs_sup, step, ["1111"])


# ── stage: SSL 1 — dual-threshold pseudo-labels + self-training ──────────────
@torch.no_grad()
def make_pseudo_labels(ctx):
    path = os.path.join(args.out, "pseudo_labels.json")
    if os.path.exists(path):
        pl = json.load(open(path))
        log(f"[ssl1] pseudo-labels loaded ({sum(len(v) for v in pl.values())})")
        return pl
    model = ctx.model
    model.eval()
    pool = [i for i in ctx.train_pool if any(ctx.y[t][i] < 0 for t in ctx.tasks)]
    feats = {}
    for i in pool:
        x = torch.from_numpy(ctx.cache.x[i].astype(np.float32))[None].to(DEV)
        xm, d = apply_combo(x, (1, 1, 1, 1))
        out, _, _ = centred_forward(model, xm, d, args.crop)
        feats[i] = out["feat"].float()
    model.mc_dropout(True)
    pl = {}
    for t in ctx.tasks:
        unl = [i for i in pool if ctx.y[t][i] < 0]
        if not unl:
            pl[t] = {}
            continue
        mc = torch.stack([torch.cat([F.softmax(model.classify(feats[i])[t].float(), 1)
                                     for i in unl]) for _ in range(args.mc_passes)])  # (M,N,2)
        p_mean, u = mc.mean(0), mc[:, :, 1].std(0)          # Eq. (1): epistemic uncertainty
        lab = ctx.y[t][ctx.train_lab]
        lab = lab[lab >= 0]
        prior = torch.tensor(np.bincount(lab, minlength=2) / max(len(lab), 1),
                             device=DEV, dtype=torch.float32).clamp(min=1e-3)
        p_al = p_mean * prior / p_mean.mean(0).clamp(min=1e-6)      # distribution alignment
        p_al = p_al / p_al.sum(1, keepdim=True)
        conf, cls = p_al.max(1)
        ok = (conf >= args.tau_c) & (u <= args.tau_u)
        pl[t] = {str(unl[k]): int(cls[k]) for k in range(len(unl)) if bool(ok[k])}
        log(f"[ssl1] {t}: {len(unl)} unlabelled → {len(pl[t])} pseudo-labels "
            f"(τc ≥ {args.tau_c}, τu ≤ {args.tau_u})")
    model.mc_dropout(False)
    json.dump(pl, open(path, "w"))
    return pl


def stage_ssl1(ctx):
    if "ssl1" in load_state()["done"]:
        log("[ssl1] already done — skipped")
        load_best(ctx, "ssl1")
        apply_pseudo(ctx, json.load(open(os.path.join(args.out, "pseudo_labels.json"))))
        return
    pl = make_pseudo_labels(ctx)
    apply_pseudo(ctx, pl)

    def step(idx):
        b = ctx.batcher.train_batch(idx)
        out = forward_train(ctx.model, b)
        return sup_loss(ctx, out, b, labels_tensor(ctx, idx, ctx.y_aug))
    run_stage(ctx, "ssl1", args.epochs_ssl1, step, ["1111"])


def apply_pseudo(ctx, pl):
    for t in ctx.tasks:
        for k, v in pl.get(t, {}).items():
            if ctx.y_aug[t][int(k)] < 0:
                ctx.y_aug[t][int(k)] = v


# ── stage: SSL 2 — weak-to-strong consistency with an EMA teacher ────────────
def stage_ssl2(ctx):
    ctx.ema = copy.deepcopy(ctx.model)
    for p in ctx.ema.parameters():
        p.requires_grad_(False)
    T = len(ctx.tasks)

    def step(idx):
        model, b = ctx.model, ctx.batcher.train_batch(idx)
        out = forward_train(model, b)                              # supervised on weak view
        loss = sup_loss(ctx, out, b, labels_tensor(ctx, idx, ctx.y_aug))
        y_orig = labels_tensor(ctx, idx, ctx.y)
        if not bool((y_orig < 0).any()):
            return loss
        with torch.no_grad():
            ctx.ema.eval()
            gt = ctx.ema.global_forward(b["xg"])
            pw = ctx.ema(b["xc"], b["delta"], gt, b["roi"], need_seg=False)["logits"]
            pw = {t: F.softmax(pw[t].float(), 1) for t in ctx.tasks}
        g = model.global_forward(b["xg"])
        mask = (torch.rand(len(idx), model.cls_dim, device=DEV) < 0.5).float()
        cons, nterm = 0.0, 0
        for view_mask in (mask * 2, (1 - mask) * 2):              # complementary dropout
            xs, perm, lam = strong_aug(b["xc"])                    # CutMix partner = perm
            o = model(xs, b["delta"], g, b["roi"], need_seg=False, feat_mask=view_mask)
            for k, t in enumerate(ctx.tasks):
                own, other = pw[t], pw[t][perm]
                # hard teacher labels, mixed by the CutMix volume fraction
                q = (1 - lam[:, None]) * F.one_hot(own.argmax(1), 2).float() \
                    + lam[:, None] * F.one_hot(other.argmax(1), 2).float()
                conf_ok = (own.max(1).values >= args.tau_c) & \
                          ((lam == 0) | (other.max(1).values >= args.tau_c))
                m = (y_orig[:, k] < 0) & conf_ok          # only where the label is missing
                l = soft_ce(o["logits"][t], q, m)
                if l is not None:
                    cons = cons + l
                    nterm += 1
        return loss + args.lambda_u * cons / nterm if nterm else loss
    run_stage(ctx, "ssl2", args.epochs_ssl2, step, ["1111"])
    ctx.ema = None


# ── stage: adaptation module (SimSiam on complementary sequence groups) ──────
def stage_adapt(ctx):
    head = SimSiamHead(ctx.model.chs[4]).to(DEV)

    def step(idx):
        model, b = ctx.model, ctx.batcher.train_batch(idx, mod_drop=0.0)
        out = forward_train(model, b)
        loss = sup_loss(ctx, out, b, labels_tensor(ctx, idx, ctx.y_aug))
        k = np.random.randint(1, 4)                 # random complementary split
        grp = np.zeros(4)
        grp[np.random.choice(4, k, replace=False)] = 1
        wa = torch.tensor(grp, device=DEV, dtype=torch.float32)
        mp = out["mod_pool"]                        # per-sequence pooled encoder output
        fa = (mp * wa.view(1, 4, 1)).sum(1) / wa.sum()
        fb = (mp * (1 - wa).view(1, 4, 1)).sum(1) / (1 - wa).sum()
        return loss + args.lambda_simsiam * simsiam_loss(head, fa, fb)
    run_stage(ctx, "adapt", args.epochs_adapt, step, COMBO_KEYS, extra_modules=(head,))


# ═════════════════════════════════════════════════════════════════════════════
# H. EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
def evaluate(ctx):
    arms = [a.strip() for a in args.eval_arms.split(",") if a.strip()]
    names = {"sup": "gmmas_base", "ssl1": "gmmas_ssl1", "ssl2": "gmmas_ssl",
             "adapt": "gmmas_full"}
    seg_combos = {"all": COMBO_KEYS, "1111": ["1111"], "none": []}[args.seg_eval]
    sets = [("lock", ctx.lock, lambda i: (ctx.cache.x[ctx.lock[i]], ctx.cache.seg[ctx.lock[i]]),
             {t: ctx.y[t][ctx.lock] for t in ctx.tasks}, [ctx.ids[i] for i in ctx.lock])]
    if args.external_dir:
        ext = load_external(ctx)
        if ext:
            sets.append(ext)
    rows, seg_rows, loc_rows = [], [], []
    for arm in arms:
        p = os.path.join(args.out, f"{arm}_best.pt")
        if not os.path.exists(p):
            log(f"[eval] {p} missing — {arm} skipped")
            continue
        load_best(ctx, arm)
        name = names.get(arm, arm)
        log(f"[eval] {name}: validation predictions (thresholds)")
        _, vprobs = validate(ctx, ctx.model, COMBO_KEYS)
        for set_name, idx, getter, ys, pids in sets:
            log(f"[eval] {name} on {set_name} (n={len(idx)}), 15 subsets")
            probs, dice = predict_set(ctx.model, getter, len(idx), COMBO_KEYS, args.crop,
                                      seg_combos)
            hit = predict_set.last_hit
            for c in COMBO_KEYS:
                h = hit[c][np.isfinite(hit[c])]
                loc_rows.append({"arm": name, "set": set_name, "combo": c, "mods": MODS_LABEL[c],
                                 "tumour_in_crop_mean": float(h.mean()) if len(h) else np.nan,
                                 "frac_cases_ge90": float((h >= 0.9).mean()) if len(h) else np.nan})
            pd.DataFrame(loc_rows).to_csv(os.path.join(args.out, "gmmas_localisation.csv"),
                                          index=False)
            long = []
            for c in COMBO_KEYS:
                for t in ctx.tasks:
                    yv = ctx.y[t][ctx.val]
                    mv = yv >= 0
                    thr = youden(yv[mv], vprobs[c][t][mv]) if mv.sum() >= 5 else 0.5
                    y = ys[t]
                    m = y >= 0
                    pp = probs[c][t][m]
                    a = auc(y[m], pp)
                    lo, hi = boot_auc(y[m], pp, args.n_boot, args.seed)
                    rows.append({"arm": name, "set": set_name, "task": t, "combo": c,
                                 "mods": MODS_LABEL[c], "n": int(m.sum()),
                                 "n_pos": int((y[m] == 1).sum()), "thr": thr,
                                 "val_auc": auc(yv[mv], vprobs[c][t][mv]), "auc": a,
                                 "auc_lo": lo, "auc_hi": hi,
                                 **thr_metrics(y[m], pp, thr)})
                    long += [{"pid": pids[j], "combo": c, "task": t, "y": int(ys[t][j]),
                              "prob": probs[c][t][j]} for j in range(len(idx))]
                if c in dice:
                    d, df_ = dice[c]
                    seg_rows.append({"arm": name, "set": set_name, "combo": c,
                                     "mods": MODS_LABEL[c], "n": int(np.isfinite(d).sum()),
                                     "wt_dice_mean": float(np.nanmean(d)),
                                     "wt_dice_median": float(np.nanmedian(d)),
                                     "wt_dice_filtered_mean": float(np.nanmean(df_))})
            pd.DataFrame(long).to_csv(os.path.join(args.out, f"gmmas_probs_{name}_{set_name}.csv"),
                                      index=False)
            res = pd.DataFrame(rows)
            res.to_csv(os.path.join(args.out, "gmmas_lock_all_subsets.csv"), index=False)
            if seg_rows:
                pd.DataFrame(seg_rows).to_csv(os.path.join(args.out, "gmmas_seg.csv"), index=False)
    if not rows:
        return
    res = pd.DataFrame(rows)
    for set_name in res.set.unique():
        r = res[res.set == set_name]
        print("\n" + "=" * 110)
        print(f"  GMMAS re-implementation — {set_name} AUC per subset")
        print("=" * 110)
        piv = r.pivot_table(index=["task", "combo"], columns="arm", values="auc")
        piv.index = [f"{t:<6}{MODS_LABEL[c]:<10}" for t, c in piv.index]
        print(piv.round(3).to_string())
        m15 = r.groupby(["task", "arm"]).auc.mean().unstack()
        print("\n  Mean over 15 subsets:\n" + m15.round(3).to_string())
    if loc_rows:
        lo = pd.DataFrame(loc_rows)
        print("\n  Localisation: mean fraction of GT tumour voxels inside the classification "
              "crop (1.0 = whole tumour seen)")
        print(lo.pivot_table(index=["set", "mods"], columns="arm",
                             values="tumour_in_crop_mean").round(3).to_string())
    if seg_rows:
        s = pd.DataFrame(seg_rows)
        print("\n  WT Dice (mean over patients) per subset:")
        print(s.pivot_table(index=["set", "mods"], columns="arm", values="wt_dice_mean")
              .round(3).to_string())
    if args.ours_csv and os.path.exists(args.ours_csv):
        side_by_side(res)


def side_by_side(res):
    o = pd.read_csv(args.ours_csv, dtype={"combo": str})
    o["combo"] = o.combo.str.zfill(4)
    o = o[o.arm == "deep"][["task", "combo", "lock_auc"]].rename(columns={"lock_auc": "ours_deep"})
    g = res[res.set == "lock"].pivot_table(index=["task", "combo"], columns="arm",
                                           values="auc").reset_index()
    m = g.merge(o, on=["task", "combo"], how="left")
    m["mods"] = m.combo.map(MODS_LABEL)
    m.to_csv(os.path.join(args.out, "gmmas_vs_ours.csv"), index=False)
    print("\n  Lock AUC: GMMAS arms vs our deep arm (same patients, same subsets)")
    print(m.round(3).to_string(index=False))
    print("\n  Mean over 15 subsets:")
    print(m.drop(columns=["combo", "mods"]).groupby("task").mean().round(3).to_string())


def load_external(ctx):
    d = args.external_dir
    lab = pd.read_csv(os.path.join(d, "labels.csv"), dtype={"patient_id": str})
    rows = []
    for _, r in lab.iterrows():
        try:
            rows.append((r.patient_id, case_path(d, r.patient_id), r))
        except FileNotFoundError:
            continue
    if not rows:
        log(f"[eval] no external cases found in {d}")
        return None
    ys = {}
    for t in ctx.tasks:
        col = ctx.task_cols[t] if ctx.task_cols[t] in lab else t
        ys[t] = np.array([int(r[col]) if col in r and pd.notna(r[col]) else -1
                          for _, _, r in rows])
    paths = [p for _, p, _ in rows]

    def getter(i):
        with np.load(paths[i]) as z:
            return z["x"], (z["seg"] > 0) if "seg" in z.files else np.zeros(z["x"].shape[1:], bool)
    log(f"[eval] external cohort {d}: {len(rows)} patients")
    return ("external", list(range(len(rows))), getter, ys, [p for p, _, _ in rows])


# ═════════════════════════════════════════════════════════════════════════════
# I. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def split_val(ctx):
    p = os.path.join(args.out, "val_ids.json")
    if os.path.exists(p):
        val_ids = set(json.load(open(p)))
    else:
        rng = np.random.default_rng(args.seed)
        strata = {}
        for i in ctx.dev:
            key = (int(ctx.site[i]),) + tuple(int(ctx.y[t][i]) for t in ("grade", "idh")
                                              if t in ctx.y)
            strata.setdefault(key, []).append(i)
        val_ids = set()
        for key, members in sorted(strata.items()):
            k = int(round(len(members) * args.val_frac))
            val_ids |= {ctx.ids[i] for i in rng.choice(members, k, replace=False)} if k else set()
        json.dump(sorted(val_ids), open(p, "w"))
    ctx.val = [i for i in ctx.dev if ctx.ids[i] in val_ids]
    ctx.train_lab = [i for i in ctx.dev if ctx.ids[i] not in val_ids]


def main():
    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if args.resume_from and os.path.abspath(args.resume_from) != os.path.abspath(args.out):
        for fn in os.listdir(args.resume_from):
            if fn.endswith((".pt", ".json")) and not os.path.exists(os.path.join(args.out, fn)):
                shutil.copy(os.path.join(args.resume_from, fn), os.path.join(args.out, fn))
        log(f"resumed files copied from {args.resume_from}")
    st0 = load_state()
    if st0.get("done") or any(f.endswith("_last.pt") for f in os.listdir(args.out)):
        if st0.get("loss_version") != LOSS_VERSION:
            sys.exit(f"[STOP] {args.out} holds checkpoints from gmmas_reimpl v1 (unbounded "
                     f"uncertainty weights — the run is invalid). Use a new --out folder and do "
                     f"not pass --resume-from with the v1 output.")
    else:
        st0["loss_version"] = LOSS_VERSION
        save_state(st0)
    ctx = Ctx()
    if args.selftest:
        coh = make_synthetic(os.path.join(args.out, "_synthetic"))
        args.external_dir = os.path.join(args.out, "_synthetic")
    else:
        coh = load_cohort()
    ctx.ids, ctx.tasks, ctx.site = coh["ids"], list(coh["tasks"]), coh["site"]
    ctx.task_cols = {t: coh["tasks"][t]["col"] for t in ctx.tasks}
    ctx.y = {t: coh["y"][t].copy() for t in ctx.tasks}
    lock_mask = np.array([p in coh["lock_ids"] for p in ctx.ids])
    ctx.dev = list(np.where(~lock_mask)[0])
    ctx.lock = list(np.where(lock_mask)[0])
    assert ctx.lock, "lock is empty — wrong --lock-json?"
    split_val(ctx)
    log(f"cohort {len(ctx.ids)}: dev-train {len(ctx.train_lab)}, val {len(ctx.val)}, "
        f"lock {len(ctx.lock)}; tasks {ctx.tasks}")
    for t in ctx.tasks:
        for nm, ix in (("train", ctx.train_lab), ("val", ctx.val), ("lock", ctx.lock)):
            v = ctx.y[t][ix]
            log(f"   {t:<6}{nm:<6} labelled {int((v >= 0).sum()):>4}  "
                f"pos {int((v == 1).sum()):>4}  missing {int((v < 0).sum()):>4}")
    paths = list(coh["paths"]) + [p for _, p in coh["extra"]]
    n_extra = len(coh["extra"])
    if n_extra:
        ctx.ids = ctx.ids + [pid for pid, _ in coh["extra"]]
        ctx.y = {t: np.concatenate([ctx.y[t], -np.ones(n_extra, int)]) for t in ctx.tasks}
        ctx.site = np.concatenate([ctx.site, -np.ones(n_extra, int)])
        log(f"   + {n_extra} extra unlabelled cases for SSL")
    ctx.train_pool = ctx.train_lab + list(range(len(coh["ids"]), len(coh["ids"]) + n_extra))
    assert not set(ctx.train_pool) & set(ctx.lock) and not set(ctx.val) & set(ctx.lock)
    log(f"caching {len(paths)} volumes in RAM (float16) ...")
    ctx.cache = VolumeCache(paths)
    ctx.y_aug = {t: ctx.y[t].copy() for t in ctx.tasks}
    ctx.batcher = Batcher(ctx.cache, args.crop)
    ctx.model = GMMAS(ctx.tasks, args.crop, args.base_ch, args.tf_layers, args.tf_heads,
                      V=ctx.cache.V).to(DEV)
    ctx.uw = UncertaintyLoss(ctx.tasks, args.sigma_init, args.sigma_min).to(DEV)
    ctx.ema = None
    n_par = sum(p.numel() for p in ctx.model.parameters()) / 1e6
    log(f"GMMAS: {n_par:.1f} M parameters, crop {args.crop}³, global "
        f"{ctx.cache.V // 2}³, AMP {AMP}, device {DEV}")

    if args.benchmark:
        benchmark(ctx)
        return
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    done = load_state()["done"]
    for s in ("sup", "ssl1", "ssl2", "adapt"):            # start from the latest finished
        if s in done and s not in stages:
            load_best(ctx, s)
    if "ssl1" in done:
        apply_pseudo(ctx, json.load(open(os.path.join(args.out, "pseudo_labels.json"))))
    for s in stages:
        if s == "sup":
            stage_sup(ctx)
        elif s == "ssl1":
            stage_ssl1(ctx)
        elif s == "ssl2":
            if "ssl2" in load_state()["done"]:
                load_best(ctx, "ssl2")
            else:
                stage_ssl2(ctx)
        elif s == "adapt":
            if "adapt" in load_state()["done"]:
                load_best(ctx, "adapt")
            else:
                stage_adapt(ctx)
        elif s == "eval":
            evaluate(ctx)
    log("finished")


def benchmark(ctx):
    model = ctx.model
    opt = torch.optim.SGD(list(model.parameters()) + list(ctx.uw.parameters()), lr=args.lr,
                          momentum=args.momentum)
    scaler = make_scaler()
    model.train()
    times = []
    for k in range(12):
        idx = np.random.choice(ctx.train_lab, args.batch, replace=False)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        with torch.autocast("cuda", enabled=AMP):
            b = ctx.batcher.train_batch(idx)
            loss = sup_loss(ctx, forward_train(model, b), b, labels_tensor(ctx, idx, ctx.y_aug))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        if k >= 2:
            times.append(time.time() - t)
    s_it = float(np.mean(times))
    iters = len(ctx.train_pool) // args.batch
    mem = torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0
    t0 = time.time()
    model.eval()
    i0 = ctx.val[0]
    x = torch.from_numpy(ctx.cache.x[i0].astype(np.float32))[None].to(DEV)
    predict_case(model, x, (1, 1, 1, 1), args.crop, seg_mode=False)
    t_cls = time.time() - t0
    t0 = time.time()
    predict_case(model, x, (1, 1, 1, 1), args.crop, seg_mode=True)
    t_seg = time.time() - t0
    log(f"[benchmark] {s_it:.2f} s/iteration (batch {args.batch}), peak GPU {mem:.1f} GB")
    for nm, ep, f in (("sup", args.epochs_sup, 1.0), ("ssl1", args.epochs_ssl1, 1.0),
                      ("ssl2", args.epochs_ssl2, 2.2), ("adapt", args.epochs_adapt, 1.05)):
        log(f"   {nm:<6} {ep:>4} epochs × {iters} it ≈ {ep * iters * s_it * f / 3600:5.1f} h")
    log(f"   inference: {t_cls:.2f} s/patient/subset (classification), {t_seg:.1f} s with "
        f"sliding-window segmentation → eval of one arm on the lock ≈ "
        f"{len(ctx.lock) * 15 * (t_cls + (t_seg if args.seg_eval == 'all' else 0)) / 3600:.1f} h")


if __name__ == "__main__":
    main()
