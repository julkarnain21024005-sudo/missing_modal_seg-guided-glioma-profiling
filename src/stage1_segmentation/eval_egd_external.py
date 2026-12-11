"""
═══════════════════════════════════════════════════════════════════════════════
MMTSeg → multi-task:  frozen backbone, three tap points, 15 modality subsets
═══════════════════════════════════════════════════════════════════════════════

Loads the 1000-epoch MMTSeg checkpoint, freezes it, and trains lightweight
classification heads for IDH / 1p19q / grade on EGD, tapping the backbone at
three depths:

    MFD  — distilled unimodal encoder features (skips 3,4,5 per modality).
           This is exactly where L_MFD is applied in Eq. (1).
    UFE  — Mamba-Transformer enhanced unimodal bottlenecks F'''_m, Eq. (2)-(3).
    CMF  — the delta-masked cross-modal fused representation F_fusion, Eq. (9).

WHY ALL THREE TRAIN IN ONE RUN
──────────────────────────────
The backbone is frozen, and the three heads share no parameters.  Gradients
from one head therefore cannot reach another.  Training them jointly with a
summed loss is mathematically identical to three independent runs, at one
third the backbone cost.  The result is a clean depth ablation: does molecular
signal survive cross-modal fusion, or is it strongest in the raw distilled
unimodal features?

WHY THE FEATURES ARE CACHED
───────────────────────────
EGD is preprocessed to a fixed 128 cube, so there is no random-crop
augmentation to preserve, which makes the frozen backbone's output
deterministic.  We therefore run it once per (patient, modality subset) —
N x 15 forward passes, roughly 25 min for 342 patients on a T4 — and train
heads on cached tensors afterwards.  Head epochs then cost seconds, which is
what makes 5-fold CV affordable on an RTX 5050.

LIMITATION worth stating in the paper: caching freezes out image-space
augmentation.  Feature-space noise + dropout partially compensates.  If you
later re-preprocess EGD at full resolution to enable random cropping, set
USE_CACHE = False and accept the slower epochs.

MISSING LABELS
──────────────
IDH and 1p19q are -1 for many EGD subjects.  Every loss is masked per task per
sample; a task contributes nothing for a sample whose label is unknown.  Tasks
with too few labelled cases are skipped with a warning rather than silently
producing a meaningless AUC.

Run order:
    1. egd_prepare_for_mmtseg.py           → EGD_MMTSeg_Preprocessed/
    2. this script, MODE = "external"      → zero-shot WT segmentation of every EGD
                                              case, scored with the same rules as
                                              BraTS 2018 / UPenn-GBM / UTSW (section G2)
                                              (MODE = "external_rescore" re-scores a
                                              finished run from its CSV, no GPU;
                                              MODE = "segeval" is the older Dice-only view)
    3. this script, MODE = "multitask"     → head training + 15-subset eval,
                                              now also reporting per-modality
                                              accuracy/sensitivity/specificity
                                              beside AUC (section E)
    4. this script, MODE = "fewshot_seg"   → unseen (zero-shot) segmentation
                                              evaluation + 30%/50%/100%-of-
                                              pool fine-tuning, missing-
                                              modality aware, all evaluated on
                                              one fixed held-out query set so
                                              the comparison is paired
                                              (section G)
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc
import copy
import json
import time
import itertools
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)
from scipy.stats import wilcoxon
from scipy.ndimage import (distance_transform_edt, binary_erosion,
                           generate_binary_structure)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
MODE = "external"            # "external" | "external_rescore" | "segeval" | "cache" | "multitask" | "fewshot_seg"

DATA_DIR = os.environ.get("EGD_PRE", "EGD_MMTSeg_Preprocessed")
CKPT     = os.environ.get("BACKBONE_CKPT", "latest.pt")
SAVE_DIR = os.path.join(os.environ.get("SEG_EVAL_OUT", "."), "External_EGD_mmtseg_multitask_results")
CACHE_DIR = os.path.join(SAVE_DIR, "tap_cache")

MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
N_MOD, N_SEG_CLS = 4, 3
CH = (32, 64, 128, 256, 256)
ATTN_HEADS, MLP_RATIO = 4, 2

# Tap tensors are adaptively pooled to TAP_SPATIAL^3 before caching.
#   1 -> ~5 MB total   (global descriptors only)
#   2 -> ~320 MB       (default; keeps coarse spatial layout)
#   4 -> ~2.5 GB       (full bottleneck resolution)
TAP_SPATIAL = 2

TASKS = {
    #  name          column                  n_classes  weight
    "idh":        {"col": "idh",               "n": 2, "w": 1.0},
    "codel":      {"col": "codel_1p19q",       "n": 2, "w": 1.0},
    # BraTS/TCGA convention (LGG=WHO II-III, HGG=WHO IV) — matches the
    # BraTS-trained backbone. If you ran fix_egd_labels.py, this column
    # exists; if you re-ran egd_prepare_for_mmtseg.py after the patch to
    # that script, "grade_bin" already equals this.
    "grade":      {"col": "grade_bin_brats",   "n": 2, "w": 1.0},
}
MIN_LABELLED   = 80    # skip a task below this many labelled cases
MIN_MINORITY   = 25    # skip a task whose minority class is below this

TAPS = ["mfd", "ufe", "cmf"]

N_FOLDS      = 5
HEAD_EPOCHS  = 120
HEAD_LR      = 3e-4
HEAD_WD      = 1e-4
HEAD_BS      = 16
HEAD_DROPOUT = 0.4
FEAT_NOISE   = 0.05     # feature-space augmentation (std of additive gaussian)
SEED         = 42
N_BOOTSTRAP  = 1000     # resamples for every 95% CI computed in this file

USE_CACHE = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# ── Label-fraction ("few-shot") segmentation fine-tuning under missing
#    modalities. Set MODE = "fewshot_seg" to run this. ──────────────────────
#
# FEWSHOT_FRACTIONS is a fraction of the TRAINING POOL (everything except the
# fixed, held-out QUERY_FRACTION), not of the whole cohort. 1.00 is full-data
# fine-tuning, not few-shot in the classical sense -- it is included as the
# upper end of a data-efficiency curve; "unseen (0%)" (zero-shot, no
# fine-tuning at all) is the other end and doubles as the external-validation
# baseline every fraction below is compared against.
#
# COST NOTE: each full evaluation pass is ~(n_query x 15) forward passes.
# At n_query ~75 (20% of 374) that is ~1125 forwards, observed at roughly
# 0.7-1.5 s each on this hardware -> ~15-25 min per evaluation, and there are
# 1 (zero-shot) + 3+3+1 (repeats across fractions) = 8 such passes, plus the
# fine-tuning time itself. Expect several hours end to end. Reduce
# FEWSHOT_REPEATS, FT_EPOCHS, or set COMPUTE_BAHD=False (the slowest metric)
# if that is too long.
FEWSHOT_FRACTIONS = [0.30, 0.50, 1.00]
FEWSHOT_REPEATS = {0.30: 3, 0.50: 3, 1.00: 1}   # 1.00 has no sampling
                                                 # variance, so 1 repeat
QUERY_FRACTION = 0.20      # held out once, fixed, never fine-tuned on, used
                            # for EVERY comparison (zero-shot and every
                            # fraction) so the comparison is paired
FT_EPOCHS = 25
FT_LR = 1e-4
FT_WD = 1e-5
# "decoder"      -- seg_dec only (safest default at these sample sizes)
# "decoder+cmf"  -- also adapts cross-modal fusion
# "norm"         -- InstanceNorm affine params only, cheapest and most
#                   conservative; worth trying at 0.30 specifically
FT_MODE = "decoder"
COMPUTE_BAHD = True         # bAHD = MMTSeg Eq. 16; set False for speed
# bAHD is reported in mm only if a voxel is 1 mm: egd_prepare_for_mmtseg.py
# resamples to 1 mm isotropic and then only crops / pads to 128^3 (no
# interpolation — utsw_to_egd_format.py reproduces it), so (1, 1, 1) is right.
# Change it here if your EGD build was ever resized instead of cropped.
VOXEL_SPACING = (1.0, 1.0, 1.0)
SEG_SAVE_DIR = os.path.join(SAVE_DIR, "fewshot_segmentation")
# MODE = "external": zero-shot evaluation of the frozen BraTS-2018 backbone on
# EVERY preprocessed EGD case that has a segmentation (no labels.csv filter, no
# fine-tuning). Processed in chunks that are saved as they finish, so a stopped
# Kaggle session resumes where it ended (attach the output, set EXT_RESUME_DIR).
EXT_SAVE_DIR = os.path.join(SAVE_DIR, "external_eval")
EXT_RESUME_DIR = None        # e.g. "/kaggle/input/<saved-output>/external_eval"
EXT_CHUNK = 25               # patients per saved chunk
# Scoring rules shared with the other cohorts (see section G2). MODE = "external_rescore"
# re-scores a finished external run from its external_per_patient.csv in seconds.
REF_MIN_VOX = 10             # R2: a reference of 1-9 voxels counts as absent
NEAR_MISS_COVER = 0.05       # near-miss = prediction covers < 5 % of the reference (QC only)
EXCLUDE_ABSENT_REF = True    # R1: a patient with no WT reference has no reference standard
MISALIGNED_REF = []          # R1: add ids ONLY after a visual check of mask vs images,
                             #     e.g. ["EGD-0561"] — never because the model failed on them
os.makedirs(SEG_SAVE_DIR, exist_ok=True)

ALL_COMBOS = []
for r in range(1, N_MOD + 1):
    for idxs in itertools.combinations(range(N_MOD), r):
        m = [0] * N_MOD
        for i in idxs:
            m[i] = 1
        ALL_COMBOS.append(tuple(m))
assert len(ALL_COMBOS) == 15

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# A. BACKBONE — must reproduce the checkpoint's state_dict keys exactly
# ═══════════════════════════════════════════════════════════════════════════════
import math

try:
    from mamba_ssm import Mamba as _MambaSSM
    MAMBA_OK = True
except ImportError:
    MAMBA_OK = False

if MAMBA_OK:
    def make_mamba(d, d_state=16, d_conv=4, expand=2):
        return _MambaSSM(d_model=d, d_state=d_state, d_conv=d_conv,
                         expand=expand)
else:
    print("  [warn] mamba_ssm not importable — using the pure-PyTorch "
          "reference Mamba block. This reproduces the real module's "
          "architecture exactly (same parameter shapes, same forward "
          "math via a sequential scan instead of the fused CUDA kernel), "
          "so a checkpoint trained with real mamba_ssm still loads "
          "correctly. It is only slower, not different.")

    class _PurePyTorchMamba(nn.Module):
        """
        Architecture-exact reference implementation of mamba_ssm.Mamba
        (Gu & Dao, 2023).  Parameter shapes and the forward computation
        match the compiled module; only the scan itself is a plain Python
        loop instead of a fused CUDA kernel.

        This mirrors the dt_rank low-rank bottleneck the real module uses:
        dt is produced from a `dt_rank`-dim projection (dt_rank = ceil(
        d_model/16) by default) rather than a full d_inner projection — a
        capacity constraint that is part of Mamba's design, not an
        implementation detail. Getting this wrong changes both the
        parameter shapes (breaking checkpoint loading, as seen here) and
        the function computed.
        """
        def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                     dt_rank=None):
            super().__init__()
            self.d_model = d_model
            self.d_state = d_state
            self.d_inner = int(expand * d_model)
            self.dt_rank = (dt_rank if dt_rank is not None
                            else math.ceil(d_model / 16))

            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
            self.conv1d = nn.Conv1d(self.d_inner, self.d_inner,
                                    kernel_size=d_conv, padding=d_conv - 1,
                                    groups=self.d_inner, bias=True)
            self.x_proj = nn.Linear(self.d_inner,
                                    self.dt_rank + 2 * d_state, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

            A = torch.arange(1, d_state + 1, dtype=torch.float32)
            A = A.unsqueeze(0).repeat(self.d_inner, 1)      # (d_inner, d_state)
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        def forward(self, hidden_states):
            # hidden_states: (B, L, d_model)
            B, L, _ = hidden_states.shape

            xz = self.in_proj(hidden_states)                # (B, L, 2*d_inner)
            x, z = xz.chunk(2, dim=-1)                       # each (B, L, d_inner)

            x = x.transpose(1, 2)                            # (B, d_inner, L)
            x = self.conv1d(x)[..., :L]
            x = F.silu(x).transpose(1, 2)                    # (B, L, d_inner)

            x_dbl = self.x_proj(x)                           # (B, L, dt_rank+2*d_state)
            dt, Bm, Cm = torch.split(
                x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            # dt_proj's bias IS the real module's delta_bias — a plain
            # Linear-with-bias followed by softplus is exactly equivalent
            # to the fused kernel's softplus(delta + delta_bias).
            dt = F.softplus(self.dt_proj(dt))                # (B, L, d_inner)

            A = -torch.exp(self.A_log.float())               # (d_inner, d_state)

            h = x.new_zeros(B, self.d_inner, self.d_state)
            ys = []
            for t in range(L):
                dt_t = dt[:, t]                               # (B, d_inner)
                dA = torch.exp(dt_t.unsqueeze(-1) * A)        # (B, d_inner, d_state)
                dBx = (dt_t.unsqueeze(-1) * Bm[:, t].unsqueeze(1)
                      * x[:, t].unsqueeze(-1))
                h = dA * h + dBx
                ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
            y = torch.stack(ys, dim=1)                        # (B, L, d_inner)

            y = y + x * self.D                                # skip connection
            y = y * F.silu(z)                                 # output gate

            return self.out_proj(y)

    def make_mamba(d, d_state=16, d_conv=4, expand=2):
        return _PurePyTorchMamba(d, d_state, d_conv, expand)


def _conv_block(i, o):
    return nn.Sequential(
        nn.Conv3d(i, o, 3, padding=1, bias=False),
        nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.2, inplace=True),
        nn.Conv3d(o, o, 3, padding=1, bias=False),
        nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.2, inplace=True))


class Encoder3D(nn.Module):
    def __init__(self, in_ch, chs=CH):
        super().__init__()
        self.enc = nn.ModuleList([
            _conv_block(in_ch, chs[0]), _conv_block(chs[0], chs[1]),
            _conv_block(chs[1], chs[2]), _conv_block(chs[2], chs[3]),
            _conv_block(chs[3], chs[4])])
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.enc):
            x = layer(x)
            if i < 4:
                skips.append(x)
                x = self.pool(x)
        bottleneck = self.pool(x)
        skips.append(x)
        return skips, bottleneck


class _UpBlock(nn.Module):
    def __init__(self, i, s, o):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear",
                              align_corners=False)
        self.conv = _conv_block(i + s, o)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], 1))


class Decoder3D(nn.Module):
    def __init__(self, chs=CH, n_cls=N_SEG_CLS):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            _conv_block(chs[0], chs[0]))
        self.head = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())

    def forward(self, b, skips):
        x = self.up5(b, skips[4])
        x = self.up4(x, skips[3])
        x = self.up3(x, skips[2])
        x = self.up2(x, skips[1])
        return self.head(self.up1(x))


class SegDecoder(nn.Module):
    def __init__(self, chs=CH, n_cls=N_SEG_CLS):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            _conv_block(chs[0], chs[0]))
        self.head_final = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1),
                                        nn.Sigmoid())
        self.ds_heads = nn.ModuleList([
            nn.Sequential(nn.Conv3d(chs[3 - i], n_cls, 1), nn.Sigmoid())
            for i in range(4)])
        self.upsample_to_full = nn.Upsample(size=(128, 128, 128),
                                            mode="trilinear",
                                            align_corners=False)

    def forward(self, b, avg_skips):
        x5 = self.up5(b, avg_skips[4])
        x4 = self.up4(x5, avg_skips[3])
        x3 = self.up3(x4, avg_skips[2])
        x2 = self.up2(x3, avg_skips[1])
        x1 = self.up1(x2)
        deep = [self.upsample_to_full(self.ds_heads[0](x5)),
                self.upsample_to_full(self.ds_heads[1](x4)),
                self.upsample_to_full(self.ds_heads[2](x3)),
                self.upsample_to_full(self.ds_heads[3](x2))]
        return self.head_final(x1), deep


class UFE(nn.Module):
    def __init__(self, d_model=CH[4], n_heads=ATTN_HEADS, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True,
                                          bias=False)
        self.mamba = make_mamba(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_ratio),
                                 nn.GELU(),
                                 nn.Linear(d_model * mlp_ratio, d_model))

    def forward(self, feat):
        B, C, H, W, D = feat.shape
        x = feat.reshape(B, C, H * W * D).transpose(1, 2)
        xl = self.norm1(x)
        a, _ = self.mhsa(xl, xl, xl)
        x = x + a + self.mamba(xl)
        x = x + self.mlp(self.norm2(x))
        return x.transpose(1, 2).reshape(B, C, H, W, D)


class CMF(nn.Module):
    def __init__(self, d_model=CH[4], n_heads=ATTN_HEADS, n_mod=N_MOD):
        super().__init__()
        self.n_mod = n_mod
        self.norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True,
                                          bias=False)
        self.mamba = make_mamba(d_model)

    def forward(self, feats, deltas):
        B, C, H, W, D = feats[0].shape
        N = H * W * D
        seqs = [f.reshape(B, C, N).transpose(1, 2) * deltas[:, m].view(B, 1, 1)
                for m, f in enumerate(feats)]
        x = torch.cat(seqs, 1)
        xl = self.norm(x)
        ft, _ = self.mhsa(xl, xl, xl)
        fused = (ft + self.mamba(xl)).reshape(B, self.n_mod, N, C).mean(1)
        return fused.transpose(1, 2).reshape(B, C, H, W, D)


class MMTSeg(nn.Module):
    def __init__(self, chs=CH, n_mod=N_MOD, n_cls=N_SEG_CLS):
        super().__init__()
        self.n_mod = n_mod
        self.enc_M = Encoder3D(n_mod, chs)
        self.dec_M = Decoder3D(chs, n_cls)
        self.enc_m = nn.ModuleList([Encoder3D(1, chs) for _ in range(n_mod)])
        self.dec_m = nn.ModuleList([Decoder3D(chs, n_cls)
                                    for _ in range(n_mod)])
        self.ufe = nn.ModuleList([UFE(chs[4]) for _ in range(n_mod)])
        self.cmf = CMF(chs[4], n_mod=n_mod)
        self.seg_dec = SegDecoder(chs, n_cls)

    def _avg_skips(self, all_skips_m, delta):
        avg = []
        for l in range(len(all_skips_m[0])):
            acc = all_skips_m[0][l].new_zeros(all_skips_m[0][l].shape)
            denom = delta.sum(1).clamp(min=1.0)
            for m in range(self.n_mod):
                dm = delta[:, m].view(-1, *([1] * (acc.ndim - 1)))
                acc = acc + all_skips_m[m][l] * dm
            avg.append(acc / denom.view(-1, *([1] * (acc.ndim - 1))))
        return avg

    @torch.no_grad()
    def extract_taps(self, xm_list, delta, tap_spatial=TAP_SPATIAL,
                     want_seg=True):
        """Single forward returning all three tap points plus segmentation.

        mfd : list of 4 tensors (B, 640, s, s, s)
              concat of encoder skips 3,4,5 — the exact layers L_MFD aligns.
        ufe : list of 4 tensors (B, 256, s, s, s) — F'''_m after UFE.
        cmf : tensor (B, 256, s, s, s)            — F_fusion after CMF.
        """
        all_skips_m, all_bots_m = [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            all_skips_m.append(sk)
            all_bots_m.append(bt)

        enh = [self.ufe[m](all_bots_m[m]) for m in range(self.n_mod)]
        f_fusion = self.cmf(enh, delta)

        def pool(t):
            return F.adaptive_avg_pool3d(t, tap_spatial)

        mfd = [torch.cat([pool(sk[2]), pool(sk[3]), pool(sk[4])], 1)
               for sk in all_skips_m]
        ufe = [pool(e) for e in enh]
        cmf = pool(f_fusion)

        seg = None
        if want_seg:
            avg_sk = self._avg_skips(all_skips_m, delta)
            seg, _ = self.seg_dec(f_fusion, avg_sk)

        return {"mfd": mfd, "ufe": ufe, "cmf": cmf, "seg": seg}


def load_backbone(path=CKPT):
    model = MMTSeg().to(device)
    ck = torch.load(path, map_location=device, weights_only=False)  # release: weights_only=False for torch>=2.6 (own checkpoint)
    state = ck["model"] if "model" in ck else ck
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"  [warn] missing={len(missing)} unexpected={len(unexpected)} keys")
        if missing[:3]:
            print(f"         e.g. missing: {missing[:3]}")
    print(f"  Loaded backbone from epoch {ck.get('epoch', '?')}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# B. DATA
# ═══════════════════════════════════════════════════════════════════════════════
class EGDVolumes(Dataset):
    """Preprocessed EGD volumes in MMTSeg channel order."""

    def __init__(self, ids, data_dir=DATA_DIR):
        self.ids = list(ids)
        self.cases = os.path.join(data_dir, "cases")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        pid = self.ids[i]
        d = np.load(os.path.join(self.cases, f"{pid}.npz"))
        x = d["x"].astype(np.float32)
        seg = d["seg"].astype(np.int64)
        return {"x": torch.from_numpy(x),
                "seg": torch.from_numpy(seg),
                "pid": pid}


def vol_collate(batch):
    return {"x": torch.stack([b["x"] for b in batch]),
            "seg": torch.stack([b["seg"] for b in batch]),
            "pid": [b["pid"] for b in batch]}


def load_labels(data_dir=DATA_DIR):
    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    df["patient_id"] = df["patient_id"].astype(str)
    present = {f[:-4] for f in os.listdir(os.path.join(data_dir, "cases"))
               if f.endswith(".npz")}
    df = df[df["patient_id"].isin(present)].reset_index(drop=True)
    return df


def usable_tasks(df):
    """Reject tasks that cannot support a defensible estimate rather than
    reporting an AUC computed on a handful of cases."""
    keep = {}
    print("\n  Task viability:")
    for name, cfg in TASKS.items():
        v = df[cfg["col"]].values
        lab = v[v >= 0]
        n = len(lab)
        if n == 0:
            print(f"    {name:<8} SKIP — no labels")
            continue
        counts = np.bincount(lab.astype(int), minlength=cfg["n"])
        minority = int(counts.min())
        if n < MIN_LABELLED or minority < MIN_MINORITY:
            print(f"    {name:<8} SKIP — n={n}, class counts={counts.tolist()} "
                  f"(need n>={MIN_LABELLED}, minority>={MIN_MINORITY})")
            continue
        print(f"    {name:<8} OK   — n={n}, class counts={counts.tolist()}")
        keep[name] = cfg
    if not keep:
        print("\n  No task passes the viability threshold.  Either the EGD "
              "molecular labels are too sparse for this cohort, or the "
              "thresholds need relaxing — but relaxing them means reporting "
              "an underpowered result, which must be stated as such.")
    return keep


# ═══════════════════════════════════════════════════════════════════════════════
# C. FEATURE CACHE
# ═══════════════════════════════════════════════════════════════════════════════
def cache_paths():
    s = TAP_SPATIAL
    return {t: os.path.join(CACHE_DIR, f"tap_{t}_s{s}.npy") for t in TAPS}


def cache_meta_path():
    return os.path.join(CACHE_DIR, f"cache_meta_s{TAP_SPATIAL}.json")


@torch.no_grad()
def build_cache(model, ids):
    """N x 15 forward passes, tap tensors stored fp16 as memmapped .npy."""
    s = TAP_SPATIAL
    N, K = len(ids), len(ALL_COMBOS)
    shapes = {"mfd": (N, K, N_MOD, 640, s, s, s),
              "ufe": (N, K, N_MOD, CH[4], s, s, s),
              "cmf": (N, K, CH[4], s, s, s)}

    total_gb = sum(np.prod(v) * 2 for v in shapes.values()) / 1e9
    print(f"  Cache footprint: {total_gb:.2f} GB "
          f"(TAP_SPATIAL={s}; lower it if disk is tight)")

    mm = {t: np.lib.format.open_memmap(cache_paths()[t], mode="w+",
                                       dtype=np.float16, shape=shapes[t])
          for t in TAPS}

    ds = EGDVolumes(ids)
    ld = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                    collate_fn=vol_collate)

    t0 = time.time()
    for i, batch in enumerate(ld):
        x = batch["x"].to(device)                      # (1,4,128,128,128)
        xm_full = [x[:, m:m + 1] for m in range(N_MOD)]

        for k, combo in enumerate(ALL_COMBOS):
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)
            xm = [xm_full[m] * dlt[:, m].view(1, 1, 1, 1, 1)
                  for m in range(N_MOD)]
            out = model.extract_taps(xm, dlt, tap_spatial=s, want_seg=False)

            mm["mfd"][i, k] = torch.stack(out["mfd"], 1)[0].cpu().numpy()
            mm["ufe"][i, k] = torch.stack(out["ufe"], 1)[0].cpu().numpy()
            mm["cmf"][i, k] = out["cmf"][0].cpu().numpy()

        if (i + 1) % 20 == 0:
            el = time.time() - t0
            eta = el / (i + 1) * (N - i - 1)
            print(f"    [{i+1}/{N}]  elapsed {el/60:.1f}m  ETA {eta/60:.1f}m",
                  flush=True)
        del x, xm_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for t in TAPS:
        mm[t].flush()
    with open(cache_meta_path(), "w") as f:
        json.dump({"ids": list(ids), "tap_spatial": s,
                   "combos": [list(c) for c in ALL_COMBOS]}, f)
    print(f"  Cache built in {(time.time()-t0)/60:.1f} min → {CACHE_DIR}")


def load_cache(ids):
    meta_p = cache_meta_path()
    if not os.path.exists(meta_p):
        return None
    with open(meta_p) as f:
        meta = json.load(f)
    if meta["ids"] != list(ids) or meta["tap_spatial"] != TAP_SPATIAL:
        print("  [warn] cache does not match current id list / TAP_SPATIAL "
              "— rebuilding")
        return None
    return {t: np.load(cache_paths()[t], mmap_mode="r") for t in TAPS}


# ═══════════════════════════════════════════════════════════════════════════════
# D. HEADS
# ═══════════════════════════════════════════════════════════════════════════════
class DeltaEmbed(nn.Module):
    """Conditions the head on WHICH modalities are present, not just on the
    masked features.  Without this the head cannot distinguish 'this modality
    is uninformative' from 'this modality is absent'."""

    def __init__(self, out=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_MOD + 1, out), nn.ReLU(True),
                                 nn.Linear(out, out))

    def forward(self, delta):
        n = delta.sum(1, keepdim=True) / N_MOD
        return self.net(torch.cat([delta, n], 1))


class PerModalityHead(nn.Module):
    """For the MFD and UFE taps, which are per-modality.

    Availability-aware pooling: each modality is projected to a descriptor,
    then aggregated across ONLY the present modalities (masked mean + masked
    max).  Averaging over absent modalities would dilute the signal with the
    encoder's response to a zero volume.
    """

    def __init__(self, in_ch, n_tasks_cfg, hidden=192, trunk=192,
                 dropout=HEAD_DROPOUT):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_ch, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden), nn.ReLU(True))
        self.delta = DeltaEmbed(32)
        self.trunk = nn.Sequential(
            nn.Linear(hidden * 2 * 2 + 32, trunk), nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(trunk, trunk // 2), nn.ReLU(True), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({
            n: nn.Linear(trunk // 2, c["n"]) for n, c in n_tasks_cfg.items()})

    def forward(self, feats, delta):
        # feats (B, M, C, s, s, s)
        B, M = feats.shape[:2]
        f = feats.reshape(B * M, *feats.shape[2:])
        p = self.proj(f)
        gap = F.adaptive_avg_pool3d(p, 1).flatten(1)
        gmp = F.adaptive_max_pool3d(p, 1).flatten(1)
        d = torch.cat([gap, gmp], 1).reshape(B, M, -1)          # (B,M,2H)

        mask = delta.view(B, M, 1)
        denom = mask.sum(1).clamp(min=1.0)
        masked_mean = (d * mask).sum(1) / denom
        masked_max = (d.masked_fill(mask == 0, -1e4)).max(1).values

        z = torch.cat([masked_mean, masked_max, self.delta(delta)], 1)
        z = self.trunk(z)
        return {n: h(z) for n, h in self.heads.items()}


class FusedHead(nn.Module):
    """For the CMF tap, which is already a single delta-aware fused tensor."""

    def __init__(self, in_ch, n_tasks_cfg, hidden=192, trunk=192,
                 dropout=HEAD_DROPOUT):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_ch, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden), nn.ReLU(True))
        self.delta = DeltaEmbed(32)
        self.trunk = nn.Sequential(
            nn.Linear(hidden * 2 + 32, trunk), nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(trunk, trunk // 2), nn.ReLU(True), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({
            n: nn.Linear(trunk // 2, c["n"]) for n, c in n_tasks_cfg.items()})

    def forward(self, feat, delta):
        p = self.proj(feat)
        gap = F.adaptive_avg_pool3d(p, 1).flatten(1)
        gmp = F.adaptive_max_pool3d(p, 1).flatten(1)
        z = self.trunk(torch.cat([gap, gmp, self.delta(delta)], 1))
        return {n: h(z) for n, h in self.heads.items()}


def build_heads(tasks_cfg):
    return nn.ModuleDict({
        "mfd": PerModalityHead(640, tasks_cfg),
        "ufe": PerModalityHead(CH[4], tasks_cfg),
        "cmf": FusedHead(CH[4], tasks_cfg),
    }).to(device)


# ═══════════════════════════════════════════════════════════════════════════════
# E. HEAD TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
def masked_ce(logits, target, weight=None):
    """Cross-entropy over labelled samples only.  Returns None when the batch
    contains no labelled sample for this task, so the caller can skip it."""
    m = target >= 0
    if m.sum() == 0:
        return None
    return F.cross_entropy(logits[m], target[m], weight=weight)


def class_weights(y, n_cls):
    y = y[y >= 0]
    if len(y) == 0:
        return None
    counts = np.bincount(y.astype(int), minlength=n_cls).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_cls * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


def fetch(cache, tap, idx, combo_idx):
    """Gather (B, ...) from the memmapped cache for arbitrary per-sample combos."""
    arr = cache[tap]
    out = np.stack([arr[i, k] for i, k in zip(idx, combo_idx)], 0)
    return torch.from_numpy(out.astype(np.float32)).to(device)


def train_fold(cache, labels, tasks_cfg, tr_idx, va_idx, fold, rng):
    heads = build_heads(tasks_cfg)
    opt = torch.optim.AdamW(heads.parameters(), lr=HEAD_LR,
                            weight_decay=HEAD_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HEAD_EPOCHS)

    y = {n: labels[c["col"]].values.astype(np.int64)
         for n, c in tasks_cfg.items()}
    cw = {n: class_weights(y[n][tr_idx], c["n"])
          for n, c in tasks_cfg.items()}

    for ep in range(HEAD_EPOCHS):
        heads.train()
        perm = rng.permutation(len(tr_idx))
        running, nb = 0.0, 0

        for b0 in range(0, len(perm), HEAD_BS):
            sel = tr_idx[perm[b0:b0 + HEAD_BS]]
            B = len(sel)
            # random modality subset per sample, mirroring MMTSeg's training
            ck = rng.integers(0, len(ALL_COMBOS), size=B)
            delta = torch.tensor([ALL_COMBOS[k] for k in ck],
                                 dtype=torch.float32, device=device)

            feats = {
                "mfd": fetch(cache, "mfd", sel, ck),
                "ufe": fetch(cache, "ufe", sel, ck),
                "cmf": fetch(cache, "cmf", sel, ck),
            }
            if FEAT_NOISE > 0:
                for t in feats:
                    feats[t] = feats[t] + torch.randn_like(feats[t]) * FEAT_NOISE

            targets = {n: torch.tensor(y[n][sel], dtype=torch.long,
                                       device=device) for n in tasks_cfg}

            loss = None
            for tap in TAPS:
                out = (heads[tap](feats[tap], delta) if tap == "cmf"
                       else heads[tap](feats[tap], delta))
                for n, cfg in tasks_cfg.items():
                    l = masked_ce(out[n], targets[n], cw[n])
                    if l is not None:
                        loss = l * cfg["w"] if loss is None else loss + l * cfg["w"]

            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(heads.parameters(), 1.0)
            opt.step()
            running += float(loss)
            nb += 1

        sched.step()
        if (ep + 1) % 20 == 0:
            print(f"    fold {fold} ep {ep+1:3d}/{HEAD_EPOCHS}  "
                  f"loss={running/max(nb,1):.4f}")

    return heads, y


@torch.no_grad()
def eval_fold(heads, cache, y, tasks_cfg, va_idx):
    """Evaluate every tap x task x modality subset on the validation fold."""
    heads.eval()
    res = {}
    for k, combo in enumerate(ALL_COMBOS):
        key = "".join(str(c) for c in combo)
        delta = torch.tensor([combo] * len(va_idx), dtype=torch.float32,
                             device=device)
        ck = np.full(len(va_idx), k)
        feats = {t: fetch(cache, t, va_idx, ck) for t in TAPS}

        for tap in TAPS:
            out = heads[tap](feats[tap], delta)
            for n in tasks_cfg:
                prob = F.softmax(out[n], 1)[:, 1].cpu().numpy()
                pred = out[n].argmax(1).cpu().numpy()
                true = y[n][va_idx]
                res.setdefault((tap, n, key), []).append(
                    {"true": true, "pred": pred, "prob": prob})
    return res


def _percentile_ci(values, lo=2.5, hi=97.5, min_n=20):
    """2.5/97.5 percentile bootstrap CI. Returns NaN if too few valid
    resamples survived -- e.g. a metric undefined on most resamples because
    a class kept dropping out on a small or imbalanced task (this happens
    for 1p/19q specifically, given its class counts)."""
    if len(values) < min_n:
        return float("nan"), float("nan")
    return float(np.percentile(values, lo)), float(np.percentile(values, hi))


def bootstrap_classification_ci(true, pred, prob, n_boot=N_BOOTSTRAP,
                                seed=SEED):
    """Percentile bootstrap over PATIENTS (resampling true/pred/prob jointly)
    for acc, sens, spec, ppv, auc. A resample that loses a class still
    contributes to acc's CI but is skipped for the metrics undefined without
    both classes -- so sens/spec/ppv/auc CIs are computed from fewer than
    n_boot draws when a class is rare, and widen accordingly, which is the
    honest behaviour rather than silently reusing the point estimate."""
    rng = np.random.default_rng(seed)
    n = len(true)
    accs, senss, specs, ppvs, aucs = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        t, p, q = true[idx], pred[idx], prob[idx]
        accs.append(float((t == p).mean()))
        if len(np.unique(t)) == 2:
            tn, fp, fn, tp = confusion_matrix(t, p, labels=[0, 1]).ravel()
            if (tp + fn) > 0:
                senss.append(tp / (tp + fn))
            if (tn + fp) > 0:
                specs.append(tn / (tn + fp))
            if (tp + fp) > 0:
                ppvs.append(tp / (tp + fp))
            aucs.append(roc_auc_score(t, q))
    lo_acc, hi_acc = _percentile_ci(accs)
    lo_sens, hi_sens = _percentile_ci(senss)
    lo_spec, hi_spec = _percentile_ci(specs)
    lo_ppv, hi_ppv = _percentile_ci(ppvs)
    lo_auc, hi_auc = _percentile_ci(aucs)
    return {"acc_lo": lo_acc, "acc_hi": hi_acc,
            "sens_lo": lo_sens, "sens_hi": hi_sens,
            "spec_lo": lo_spec, "spec_hi": hi_spec,
            "ppv_lo": lo_ppv, "ppv_hi": hi_ppv,
            "auc_lo": lo_auc, "auc_hi": hi_auc}


def bootstrap_mean_ci(values, n_boot=N_BOOTSTRAP, seed=SEED):
    """Percentile bootstrap CI for the mean of a per-patient metric already
    computed per patient (e.g. Dice) -- used by the segmentation tables."""
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return _percentile_ci(means)


def bootstrap_paired_diff_ci(a, b, n_boot=N_BOOTSTRAP, seed=SEED):
    """Percentile bootstrap CI for mean(a - b), with a and b resampled
    JOINTLY at the same indices each draw -- required because they are
    paired (same patients, same modality combos), not independent samples.
    Used for the fine-tuned-vs-zero-shot Dice delta."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if len(a) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = [(a[idx] - b[idx]).mean()
             for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    return _percentile_ci(diffs)


def score(true, pred, prob, with_ci=True):
    """Extended additively: acc/bacc/f1/auc are unchanged in meaning and
    computation; n_pos, n_neg, sens, spec, ppv are new, and (with_ci=True,
    the default) so are 95% percentile bootstrap CIs for acc/sens/spec/ppv/
    auc -- see bootstrap_classification_ci above."""
    m = true >= 0
    if m.sum() == 0:
        return {"n": 0}
    t, p, q = true[m], pred[m], prob[m]
    out = {"n": int(m.sum()), "n_pos": int((t == 1).sum()),
           "n_neg": int((t == 0).sum()),
           "acc": float((t == p).mean()),
           "bacc": float(balanced_accuracy_score(t, p)),
           "f1": float(f1_score(t, p, average="macro", zero_division=0))}
    if len(np.unique(t)) == 2:
        tn, fp, fn, tp = confusion_matrix(t, p, labels=[0, 1]).ravel()
        out["sens"] = float(tp / (tp + fn)) if (tp + fn) else float("nan")
        out["spec"] = float(tn / (tn + fp)) if (tn + fp) else float("nan")
        out["ppv"] = float(tp / (tp + fp)) if (tp + fp) else float("nan")
        out["auc"] = float(roc_auc_score(t, q))
    else:
        out["sens"] = out["spec"] = out["ppv"] = float("nan")
        out["auc"] = float("nan")
    if with_ci:
        out.update(bootstrap_classification_ci(t, p, q))
    return out


def print_full_metrics_table(df, task, tap, pos_label=None):
    """One table per (task, tap): Combo, Modalities, AUC [95% CI], Acc,
    Sens, Spec, PPV. Per-metric CIs for acc/sens/spec/ppv are also computed
    (score()) and saved to the CSV even though only the AUC CI is shown
    here, to keep the table readable."""
    sub = df[(df.task == task) & (df.tap == tap)]
    if sub.empty:
        return
    label = f"   positive class = {pos_label}" if pos_label else ""
    print(f"\n  Task: {task}   Tap: {tap.upper()}{label}")
    print(f"  {'Combo':<8} {'Modalities':<22} {'AUC':>6} {'95% CI':>15} "
          f"{'Acc':>7} {'Sens':>7} {'Spec':>7} {'PPV':>7}")
    print(f"  {'-'*8} {'-'*22} {'-'*6} {'-'*15} {'-'*7} {'-'*7} {'-'*7} "
          f"{'-'*7}")
    for combo in ["".join(str(c) for c in c_) for c_ in ALL_COMBOS]:
        r = sub[sub.combo == combo]
        if r.empty:
            continue
        r = r.iloc[0]
        ci = (f"[{r['auc_lo']:.3f},{r['auc_hi']:.3f}]"
              if pd.notna(r.get("auc_lo", np.nan)) else "[ --, -- ]")
        print(f"  {combo:<8} {r['mods']:<22} {r['auc']:>6.3f} {ci:>15} "
              f"{r['acc']*100:>6.1f}% {r['sens']*100:>6.1f}% "
              f"{r['spec']*100:>6.1f}% {r['ppv']*100:>6.1f}%")
    print(f"  {'-'*8} {'-'*22} {'-'*6} {'-'*15} {'-'*7} {'-'*7} {'-'*7} "
          f"{'-'*7}")
    print(f"  {'MEAN15':<8} {'':22} {sub['auc'].mean():>6.3f} {'':>15} "
          f"{sub['acc'].mean()*100:>6.1f}% {sub['sens'].mean()*100:>6.1f}% "
          f"{sub['spec'].mean()*100:>6.1f}% {sub['ppv'].mean()*100:>6.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# F. ZERO-SHOT SEGMENTATION EVALUATION (WT only — EGD masks are binary)
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def segmentation_eval(model, ids):
    """EGD manual masks are whole-tumour binary, so only MMTSeg's WT channel
    can be scored.  TC and ET have no ground truth here and are not reported."""
    ds = EGDVolumes(ids)
    ld = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                    collate_fn=vol_collate)

    per_combo = {}
    for combo in ALL_COMBOS:
        per_combo["".join(str(c) for c in combo)] = {
            "dice": [], "bahd": [], "bahd_fail": 0, "empty_pred": 0,
            "mods": [MODALITY_NAMES[m] for m in range(4) if combo[m]]}

    for batch in ld:
        x = batch["x"].to(device)
        gt = (batch["seg"].to(device) > 0).float()
        xm_full = [x[:, m:m + 1] for m in range(N_MOD)]

        for combo in ALL_COMBOS:
            key = "".join(str(c) for c in combo)
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)
            xm = [xm_full[m] * dlt[:, m].view(1, 1, 1, 1, 1)
                  for m in range(N_MOD)]
            out = model.extract_taps(xm, dlt, want_seg=True)
            wt = (out["seg"][:, 0] >= 0.5).float()

            inter = (wt * gt).sum()
            denom = wt.sum() + gt.sum()
            dice = float((2 * inter + 1e-6) / (denom + 1e-6))
            per_combo[key]["dice"].append(dice)
            if wt.sum() == 0:
                per_combo[key]["empty_pred"] += 1
            if COMPUTE_BAHD:
                h = bahd_eq16(wt[0].cpu().numpy() > 0, gt[0].cpu().numpy() > 0)
                if h is None:
                    per_combo[key]["bahd_fail"] += 1
                else:
                    per_combo[key]["bahd"].append(h)

        del x, gt, xm_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n  {'Combo':<8}  {'Modalities':<24}  {'WT Dice':>9}  "
          f"{'median':>8}  {'empty pred':>11}  {'bAHD':>7}  {'bAHD med':>8}  "
          f"{'bAHD fail':>9}")
    print(f"  {'-'*8}  {'-'*24}  {'-'*9}  {'-'*8}  {'-'*11}  {'-'*7}  {'-'*8}  "
          f"{'-'*9}")
    rows = []
    for key, v in per_combo.items():
        d = np.array(v["dice"])
        h = np.array(v["bahd"], dtype=float)
        row = {"combo": key, "mods": "+".join(v["mods"]),
               "wt_dice": float(d.mean()), "wt_median": float(np.median(d)),
               "empty_pred": v["empty_pred"], "n": len(d),
               "wt_bahd": float(h.mean()) if len(h) else float("nan"),
               "wt_bahd_median": float(np.median(h)) if len(h) else float("nan"),
               "wt_bahd_fail": v["bahd_fail"] / max(len(d), 1)}
        rows.append(row)
        print(f"  {key:<8}  {row['mods']:<24}  {row['wt_dice']*100:>8.2f}%  "
              f"{row['wt_median']*100:>7.2f}%  {row['empty_pred']:>11}  "
              f"{row['wt_bahd']:>7.3f}  {row['wt_bahd_median']:>8.3f}  "
              f"{row['wt_bahd_fail']*100:>8.1f}%")
    mean15 = float(np.mean([r["wt_dice"] for r in rows]))
    bahd15 = float(np.nanmean([r["wt_bahd"] for r in rows]))
    fail15 = float(np.mean([r["wt_bahd_fail"] for r in rows]))
    print(f"  {'-'*8}  {'-'*24}  {'-'*9}  {'-'*8}  {'-'*11}  {'-'*7}  {'-'*8}  "
          f"{'-'*9}")
    print(f"  {'MEAN 15':<8}  {'':24}  {mean15*100:>8.2f}%  {'':>8}  {'':>11}  "
          f"{bahd15:>7.3f}  {'':>8}  {fail15*100:>8.1f}%")
    print("  bAHD = MMTSeg Eq. 16 in mm (VOXEL_SPACING), mean over patients where "
          "both masks are non-empty; 'bAHD fail' = exactly one mask empty.")

    with open(os.path.join(SAVE_DIR, "egd_segmentation_15combos_eq16.json"), "w") as f:
        json.dump({"per_combo": rows, "mean15": mean15, "mean15_bahd": bahd15,
                   "mean15_bahd_fail": fail15, "voxel_spacing": VOXEL_SPACING},
                  f, indent=2)
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# G. SEGMENTATION FEW-SHOT / LABEL-FRACTION FINE-TUNING  (missing modality)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Everything above this section is unchanged. This adds a second segmentation
# pathway alongside segmentation_eval(): a memory-efficient TRAINABLE forward
# (segmentation_eval uses model.extract_taps, which is @torch.no_grad() and
# therefore cannot be fine-tuned through), a richer per-patient metric set
# (Dice, sensitivity, specificity, PPV, bAHD (Eq. 16), volume ratio, a
# detection-failure taxonomy), and a driver that fine-tunes on 30%/50%/100%
# of a training pool and evaluates every resulting model on the SAME fixed,
# held-out query set the zero-shot ("unseen") number is also computed on --
# required for the fraction-vs-zero-shot comparison to be paired and valid.
#
# EGD's ground truth is whole-tumour binary. The loss below supervises ONLY
# channel 0 (WT); channels 1-2 (TC, ET) get no gradient, because backpropping
# them against an all-zero target would teach the model those regions never
# occur -- the same reasoning already noted for segmentation_eval() above.

def forward_seg_train(model, x, delta, encoder_no_grad=True):
    """Full segmentation forward, usable under torch.enable_grad() unlike
    MMTSeg.extract_taps (which is hard-decorated @torch.no_grad() and so
    cannot be fine-tuned through). Accumulates the delta-weighted skip
    average in place and frees each modality's skips immediately after use,
    to keep peak activation memory down on small GPUs.

    x     : (B, 4, 128, 128, 128), already delta-masked by the caller
    delta : (B, 4)
    """
    B = x.shape[0]
    acc, bots = None, []
    denom = delta.sum(1).clamp(min=1.0)

    ctx = torch.no_grad() if encoder_no_grad else torch.enable_grad()
    with ctx:
        for m in range(N_MOD):
            sk, bt = model.enc_m[m](x[:, m:m + 1])
            bots.append(bt)
            w = delta[:, m]
            if acc is None:
                acc = [s * w.view(-1, *([1] * (s.ndim - 1))) for s in sk]
            else:
                for l, s in enumerate(sk):
                    acc[l] = acc[l] + s * w.view(-1, *([1] * (s.ndim - 1)))
            del sk
        avg_sk = [a / denom.view(-1, *([1] * (a.ndim - 1))) for a in acc]
        del acc

        enh = [model.ufe[m](bots[m]) for m in range(N_MOD)]
        f_fusion = model.cmf(enh, delta)
        del bots, enh

    seg, _ = model.seg_dec(f_fusion, avg_sk)
    return seg


def _crop_to_union(a, b, pad=2):
    """Restrict both masks to the bounding box of their union (+pad). Exact:
    every nearest G or S voxel lies inside that box; it only saves time."""
    idx = np.nonzero(a | b)
    sl = tuple(slice(max(0, int(i.min()) - pad), int(i.max()) + pad + 1) for i in idx)
    return a[sl], b[sl]


def bahd_eq16(pred, gt, spacing=None):
    """Balanced average Hausdorff distance, MMTSeg paper Eq. 16, over ALL voxels
    of G (ground truth) and S (prediction):

        bAHD = ( GtoS/|G| + StoG/|G| ) / 2
        GtoS = sum over g in G of min_s d(g, s)
        StoG = sum over s in S of min_g d(s, g)

    — the same implementation as mmtseg_eval_v3.pair_metrics() (BraTS 2018),
    utsw_eval.py and upenn_eval_eq16.py. Returns 0.0 when both masks are empty
    and None when exactly one is empty — a detection failure has no defined
    distance; it is counted separately as a failure instead of being folded in
    at a fixed magnitude."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return None
    spacing = VOXEL_SPACING if spacing is None else spacing
    s, g = _crop_to_union(pred, gt)
    n_g = float(g.sum())
    g_to_s = float(distance_transform_edt(~s, sampling=spacing)[g].sum())   # GtoS
    s_to_g = float(distance_transform_edt(~g, sampling=spacing)[s].sum())   # StoG
    return (g_to_s / n_g + s_to_g / n_g) / 2.0


def wt_metrics(pred_prob, gt, thr=0.5):
    """Dice, sensitivity, specificity, PPV, volume ratio, failure status,
    and (optionally) bAHD (MMTSeg Eq. 16) for one patient's WT prediction."""
    p = pred_prob >= thr
    g = gt.astype(bool)
    tp = float((p & g).sum()); fp = float((p & ~g).sum())
    fn = float((~p & g).sum()); tn = float((~p & ~g).sum())

    gt_vox, pr_vox = int(g.sum()), int(p.sum())
    if gt_vox == 0 and pr_vox == 0:
        status = "TN - no tumour, none predicted"
    elif gt_vox == 0:
        status = "FALSE POSITIVE - hallucinated"
    elif pr_vox == 0:
        status = "FALSE NEGATIVE - missed entirely"
    elif tp / max(gt_vox, 1) < 0.05:
        status = "NEAR MISS - <5% overlap"
    else:
        status = "valid overlap"

    out = {
        "dice": float((2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)),
        "sens": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "spec": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "ppv": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "gt_vox": gt_vox, "pred_vox": pr_vox,
        "vol_ratio": float(pr_vox / gt_vox) if gt_vox else float("nan"),
        "status": status,
    }
    out["bahd"] = bahd_eq16(p, g) if COMPUTE_BAHD else None
    return out


@torch.no_grad()
def evaluate_segmentation_rich(model, ids, labels, tag=""):
    """Per-patient WT metrics for every modality subset -- the shared metric
    set used for BOTH the zero-shot ("unseen") baseline and every fine-tuned
    model below, so the comparison between them is on identical footing."""
    model.eval()
    meta = labels.set_index("patient_id")
    ld = DataLoader(EGDVolumes(ids), batch_size=1, shuffle=False,
                    num_workers=0, collate_fn=vol_collate)

    rows = []
    for batch in ld:
        x = batch["x"].to(device)
        gt = (batch["seg"][0].numpy() > 0)
        pid = batch["pid"][0]

        for combo in ALL_COMBOS:
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)
            xm = x * dlt.view(1, N_MOD, 1, 1, 1)
            seg = forward_seg_train(model, xm, dlt, encoder_no_grad=True)
            prob = seg[0, 0].float().cpu().numpy()

            r = wt_metrics(prob, gt)
            r.update({
                "pid": pid, "tag": tag,
                "combo": "".join(str(c) for c in combo),
                "mods": "+".join(MODALITY_NAMES[m] for m in range(4)
                                 if combo[m]),
                "observer": meta.loc[pid, "observer"]
                if pid in meta.index and "observer" in meta.columns else "NA",
                "manufacturer": meta.loc[pid, "manufacturer"]
                if pid in meta.index and "manufacturer" in meta.columns
                else "NA",
            })
            rows.append(r)
            del seg
        del x
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pd.DataFrame(rows)


def _wt_dice(p, g, smooth=1e-6):
    """Soft Dice on channel-0 WT probabilities. No autocast restriction here
    -- matches GSLoss._dice in the original replication, which likewise runs
    under whatever precision is ambient."""
    num = 2 * (p * g).sum() + smooth
    den = p.sum() + g.sum() + smooth
    return 1 - num / den


def _wt_bce(p, g):
    """BCE on channel-0 WT probabilities, with autocast forced off for this
    call -- the same fix as GSLoss._boundary_bce (FIX 2) in the original
    MMTSeg replication. Two independent reasons this is required:
      1. SegDecoder's head applies nn.Sigmoid() internally, so `p` is
         already a probability, not a logit. This PyTorch version hard-
         refuses F.binary_cross_entropy on ANY tensor while autocast is
         active, regardless of value range -- that categorical ban, not a
         numerical one, is this RuntimeError.
      2. fp16 trilinear upsampling upstream can still push individual
         voxels marginally outside [0,1] (e.g. 1.00003), which separately
         fails BCE's internal range assertion. The clamp catches that; it
         is a no-op for in-range values.
    Disabling autocast locally and recasting to fp32 first satisfies both,
    without touching the model architecture.
    """
    with torch.cuda.amp.autocast(enabled=False):
        p = p.float().clamp(1e-7, 1 - 1e-7)
        g = g.float()
        return F.binary_cross_entropy(p, g)


def wt_loss(seg, gt_wt):
    """Dice + BCE on CHANNEL 0 (WT) ONLY -- see the note at the top of this
    section for why channels 1-2 must not be supervised on EGD."""
    p, g = seg[:, 0], gt_wt.float()
    return 0.5 * _wt_dice(p, g) + 0.5 * _wt_bce(p, g)


def set_seg_trainable(model, ft_mode):
    for p in model.parameters():
        p.requires_grad_(False)

    if ft_mode == "norm":
        n = 0
        for mod in model.modules():
            if isinstance(mod, nn.InstanceNorm3d) and mod.affine:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    n += p.numel()
        return n

    targets = [model.seg_dec]
    if ft_mode == "decoder+cmf":
        targets.append(model.cmf)
    n = 0
    for t in targets:
        for p in t.parameters():
            p.requires_grad_(True)
            n += p.numel()
    return n


def finetune_segmentation(base_model, support_ids, ft_mode=FT_MODE,
                          epochs=FT_EPOCHS, rng=None):
    """Adapts a COPY of the model on `support_ids`, so the original stays
    clean for the next fraction/repeat. One random modality subset per
    training step per patient, mirroring MMTSeg's own training regime."""
    model = copy.deepcopy(base_model)
    n_train = set_seg_trainable(model, ft_mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=FT_LR, weight_decay=FT_WD)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    rng = rng or np.random.default_rng(SEED)

    # "norm" mode unfreezes InstanceNorm affine params INSIDE the encoders,
    # so the encoder forward must NOT be wrapped in no_grad in that case, or
    # those parameters would never receive a gradient despite
    # requires_grad=True. "decoder"/"decoder+cmf" never touch encoder
    # parameters, so keeping the encoder under no_grad there is a pure
    # memory saving with no effect on what gets trained.
    enc_no_grad = (ft_mode != "norm")

    ld = DataLoader(EGDVolumes(support_ids), batch_size=1, shuffle=True,
                    num_workers=0, collate_fn=vol_collate)
    model.train()
    for ep in range(epochs):
        for batch in ld:
            x = batch["x"].to(device)
            gt = (batch["seg"].to(device) > 0)
            combo = ALL_COMBOS[int(rng.integers(len(ALL_COMBOS)))]
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)
            xm = x * dlt.view(1, N_MOD, 1, 1, 1)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                seg = forward_seg_train(model, xm, dlt,
                                        encoder_no_grad=enc_no_grad)
                loss = wt_loss(seg, gt)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            del x, gt, seg
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return model, n_train


def print_seg_combo_table(df, title):
    """Few-shot tables, scored with the same rules as the external evaluation
    (section G2: strict failures, near-misses scored, patient-bootstrap CIs)."""
    seg_report(classify_pairs(df), title)


def run_label_fraction_segmentation(model, labels, ids):
    """Driver: fixed unseen query set, zero-shot baseline on it, then
    30%/50%/100%-of-pool fine-tuning (with repeats for the two partial
    fractions), each evaluated on that SAME query set across all 15
    modality subsets."""
    rng = np.random.default_rng(SEED)
    shuffled = list(rng.permutation(ids))
    n_query = max(1, int(round(len(ids) * QUERY_FRACTION)))
    query_ids = shuffled[:n_query]
    pool_ids = shuffled[n_query:]
    bad = unusable_reference_ids(ids)        # R1, filtered after the split so the
    if bad:                                  # other patients keep their assignment
        print(f"  R1 — no usable reference, removed from query and pool: {bad}")
        query_ids = [p for p in query_ids if p not in bad]
        pool_ids = [p for p in pool_ids if p not in bad]
    print(f"\n  Query (fixed, held out, never fine-tuned on): {len(query_ids)}")
    print(f"  Training pool                                : {len(pool_ids)}")
    print(f"  Fractions: {FEWSHOT_FRACTIONS}   FT_MODE={FT_MODE}   "
          f"FT_EPOCHS={FT_EPOCHS}")

    print("\n  Zero-shot ('unseen') baseline on the query set …")
    base = evaluate_segmentation_rich(model, query_ids, labels, tag="zeroshot")
    base.to_csv(os.path.join(SEG_SAVE_DIR, "unseen_zeroshot.csv"), index=False)
    print_seg_combo_table(base, "UNSEEN (ZERO-SHOT) — query set, all 15 subsets")
    base_mean = classify_pairs(base).dice_eval.mean()

    all_rows = [base]
    summary = []
    for frac in FEWSHOT_FRACTIONS:
        n_take = max(1, int(round(len(pool_ids) * frac)))
        n_rep = FEWSHOT_REPEATS.get(frac, 1)
        per_rep_dice = []
        for rep in range(n_rep):
            r_rng = np.random.default_rng(SEED + 1000 * rep
                                          + int(frac * 100))
            support = (list(pool_ids) if frac >= 0.999 else
                      list(r_rng.choice(pool_ids, n_take, replace=False)))
            print(f"\n  Fine-tuning: {int(frac*100)}% of pool "
                  f"({len(support)} patients), repeat {rep+1}/{n_rep} …")
            adapted, n_par = finetune_segmentation(model, support, FT_MODE,
                                                   rng=r_rng)
            d = evaluate_segmentation_rich(adapted, query_ids, labels,
                                           tag=f"f{int(frac*100)}_r{rep}")
            d["fraction"], d["rep"] = frac, rep
            all_rows.append(d)
            per_rep_dice.append(classify_pairs(d).dice_eval.mean())
            del adapted
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"    repeat {rep+1}: mean Dice over 15 subsets = "
                  f"{per_rep_dice[-1]*100:.2f}%  ({n_par:,} trainable params)")

        merged = pd.concat([r for r in all_rows
                            if "fraction" in r.columns
                            and r["fraction"].iloc[0] == frac])
        # Paired per PATIENT (mean over the 15 subsets and the repeats): the 15
        # subsets of one patient are not independent observations.
        piv = classify_pairs(merged).groupby("pid")["dice_eval"].mean()
        b = classify_pairs(base).groupby("pid")["dice_eval"].mean().reindex(piv.index)
        try:
            _, pval = wilcoxon(piv.values, b.values)
        except ValueError:
            pval = float("nan")
        diff_lo, diff_hi = bootstrap_paired_diff_ci(piv.values, b.values)

        summary.append({
            "fraction": frac, "n_support": n_take if frac < 0.999
            else len(pool_ids),
            "dice_mean": float(np.mean(per_rep_dice)),
            "dice_std": float(np.std(per_rep_dice)),
            "delta_vs_unseen": float(np.mean(per_rep_dice) - base_mean),
            "delta_ci_lo": diff_lo, "delta_ci_hi": diff_hi,
            "wilcoxon_p": float(pval),
        })

        print_seg_combo_table(
            merged, f"FINE-TUNED @ {int(frac*100)}% of pool — query set, "
                   f"all 15 subsets (averaged over {n_rep} repeat(s))")

    sdf = pd.DataFrame(summary)
    sdf.to_csv(os.path.join(SEG_SAVE_DIR, "fraction_summary.csv"), index=False)
    pd.concat(all_rows, ignore_index=True).to_csv(
        os.path.join(SEG_SAVE_DIR, "fraction_per_patient.csv"), index=False)

    print("\n" + "=" * 78)
    print("  LABEL-FRACTION SUMMARY  (mean WT Dice over 15 subsets, "
          "fixed query set)")
    print("=" * 78)
    print(f"  {'fraction':<10}{'n_support':>10}{'Dice':>9}{'+/-':>7}"
          f"{'delta':>8}{'delta 95% CI':>18}{'wilcoxon p':>12}")
    print(f"  {'-'*10}{'-'*10}{'-'*9}{'-'*7}{'-'*8}{'-'*18}{'-'*12}")
    print(f"  {'unseen(0%)':<10}{0:>10}{base_mean*100:>8.2f}%{'':>7}{'':>8}"
          f"{'':>18}{'':>12}")
    for _, r in sdf.iterrows():
        ci = (f"[{r['delta_ci_lo']*100:+.2f}%,{r['delta_ci_hi']*100:+.2f}%]"
              if pd.notna(r["delta_ci_lo"]) else "[ --, -- ]")
        print(f"  {str(int(r['fraction']*100))+'%':<10}"
              f"{int(r['n_support']):>10}{r['dice_mean']*100:>8.2f}%"
              f"{r['dice_std']*100:>6.2f}%{r['delta_vs_unseen']*100:>+7.2f}%"
              f"{ci:>18}{r['wilcoxon_p']:>12.2e}")

    print("\n  Reading this table:")
    print("  'unseen(0%)' is the same zero-shot number MODE='segeval' would")
    print("  give on this query subset -- it is the external-validation")
    print("  anchor every fraction above is compared against, paired per")
    print("  patient (mean over the 15 subsets).")
    print("  'delta 95% CI' is a paired bootstrap CI on the Dice difference")
    print("  itself (effect size and its uncertainty); wilcoxon_p is the")
    print("  significance test on that same paired difference. Report both:")
    print("  a CI that excludes 0 with a small magnitude is a real but")
    print("  unimportant effect, which p alone would not tell you.")
    print(f"\n  Per-fraction summary → {SEG_SAVE_DIR}/fraction_summary.csv")
    print(f"  Full per-patient log → {SEG_SAVE_DIR}/fraction_per_patient.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# G2. EXTERNAL (ZERO-SHOT) EVALUATION ON ALL EGD CASES + FAILURE LISTING
# ═══════════════════════════════════════════════════════════════════════════════
# Scoring rules — the same as for the other cohorts (BraTS 2018 test:
# mmtseg_eval_v3.py; UPenn-GBM: upenn_eval_eq16.py; UTSW: utsw_rescore.py +
# bahd_per_combo.py), so the four cohorts sit in one table:
#   • Dice: every patient-subset pair. Both masks empty → 1; exactly one empty → 0.
#   • Failure = exactly ONE of the two masks empty: FN (prediction empty) or FP
#     (reference empty). Nothing else is a failure.
#   • Near-miss (prediction covers < 5 % of the reference) is NOT a failure: both
#     masks exist, so Dice and bAHD are defined and count in every mean. Near-misses
#     are listed separately for quality control only. (Up to 2026-11-04 this script
#     dropped them from the bAHD mean and counted them as failures; the other
#     cohorts never did.)
#   • bAHD (Eq. 16): mean and median over the defined pairs (all pairs except
#     failures; both empty = 0), always reported next to the failure rate.
#   • Mean-15 = mean of the 15 per-subset values (medians: mean of the 15 medians).
#   • 95 % CIs: bootstrap over PATIENTS — a patient's 15 subsets move together.
#     (The earlier Mean-15 CI resampled the 15 × n pairs as if independent: too narrow.)
#   • R2: a reference of 1–9 voxels counts as absent (REF_MIN_VOX), as for UTSW.
#   • R1: patients without a usable reference — WT reference absent, or a mask
#     confirmed misaligned on visual review (MISALIGNED_REF) — are excluded from the
#     primary analysis, as BT0812/BT0848 for UTSW. Decided from the reference and
#     images only, never from model output. The all-patient result is printed next
#     to it as a sensitivity analysis.
COMBO_KEYS = ["".join(str(c) for c in c_) for c_ in ALL_COMBOS]
COMBO_ORDER = {k: i for i, k in enumerate(COMBO_KEYS)}


def external_case_ids(data_dir=DATA_DIR):
    """Every preprocessed EGD case with a segmentation mask — labels.csv is not
    needed for segmentation, so patients without molecular labels are included."""
    cases = os.path.join(data_dir, "cases")
    ids, no_seg = [], []
    for fn in sorted(os.listdir(cases)):
        if not fn.endswith(".npz") or fn.startswith("."):
            continue
        with np.load(os.path.join(cases, fn)) as z:
            (ids if "seg" in z.files else no_seg).append(fn[:-4])
    if no_seg:
        print(f"  [note] {len(no_seg)} cases without a segmentation are skipped: {no_seg[:10]}"
              f"{' …' if len(no_seg) > 10 else ''}")
    return ids


def unusable_reference_ids(ids, data_dir=DATA_DIR):
    """R1 from the reference masks on disk (used before fine-tuning, where no
    per-pair table exists yet): {pid: reason}."""
    out = {}
    if EXCLUDE_ABSENT_REF:
        for pid in ids:
            with np.load(os.path.join(data_dir, "cases", f"{pid}.npz")) as z:
                n = int((z["seg"] > 0).sum())
            if n < REF_MIN_VOX:
                out[pid] = f"WT reference absent ({n} voxels)"
    for pid in MISALIGNED_REF:
        if pid in set(ids):
            out[pid] = "reference mask misaligned with the images (visual review)"
    return out


def classify_pairs(df):
    """Add the common scoring columns to a per-patient-subset table (output of
    evaluate_segmentation_rich, i.e. external_per_patient.csv):
      ref_present / pred_present, outcome (defined | both empty | FN | FP),
      failure, near_miss, dice_eval, bahd_eval (NaN only for failures)."""
    d = df.copy()
    d["combo"] = d.combo.astype(str).str.zfill(4)
    d["pid"] = d.pid.astype(str)
    gt = pd.to_numeric(d.gt_vox, errors="coerce").fillna(0)
    pr = pd.to_numeric(d.pred_vox, errors="coerce").fillna(0)
    ref, pred = (gt >= REF_MIN_VOX).values, (pr > 0).values
    d["ref_present"], d["pred_present"] = ref, pred
    d["outcome"] = np.select([ref & pred, ~ref & ~pred, ref & ~pred],
                             ["defined", "both empty", "FN"], "FP")
    d["failure"] = d.outcome.isin(["FN", "FP"])
    sens = pd.to_numeric(d.sens, errors="coerce")
    d["near_miss"] = (d.outcome == "defined") & (sens < NEAR_MISS_COVER)
    dice = pd.to_numeric(d.dice, errors="coerce")
    d["dice_eval"] = np.where(ref, dice, np.where(pred, 0.0, 1.0))      # R2-consistent
    bahd = (pd.to_numeric(d.bahd, errors="coerce") if "bahd" in d.columns
            else pd.Series(np.nan, index=d.index))
    has_bahd = bool(bahd.notna().any())
    d["bahd_eval"] = np.where(d.outcome == "defined", bahd,
                              np.where((d.outcome == "both empty") & has_bahd, 0.0, np.nan))
    return d


def _patient_matrix(d, col):
    """patients × subsets (mean over repeats, NaN where undefined)."""
    m = d.pivot_table(index="pid", columns="combo", values=col, aggfunc="mean", dropna=False)
    return m.reindex(columns=[k for k in COMBO_KEYS if k in m.columns])


def patient_bootstrap(mat, n_boot=N_BOOTSTRAP, seed=SEED):
    """Percentile 95 % CIs over PATIENTS for the per-subset means and for their
    Mean-15. mat: patients × subsets, NaN = undefined pair (bAHD failure)."""
    M = np.asarray(mat, dtype=np.float64)
    n, k = M.shape
    if n == 0 or np.isnan(M).all():
        nan = np.full(k, np.nan)
        return nan, nan, (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    sub, m15 = np.empty((n_boot, k)), np.empty(n_boot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(n_boot):
            s = np.nanmean(M[rng.integers(0, n, n)], axis=0)
            sub[b], m15[b] = s, np.nanmean(s)
        lo, hi = np.nanpercentile(sub, 2.5, axis=0), np.nanpercentile(sub, 97.5, axis=0)
    return lo, hi, (float(np.nanpercentile(m15, 2.5)), float(np.nanpercentile(m15, 97.5)))


def seg_report(d, title, table=True):
    """Per-subset table and Mean-15 under the common rules. d: classify_pairs output.
    Returns (per-subset DataFrame, Mean-15 summary dict)."""
    dmat, bmat = _patient_matrix(d, "dice_eval"), _patient_matrix(d, "bahd_eval")
    d_lo, d_hi, d15 = patient_bootstrap(dmat.values)
    b_lo, b_hi, b15 = patient_bootstrap(bmat.values)
    num = lambda s, c: pd.to_numeric(s[c], errors="coerce")
    rows = []
    for combo in dmat.columns:
        s = d[d.combo == combo]
        bh = s.bahd_eval.dropna()
        j, jb = dmat.columns.get_loc(combo), bmat.columns.get_loc(combo)
        rows.append({
            "combo": combo, "mods": s.mods.iloc[0], "n_pairs": len(s),
            "n_patients": s.pid.nunique(),
            "dice": s.dice_eval.mean(), "dice_lo": d_lo[j], "dice_hi": d_hi[j],
            "dice_median": s.dice_eval.median(),
            "sens": num(s, "sens").mean(), "spec": num(s, "spec").mean(), "ppv": num(s, "ppv").mean(),
            "bahd_mean": bh.mean() if len(bh) else np.nan, "bahd_lo": b_lo[jb], "bahd_hi": b_hi[jb],
            "bahd_median": bh.median() if len(bh) else np.nan, "n_defined": len(bh),
            "fail_n": int(s.failure.sum()), "fail_fn": int((s.outcome == "FN").sum()),
            "fail_fp": int((s.outcome == "FP").sum()), "fail_rate": float(s.failure.mean()),
            "near_miss_n": int(s.near_miss.sum()),
            "vol_ratio_median": num(s, "vol_ratio").median()})
    t = pd.DataFrame(rows)
    a4 = t[t.combo == "1111"]
    summ = {"n_patients": int(d.pid.nunique()), "n_pairs": int(len(d)),
            "dice_mean15": float(t.dice.mean()), "dice_mean15_ci": list(d15),
            "dice_median15": float(t.dice_median.mean()),
            "all4_dice": float(a4.dice.iloc[0]) if len(a4) else float("nan"),
            "all4_dice_ci": [float(a4.dice_lo.iloc[0]), float(a4.dice_hi.iloc[0])] if len(a4) else None,
            "sens15": float(t.sens.mean()), "spec15": float(t.spec.mean()), "ppv15": float(t.ppv.mean()),
            "bahd_mean15_defined": float(t.bahd_mean.mean()), "bahd_mean15_ci": list(b15),
            "bahd_median15": float(t.bahd_median.mean()),
            "all4_bahd_mean": float(a4.bahd_mean.iloc[0]) if len(a4) else float("nan"),
            "all4_bahd_median": float(a4.bahd_median.iloc[0]) if len(a4) else float("nan"),
            "fail_pairs": int(d.failure.sum()), "fail_fn": int((d.outcome == "FN").sum()),
            "fail_fp": int((d.outcome == "FP").sum()), "fail_rate": float(d.failure.mean()),
            "near_miss_pairs": int(d.near_miss.sum()),
            "near_miss_patients": int(d.loc[d.near_miss, "pid"].nunique())}
    pct = lambda v: f"{v * 100:6.2f}"
    hdr = (f"  {'Combo':<6} {'Modalities':<18} {'Dice':>6} {'95% CI':>13} {'median':>6} "
           f"{'Sens':>6} {'Spec':>6} {'PPV':>6} {'bAHD':>6} {'b.med':>6} {'fail FN/FP':>12} "
           f"{'near':>5} {'vol':>5}")
    print(f"\n  {title}")
    if table:
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in t.itertuples():
            print(f"  {r.combo:<6} {r.mods:<18} {pct(r.dice)} {f'[{r.dice_lo*100:.1f},{r.dice_hi*100:.1f}]':>13} "
                  f"{pct(r.dice_median)} {pct(r.sens)} {pct(r.spec)} {pct(r.ppv)} "
                  f"{r.bahd_mean:6.3f} {r.bahd_median:6.3f} "
                  f"{f'{r.fail_n} ({r.fail_fn}/{r.fail_fp})':>12} {r.near_miss_n:>5} {r.vol_ratio_median:5.2f}")
        print("  " + "-" * (len(hdr) - 2))
    fails15 = f"{summ['fail_pairs']} ({summ['fail_fn']}/{summ['fail_fp']})"
    print(f"  {'MEAN15':<6} {'':<18} {pct(summ['dice_mean15'])} "
          f"{f'[{d15[0]*100:.1f},{d15[1]*100:.1f}]':>13} {pct(summ['dice_median15'])} "
          f"{pct(summ['sens15'])} {pct(summ['spec15'])} {pct(summ['ppv15'])} "
          f"{summ['bahd_mean15_defined']:6.3f} {summ['bahd_median15']:6.3f} "
          f"{fails15:>12} {summ['near_miss_pairs']:>5}")
    print(f"  n = {summ['n_patients']} patients. Mean-15 Dice {summ['dice_mean15'] * 100:.2f} % "
          f"[{d15[0] * 100:.2f}, {d15[1] * 100:.2f}]; bAHD {summ['bahd_mean15_defined']:.3f} mm "
          f"[{b15[0]:.3f}, {b15[1]:.3f}] (defined pairs), median {summ['bahd_median15']:.3f} mm; "
          f"failures {summ['fail_pairs']} of {summ['n_pairs']} pairs ({summ['fail_rate'] * 100:.2f} %: "
          f"{summ['fail_fn']} FN, {summ['fail_fp']} FP); near-misses {summ['near_miss_pairs']} pairs "
          f"in {summ['near_miss_patients']} patient(s) (scored, not failures).")
    return t, summ


def print_external_rules():
    print("  Dice: all pairs (both empty = 1, one empty = 0). bAHD = MMTSeg Eq. 16 (mm), mean and "
          "median over defined pairs\n  (all except failures). Failure = exactly one mask empty "
          f"(FN/FP). near = near-miss, prediction covers < {NEAR_MISS_COVER:.0%} of the reference:\n"
          "  scored in Dice and bAHD, not a failure. CIs: patient bootstrap. Reference < "
          f"{REF_MIN_VOX} voxels = absent (R2). Same rules as BraTS 2018 / UPenn-GBM / UTSW.")


def list_failures(d):
    """Strict failures (one mask empty) and near-misses (QC), by subset and by patient."""
    f = d[d.failure | d.near_miss].copy()
    n_pat = d.pid.nunique()
    if f.empty:
        print("\n  No failures and no near-misses in any subset.")
        return f, pd.DataFrame()
    f["kind"] = np.where(f.outcome == "FN", "missed (FN)",
                         np.where(f.outcome == "FP", "no reference (FP)", "near-miss"))
    nf, nn = int(f.failure.sum()), int(f.near_miss.sum())
    print("\n" + "=" * 100)
    print(f"  FAILURES (one mask empty): {nf} patient-subset pairs, "
          f"{f[f.failure].pid.nunique()} of {n_pat} patients")
    print(f"  NEAR-MISSES (< {NEAR_MISS_COVER:.0%} of the reference covered; scored, not failures): "
          f"{nn} pairs, {f[f.near_miss].pid.nunique()} patients")
    print("=" * 100)
    print("\n  By subset:")
    for combo in COMBO_KEYS:
        s = f[f.combo == combo]
        if s.empty:
            continue
        items = ", ".join(f"{r.pid} ({r.kind})" for r in s.sort_values("pid").itertuples())
        print(f"    {combo} {s.iloc[0]['mods']:<20} {len(s):>3}: {items}")

    def has_flair_or_t2(c):
        return c[0] == "1" or c[3] == "1"
    per = []
    for pid, s in f.groupby("pid"):
        a = d[d.pid == pid]
        per.append({
            "pid": pid, "n_failed_subsets": int(s.failure.sum()),
            "n_near_miss_subsets": int(s.near_miss.sum()),
            "kinds": ", ".join(sorted(set(s.kind))),
            "fails_with_flair_or_t2": int(sum(has_flair_or_t2(c) for c in s.combo)),
            "gt_vox": int(pd.to_numeric(a.gt_vox).iloc[0]),
            "dice_all4": float(a.loc[a.combo == "1111", "dice_eval"].iloc[0])
            if (a.combo == "1111").any() else float("nan"),
            "dice_best": float(a.dice_eval.max()), "dice_worst": float(a.dice_eval.min()),
            "observer": a.observer.iloc[0] if "observer" in a else "NA",
            "manufacturer": a.manufacturer.iloc[0] if "manufacturer" in a else "NA",
            "subsets": "; ".join(s.assign(o=s.combo.map(COMBO_ORDER)).sort_values("o").mods)})
    per = pd.DataFrame(per)
    per["n_any"] = per.n_failed_subsets + per.n_near_miss_subsets
    per = per.sort_values(["n_any", "pid"], ascending=[False, True]).drop(columns="n_any")
    print("\n  By patient:")
    with pd.option_context("display.width", 220, "display.max_colwidth", 120,
                           "display.max_rows", 500):
        print(per.round(3).to_string(index=False))
    only_wo = per[per.fails_with_flair_or_t2 == 0].pid.tolist()
    print(f"\n  Affected only when FLAIR and T2 are both missing ({len(only_wo)}): {only_wo}")
    small = per[per.gt_vox < 1000].pid.tolist()
    if small:
        print(f"  Reference tumour < 1000 voxels (1 mL): {small}")
    return f, per


def report_external(df_raw):
    """Score a per-pair table with the common rules; print and save everything."""
    os.makedirs(EXT_SAVE_DIR, exist_ok=True)
    d_all = classify_pairs(df_raw)
    excl = {}
    if EXCLUDE_ABSENT_REF:
        g = d_all.groupby("pid").ref_present.any()
        for pid in g[~g].index:
            n = int(pd.to_numeric(d_all.loc[d_all.pid == pid, "gt_vox"]).max())
            excl[pid] = f"WT reference absent ({n} voxels)"
    for pid in MISALIGNED_REF:
        if pid in set(d_all.pid):
            excl[pid] = "reference mask misaligned with the images (visual review)"
    d_all["r1_excluded"] = d_all.pid.isin(excl)
    d_pri = d_all[~d_all.r1_excluded]
    n_all = d_all.pid.nunique()

    print("\n" + "=" * 100)
    print(f"  EGD EXTERNAL (ZERO-SHOT), whole tumour, 15 subsets — {n_all} cases with a mask")
    print("=" * 100)
    if excl:
        print(f"  R1 — excluded from the primary analysis ({len(excl)}), from the reference only:")
        for pid, why in excl.items():
            print(f"    {pid}: {why}")
    else:
        print("  R1 — no patient excluded.")
    t_pri, s_pri = seg_report(d_pri, f"PRIMARY — {d_pri.pid.nunique()} patients")
    print_external_rules()
    t_all, s_all = seg_report(d_all, f"SENSITIVITY — all {n_all} patients (R1 not applied)",
                              table=False)
    old = d_all[~d_all.failure & ~d_all.near_miss].groupby("combo").bahd_eval.mean().mean()
    print(f"\n  For reference only — superseded rule (near-misses dropped from the bAHD mean): "
          f"Mean-15 bAHD {old:.3f} mm. Not comparable with the other cohorts; do not report.")

    f, per = list_failures(d_pri)
    d_all.to_csv(os.path.join(EXT_SAVE_DIR, "external_per_patient_scored.csv"), index=False)
    t_pri.to_csv(os.path.join(EXT_SAVE_DIR, "external_per_subset.csv"), index=False)
    t_all.to_csv(os.path.join(EXT_SAVE_DIR, "external_per_subset_all_patients.csv"), index=False)
    f[f.failure].to_csv(os.path.join(EXT_SAVE_DIR, "external_failures.csv"), index=False)
    f[f.near_miss].to_csv(os.path.join(EXT_SAVE_DIR, "external_near_misses.csv"), index=False)
    per.to_csv(os.path.join(EXT_SAVE_DIR, "external_failure_patients.csv"), index=False)
    rules = {"failure": "exactly one mask empty (FN or FP)",
             "near_miss": f"defined pair with < {NEAR_MISS_COVER:.0%} of the reference covered; "
                          "scored in Dice and bAHD, not a failure",
             "dice": "all pairs; both empty = 1, one empty = 0",
             "bahd": "MMTSeg Eq. 16, mean and median over defined pairs (all but failures)",
             "mean15": "mean of the 15 per-subset values",
             "ci": f"percentile bootstrap over patients, {N_BOOTSTRAP} resamples",
             "R1": "patients without a usable reference excluded from the primary analysis",
             "R2": f"reference < {REF_MIN_VOX} voxels = absent"}
    json.dump({"rules": rules, "voxel_spacing": VOXEL_SPACING, "r1_excluded": excl,
               "primary": s_pri, "all_patients": s_all},
              open(os.path.join(EXT_SAVE_DIR, "external_summary.json"), "w"), indent=2)
    print(f"\n  → {EXT_SAVE_DIR}/external_per_subset.csv (primary), "
          f"external_per_subset_all_patients.csv, external_per_patient_scored.csv,\n"
          f"    external_failures.csv, external_near_misses.csv, external_failure_patients.csv, "
          f"external_summary.json")
    return t_pri, s_pri


def run_external_eval(model):
    os.makedirs(EXT_SAVE_DIR, exist_ok=True)
    ids = external_case_ids()
    lab_path = os.path.join(DATA_DIR, "labels.csv")
    meta = (pd.read_csv(lab_path, dtype={"patient_id": str}) if os.path.exists(lab_path)
            else pd.DataFrame({"patient_id": []}))
    n_lab = int(pd.Series(ids).isin(set(meta.patient_id)).sum())
    print(f"\n  External (zero-shot) evaluation: {len(ids)} preprocessed EGD cases with a "
          f"segmentation ({n_lab} also in labels.csv), 15 subsets each")
    print(f"  Backbone frozen as trained on BraTS 2018; EGD never used for training. "
          f"bAHD voxel spacing {VOXEL_SPACING} mm.")
    parts = []
    chunks = [ids[i:i + EXT_CHUNK] for i in range(0, len(ids), EXT_CHUNK)]
    t0 = time.time()
    for k, chunk in enumerate(chunks):
        fn = f"chunk_{k:03d}.csv"
        out_p = os.path.join(EXT_SAVE_DIR, fn)
        res_p = os.path.join(EXT_RESUME_DIR, fn) if EXT_RESUME_DIR else None
        src = out_p if os.path.exists(out_p) else (res_p if res_p and os.path.exists(res_p) else None)
        if src:
            d = pd.read_csv(src, dtype={"combo": str, "pid": str})
            if sorted(d.pid.unique()) == sorted(chunk):
                parts.append(d)
                if src != out_p:
                    d.to_csv(out_p, index=False)
                continue
        d = evaluate_segmentation_rich(model, chunk, meta, tag="external")
        d.to_csv(out_p, index=False)
        parts.append(d)
        done = sum(len(p.pid.unique()) for p in parts)
        el = time.time() - t0
        print(f"    chunk {k + 1}/{len(chunks)} done — {done}/{len(ids)} patients, "
              f"{el / 60:.1f} min", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["combo"] = df.combo.astype(str).str.zfill(4)
    df.to_csv(os.path.join(EXT_SAVE_DIR, "external_per_patient.csv"), index=False)
    report_external(df)


def run_external_rescore():
    """MODE = "external_rescore": re-score a finished external run from its
    external_per_patient.csv (no GPU, no checkpoint, seconds)."""
    cands = [os.path.join(EXT_SAVE_DIR, "external_per_patient.csv")]
    if EXT_RESUME_DIR:
        cands.insert(0, os.path.join(EXT_RESUME_DIR, "external_per_patient.csv"))
    src = next((p for p in cands if os.path.exists(p)), None)
    if src is None:
        raise SystemExit(f"  STOP: external_per_patient.csv not found in {cands}. Run MODE = "
                         f"'external' first, or set EXT_RESUME_DIR to its output folder.")
    df = pd.read_csv(src, dtype={"combo": str, "pid": str})
    need = {"pid", "combo", "mods", "dice", "sens", "gt_vox", "pred_vox", "bahd"}
    if need - set(df.columns):
        raise SystemExit(f"  STOP: {src} lacks columns {sorted(need - set(df.columns))}")
    n_exp = df.pid.nunique() * len(ALL_COMBOS)
    if len(df) != n_exp:
        print(f"  [warn] {len(df)} rows, expected {n_exp} (patients × 15 subsets)")
    print(f"  Re-scoring {src}: {df.pid.nunique()} patients, {len(df)} patient-subset pairs")
    report_external(df)


# ═══════════════════════════════════════════════════════════════════════════════
# H. MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 78)
    print("  MMTSeg multi-task — frozen backbone, 3 taps, 15 modality subsets")
    print(f"  device={device}  mamba_ssm={'yes' if MAMBA_OK else 'fallback'}")
    print("=" * 78)

    if MODE == "external_rescore":
        run_external_rescore()
        return

    labels = load_labels()
    ids = labels["patient_id"].tolist()
    print(f"  Patients with volumes + labels: {len(ids)}")

    model = load_backbone()

    if MODE == "external":
        run_external_eval(model)
        return

    if MODE == "segeval":
        print("\n  Zero-shot WT segmentation on EGD (all 15 subsets)")
        print("  NOTE: EGD masks are whole-tumour binary; TC/ET are not scored.")
        segmentation_eval(model, ids)
        return

    if MODE == "fewshot_seg":
        print("\n  Unseen evaluation + label-fraction fine-tuning "
              "(30% / 50% / 100%), missing-modality aware")
        print("  NOTE: EGD masks are whole-tumour binary; only WT is "
              "supervised or scored (see the note at the top of section G).")
        run_label_fraction_segmentation(model, labels, ids)
        return

    tasks_cfg = usable_tasks(labels)
    if not tasks_cfg:
        return

    cache = None if not USE_CACHE else load_cache(ids)
    if cache is None:
        print("\n  Building tap-feature cache …")
        build_cache(model, ids)
        cache = load_cache(ids)
    else:
        print("  Reusing existing tap-feature cache.")

    if MODE == "cache":
        return

    # Backbone is no longer needed — free the VRAM before head training.
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stratify on the densest available task so folds stay balanced.
    strat_task = max(tasks_cfg, key=lambda n:
                     (labels[tasks_cfg[n]["col"]].values >= 0).sum())
    strat = labels[tasks_cfg[strat_task]["col"]].values.copy()
    strat[strat < 0] = 2          # unknowns form their own stratum
    print(f"\n  Stratifying folds on '{strat_task}'")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    pooled = {}

    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(ids)), strat), 1):
        print(f"\n  ── Fold {fold}/{N_FOLDS}  train={len(tr)} val={len(va)} ──")
        heads, y = train_fold(cache, labels, tasks_cfg, tr, va, fold, rng)
        res = eval_fold(heads, cache, y, tasks_cfg, va)
        for k, lst in res.items():
            pooled.setdefault(k, []).extend(lst)
        del heads
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Aggregate: pool out-of-fold predictions, then score once ──────────────
    print("\n" + "=" * 78)
    print("  OUT-OF-FOLD RESULTS  (pooled across all folds)")
    print("=" * 78)

    table = []
    for (tap, task, combo), lst in pooled.items():
        true = np.concatenate([d["true"] for d in lst])
        pred = np.concatenate([d["pred"] for d in lst])
        prob = np.concatenate([d["prob"] for d in lst])
        s = score(true, pred, prob)
        s.update({"tap": tap, "task": task, "combo": combo,
                  "mods": "+".join(MODALITY_NAMES[m] for m in range(4)
                                   if combo[m] == "1")})
        table.append(s)

    df = pd.DataFrame(table)
    df.to_csv(os.path.join(SAVE_DIR, "multitask_15combos.csv"), index=False)

    for task in tasks_cfg:
        print(f"\n  Task: {task}")
        print(f"  {'Combo':<8}  {'Modalities':<24}  " +
              "  ".join(f"{t.upper()+' AUC':>10}" for t in TAPS))
        print(f"  {'-'*8}  {'-'*24}  " + "  ".join("-" * 10 for _ in TAPS))
        sub = df[df.task == task]
        for combo in ["".join(str(c) for c in c_) for c_ in ALL_COMBOS]:
            row = sub[sub.combo == combo]
            if row.empty:
                continue
            mods = row.iloc[0]["mods"]
            cells = []
            for t in TAPS:
                r = row[row.tap == t]
                cells.append(f"{r.iloc[0]['auc']:>10.3f}" if not r.empty
                             else f"{'--':>10}")
            print(f"  {combo:<8}  {mods:<24}  " + "  ".join(cells))
        print(f"  {'-'*8}  {'-'*24}  " + "  ".join("-" * 10 for _ in TAPS))
        means = []
        for t in TAPS:
            v = sub[sub.tap == t]["auc"].values
            means.append(f"{np.nanmean(v):>10.3f}" if len(v) else f"{'--':>10}")
        print(f"  {'MEAN 15':<8}  {'':24}  " + "  ".join(means))

    # ── Per-modality accuracy / sensitivity / specificity, beside AUC ──────
    # Additive only: df and every print above are untouched.
    print("\n" + "=" * 78)
    print("  PER-MODALITY ACCURACY / SENSITIVITY / SPECIFICITY  (beside AUC)")
    print("=" * 78)
    pos_labels = {"idh": "IDH-mutant", "codel": "1p/19q codeleted",
                  "grade": "LGG (WHO II-III, BraTS convention)"}
    for task in tasks_cfg:
        for tap in TAPS:
            print_full_metrics_table(df, task, tap, pos_labels.get(task))

    print(f"\n  Full table → {SAVE_DIR}/multitask_15combos.csv")
    print("\n  READING THE TAP COMPARISON")
    print("  If MFD > CMF, the molecular signal is being attenuated by the")
    print("  cross-modal fusion the backbone learned for segmentation — which")
    print("  is a concrete, publishable argument that segmentation-optimised")
    print("  fusion is not optimal for classification, and motivates a")
    print("  task-specific fusion path rather than a shared one.")
    print("  Before claiming any of this: run the tumour-masked control from")
    print("  the notes, and check AUC against the scanner/manufacturer column.")


if __name__ == "__main__":
    main()
