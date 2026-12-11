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
    2. this script, MODE = "segeval"       → zero-shot WT Dice, 15 subsets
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
MODE = "multitask"          # "segeval" | "cache" | "multitask" | "fewshot_seg"

DATA_DIR = os.environ.get("EGD_PRE", "EGD_MMTSeg_Preprocessed")
CKPT     = os.environ.get("BACKBONE_CKPT", "latest.pt")   # the 1,000-epoch backbone WITH L_MFD (reported)
SAVE_DIR = os.environ.get("MMT_HEADS_OUT", "mmtseg_multitask_results")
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
COMPUTE_BAHD = True         # surface distance; slower, set False for speed
SEG_SAVE_DIR = os.path.join(SAVE_DIR, "fewshot_segmentation")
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
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CKPT does not exist: {path}\n"
            f"  Check the Kaggle dataset's file listing and update CKPT to "
            f"the correct .pt checkpoint filename.")
    if not path.lower().endswith((".pt", ".pth", ".ckpt")):
        print(f"  [warn] CKPT extension looks wrong for a model checkpoint: "
              f"{path}\n"
              f"         If this is actually an image/atlas file (e.g. "
              f"Brain_mask.nii from the EGD preprocessing config), CKPT is "
              f"misconfigured -- fix it before continuing.")

    model = MMTSeg().to(device)
    # PyTorch >= 2.6 defaults torch.load to weights_only=True, a restricted
    # unpickler allowing only a small safe-type allowlist. Our checkpoint
    # dict also carries 'epoch' (int), 'best_wt' (float), and 'history'
    # (nested dict of lists) alongside the state_dicts, which commonly trips
    # that allowlist and surfaces as an opaque UnpicklingError rather than a
    # clear "unsupported type" message. weights_only=False restores the
    # unrestricted behaviour -- safe here because this checkpoint is
    # entirely self-generated (trained by you, on your own hardware), not a
    # file from an untrusted third party, which is the only scenario
    # weights_only=True actually protects against.
    try:
        ck = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f"torch.load failed on CKPT={path}.\n"
            f"  If this file isn't actually a PyTorch checkpoint (wrong "
            f"path, e.g. pointing at a .nii image by mistake), that is the "
            f"most likely cause -- fix CKPT, not this loader.\n"
            f"  Original error: {exc}") from exc

    if not isinstance(ck, dict) or not (
            "model" in ck or
            any(isinstance(v, torch.Tensor) for v in ck.values())):
        raise TypeError(
            f"Loaded object from CKPT={path} doesn't look like an MMTSeg "
            f"checkpoint (got {type(ck)}). This is where a wrong-file CKPT "
            f"would surface -- double check the path.")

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
            "dice": [], "empty_pred": 0, "mods": [MODALITY_NAMES[m]
                                                  for m in range(4) if combo[m]]}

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

        del x, gt, xm_full
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n  {'Combo':<8}  {'Modalities':<24}  {'WT Dice':>9}  "
          f"{'median':>8}  {'empty pred':>11}")
    print(f"  {'-'*8}  {'-'*24}  {'-'*9}  {'-'*8}  {'-'*11}")
    rows = []
    for key, v in per_combo.items():
        d = np.array(v["dice"])
        row = {"combo": key, "mods": "+".join(v["mods"]),
               "wt_dice": float(d.mean()), "wt_median": float(np.median(d)),
               "empty_pred": v["empty_pred"], "n": len(d)}
        rows.append(row)
        print(f"  {key:<8}  {row['mods']:<24}  {row['wt_dice']*100:>8.2f}%  "
              f"{row['wt_median']*100:>7.2f}%  {row['empty_pred']:>11}")
    mean15 = float(np.mean([r["wt_dice"] for r in rows]))
    print(f"  {'-'*8}  {'-'*24}  {'-'*9}")
    print(f"  {'MEAN 15':<8}  {'':24}  {mean15*100:>8.2f}%")

    with open(os.path.join(SAVE_DIR, "egd_segmentation_15combos.json"), "w") as f:
        json.dump({"per_combo": rows, "mean15": mean15}, f, indent=2)
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# G. SEGMENTATION FEW-SHOT / LABEL-FRACTION FINE-TUNING  (missing modality)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Everything above this section is unchanged. This adds a second segmentation
# pathway alongside segmentation_eval(): a memory-efficient TRAINABLE forward
# (segmentation_eval uses model.extract_taps, which is @torch.no_grad() and
# therefore cannot be fine-tuned through), a richer per-patient metric set
# (Dice, sensitivity, specificity, PPV, surface bAHD, volume ratio, a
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


def _surface(mask, struct):
    return mask ^ binary_erosion(mask, structure=struct, border_value=0)


def surface_bahd(pred, gt):
    """Mean symmetric surface distance over boundary voxels. Returns None
    when exactly one side is empty -- a detection failure has no well-defined
    boundary distance; folding it in at a fixed magnitude would let one case
    dominate dozens of good ones, so it is counted separately as a failure."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return None
    st = generate_binary_structure(3, 1)
    ps, gs = _surface(pred, st), _surface(gt, st)
    return float((distance_transform_edt(~gs)[ps].mean()
                  + distance_transform_edt(~ps)[gs].mean()) / 2.0)


def wt_metrics(pred_prob, gt, thr=0.5):
    """Dice, sensitivity, specificity, PPV, volume ratio, failure status,
    and (optionally) surface bAHD for one patient's WT prediction."""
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
    out["bahd"] = surface_bahd(p, g) if COMPUTE_BAHD else None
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
    print(f"\n  {title}")
    print(f"  {'Combo':<7} {'Modalities':<22} {'Dice':>7} {'95% CI':>15} "
          f"{'Sens':>7} {'Spec':>7} {'PPV':>7} {'bAHD':>7} {'fail':>6} "
          f"{'vol':>6}")
    print(f"  {'-'*7} {'-'*22} {'-'*7} {'-'*15} {'-'*7} {'-'*7} {'-'*7} "
          f"{'-'*7} {'-'*6} {'-'*6}")
    for combo in ["".join(str(c) for c in c_) for c_ in ALL_COMBOS]:
        s = df[df.combo == combo]
        if s.empty:
            continue
        fail = float(s.status.str.contains("FALSE|NEAR").mean())
        bh = s["bahd"].dropna()
        lo, hi = bootstrap_mean_ci(s["dice"].values)
        ci = f"[{lo:.3f},{hi:.3f}]" if not np.isnan(lo) else "[ --, -- ]"
        print(f"  {combo:<7} {s.iloc[0]['mods']:<22} {s.dice.mean()*100:>6.2f}% "
              f"{ci:>15} "
              f"{s.sens.mean()*100:>6.2f}% {s.spec.mean()*100:>6.2f}% "
              f"{s.ppv.mean()*100:>6.2f}% "
              f"{(bh.mean() if len(bh) else float('nan')):>7.3f} "
              f"{fail*100:>5.1f}% {s.vol_ratio.median():>6.2f}")
    print(f"  {'-'*7} {'-'*22} {'-'*7} {'-'*15} {'-'*7} {'-'*7} {'-'*7} "
          f"{'-'*7} {'-'*6} {'-'*6}")
    lo, hi = bootstrap_mean_ci(df["dice"].values)
    ci = f"[{lo:.3f},{hi:.3f}]" if not np.isnan(lo) else "[ --, -- ]"
    print(f"  {'MEAN15':<7} {'':22} {df.dice.mean()*100:>6.2f}% {ci:>15} "
          f"{df.sens.mean()*100:>6.2f}% {df.spec.mean()*100:>6.2f}% "
          f"{df.ppv.mean()*100:>6.2f}% "
          f"{df['bahd'].dropna().mean():>7.3f} "
          f"{(df.status.str.contains('FALSE|NEAR')).mean()*100:>5.1f}% "
          f"{df.vol_ratio.median():>6.2f}")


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
    print(f"\n  Query (fixed, held out, never fine-tuned on): {len(query_ids)}")
    print(f"  Training pool                                : {len(pool_ids)}")
    print(f"  Fractions: {FEWSHOT_FRACTIONS}   FT_MODE={FT_MODE}   "
          f"FT_EPOCHS={FT_EPOCHS}")

    print("\n  Zero-shot ('unseen') baseline on the query set …")
    base = evaluate_segmentation_rich(model, query_ids, labels, tag="zeroshot")
    base.to_csv(os.path.join(SEG_SAVE_DIR, "unseen_zeroshot.csv"), index=False)
    print_seg_combo_table(base, "UNSEEN (ZERO-SHOT) — query set, all 15 subsets")
    base_mean = base.dice.mean()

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
            per_rep_dice.append(d.dice.mean())
            del adapted
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"    repeat {rep+1}: mean Dice over 15 subsets = "
                  f"{per_rep_dice[-1]*100:.2f}%  ({n_par:,} trainable params)")

        merged = pd.concat([r for r in all_rows
                            if "fraction" in r.columns
                            and r["fraction"].iloc[0] == frac])
        piv = merged.groupby(["pid", "combo"])["dice"].mean()
        b = base.set_index(["pid", "combo"])["dice"].reindex(piv.index)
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
    print("  patient per modality-subset.")
    print("  'delta 95% CI' is a paired bootstrap CI on the Dice difference")
    print("  itself (effect size and its uncertainty); wilcoxon_p is the")
    print("  significance test on that same paired difference. Report both:")
    print("  a CI that excludes 0 with a small magnitude is a real but")
    print("  unimportant effect, which p alone would not tell you.")
    print(f"\n  Per-fraction summary → {SEG_SAVE_DIR}/fraction_summary.csv")
    print(f"  Full per-patient log → {SEG_SAVE_DIR}/fraction_per_patient.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# H. MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 78)
    print("  MMTSeg multi-task — frozen backbone, 3 taps, 15 modality subsets")
    print(f"  device={device}  mamba_ssm={'yes' if MAMBA_OK else 'fallback'}")
    print("=" * 78)

    labels = load_labels()
    ids = labels["patient_id"].tolist()
    print(f"  Patients with volumes + labels: {len(ids)}")

    model = load_backbone()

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
