# ═══════════════════════════════════════════════════════════════════════════════
# MMTSeg: Faithful BraTS 2018 Reproduction  —  v2-fixed
# ───────────────────────────────────────────────────────────────────────────────
# Architecture (exact paper mapping):
#   EM  — multimodal CNN encoder (4 channels in)
#   Em  — 4 × unimodal CNN encoders  (1 channel in each)
#   DM  — multimodal CNN decoder → Ŷ_M → L_mm
#   Dm  — 4 × unimodal CNN decoders → Ŷ_m → L_um
#   MFD — L1 distillation loss at encoder layers 3, 4, 5  → L_MFD
#   UFE — MHSA ∥ Mamba at bottleneck per modality          → F″_m
#   CMF — inter-modal Transformer ∥ Mamba  (δ mask)        → F_fusion
#   Dseg— final segmentation decoder + deep supervision    → L_seg + L_layer
#
# Total loss: L_total = L_MFD + L_um + L_mm + L_seg + L_layer
# Evaluation: all 15 non-empty subsets of {FLAIR, T1ce, T1, T2}
#
# THREE CRASH FIXES applied vs all previous versions (document 12 and earlier):
#
#   FIX 1 — MFD_WEIGHT 0.1 → 0.5
#     At 0.1 the distillation loss was ~1% of L_total — too weak to stop the
#     multimodal/unimodal encoder gap from growing.  L_MFD grew 0.32→0.60
#     over 11 epochs in every previous run, causing Dice collapse at ep ~12.
#     At 0.5 it contributes ~5%, which is enough to enforce feature alignment.
#
#   FIX 2 — pred.clamp(min=1e-7, max=1-1e-7) in _boundary_bce  ← CRASH FIX
#     SegDecoder.upsample_to_full upsamples Sigmoid outputs from 8³→128³
#     (16× ratio) in fp16 under AMP autocast.  Trilinear interpolation at
#     that ratio accumulates rounding errors that push individual voxels
#     infinitesimally outside [0,1] (e.g. 1.0001).  autocast(enabled=False)
#     prevents NEW fp16 ops but cannot undo rounding already done by upsample.
#     F.binary_cross_entropy then fires "input_val >= zero && input_val <= one".
#     .clamp() intercepts any out-of-range value before BCE sees it.
#
#   FIX 3 — gradient clipping: clip_grad_norm_(model.parameters(), 1.0)
#     Prevents gradient-norm spikes from driving weights into saturation and
#     triggering the AMP GradScaler's inf-skip loop.  Must call
#     scaler.unscale_(optimizer) first so norms are measured in fp32.
#
# Preprocessing prerequisite:
#   Run brats2018_preprocess_mmtseg_v2.py first.
#   → /kaggle/working/mmtseg_preprocessed_v2/cases/*.npz  (240×240×155 each)
# ═══════════════════════════════════════════════════════════════════════════════

# ── 0. Mamba-SSM installation (run once; compiles CUDA kernels ~5 min) ────────
import subprocess, sys, os

def _try_install_mamba():
    try:
        import mamba_ssm
        return True
    except ImportError:
        pass
    print("  Installing mamba-ssm (CUDA compilation ~5 min) …", flush=True)
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "mamba-ssm", "causal-conv1d"],
        capture_output=True, text=True)
    try:
        import mamba_ssm
        print("  mamba-ssm ready.")
        return True
    except ImportError:
        print(f"  mamba-ssm unavailable ({r.stderr[-200:]}); "
              "using pure-PyTorch SSM fallback.")
        return False

MAMBA_OK = _try_install_mamba()

# ── 1. Standard imports ────────────────────────────────────────────────────────
import gc, json, time, warnings, itertools
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint

warnings.filterwarnings('ignore')
torch.backends.cudnn.benchmark = True

# ── 2. Device ─────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"GPU : {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")
print(f"Device : {device}")

# ── 3. Configuration ───────────────────────────────────────────────────────────
DATA_DIR  = os.environ.get('BRATS_PRE', 'mmtseg_preprocessed_v2')
SAVE_DIR  = os.environ.get('STAGE1_OUT', 'mmtseg_results')
os.makedirs(SAVE_DIR, exist_ok=True)

MODALITY_NAMES = ['FLAIR', 'T1ce', 'T1', 'T2']
N_MOD          = 4
N_CLS          = 3          # WT, TC, ET
CH             = (32, 64, 128, 256, 256)
BOTTLENECK_DIM = CH[4]
ATTN_HEADS     = 4
MLP_RATIO      = 2

EPOCHS        = 1000
LR_INIT       = 1e-4
POLY_POWER    = 0.9
WEIGHT_DECAY  = 1e-5
BATCH_SIZE    = 1
SEED          = 42
SAVE_EVERY    = 40

# ─── FIX 1: was 0.1 — too weak to enforce feature alignment ──────────────────
MFD_WEIGHT    = 0.5

USE_GRAD_CHECKPOINT = True
MAX_TRAIN_SAMPLES   = None

# ─── Cross-session resume ─────────────────────────────────────────────────────
# When a Kaggle session times out, download latest.pt, re-upload as a new
# Kaggle dataset, and set this path to point at it.
# The training loop prefers a LOCAL working checkpoint over this path — so
# after the first SAVE_EVERY checkpoint is written locally, RESUME_CKPT is
# ignored automatically.  Set to None to start fresh with no prior checkpoint.
RESUME_CKPT = os.environ.get('RESUME_CKPT') or None   # release: optional; a local SAVE_DIR/latest.pt is resumed first

ALL_COMBOS: list[tuple[int,...]] = []
for r in range(1, N_MOD + 1):
    for idxs in itertools.combinations(range(N_MOD), r):
        mask = [0] * N_MOD
        for i in idxs: mask[i] = 1
        ALL_COMBOS.append(tuple(mask))
assert len(ALL_COMBOS) == 15

np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)


def _maybe_checkpoint(fn, *args):
    if USE_GRAD_CHECKPOINT and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


# ══════════════════════════════════════════════════════════════════════════════
# ▌A. MAMBA BLOCK
# ══════════════════════════════════════════════════════════════════════════════

if MAMBA_OK:
    from mamba_ssm import Mamba as _MambaSSM
    def make_mamba(d_model: int, d_state: int = 16,
                   d_conv: int = 4, expand: int = 2) -> nn.Module:
        return _MambaSSM(d_model=d_model, d_state=d_state,
                         d_conv=d_conv, expand=expand)
else:
    class _PurePyTorchMamba(nn.Module):
        """
        Pure-PyTorch selective SSM (sequential scan).
        Correct for any sequence length; optimised for the short bottleneck
        sequences produced at 4³ spatial resolution (N = 64 tokens).
        """
        def __init__(self, d_model: int, d_state: int = 16,
                     d_conv: int = 4, expand: int = 2):
            super().__init__()
            self.d_inner = int(expand * d_model)
            self.d_state = d_state
            self.norm     = nn.LayerNorm(d_model)
            self.in_proj  = nn.Linear(d_model, self.d_inner * 2, bias=False)
            self.conv1d   = nn.Conv1d(self.d_inner, self.d_inner,
                                       kernel_size=d_conv,
                                       padding=d_conv - 1,
                                       groups=self.d_inner, bias=True)
            self.x_proj   = nn.Linear(self.d_inner,
                                       d_state + d_state + self.d_inner,
                                       bias=False)
            self.dt_proj  = nn.Linear(self.d_inner, self.d_inner, bias=True)
            A = torch.arange(1, d_state + 1, dtype=torch.float32)
            self.A_log = nn.Parameter(
                torch.log(A.unsqueeze(0).expand(self.d_inner, -1)))
            self.D       = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        def _ssm(self, x: torch.Tensor) -> torch.Tensor:
            B, L, di = x.shape; ds = self.d_state
            bcdt  = self.x_proj(x)
            B_ssm = bcdt[..., :ds]
            C_ssm = bcdt[..., ds:2*ds]
            dt    = F.softplus(self.dt_proj(bcdt[..., 2*ds:]))
            A     = -torch.exp(self.A_log.float())
            dt4   = dt.unsqueeze(-1)
            dA    = torch.exp(dt4 * A[None, None])
            dB    = dt4 * B_ssm.unsqueeze(2)
            h = x.new_zeros(B, di, ds); ys = []
            for i in range(L):
                h = dA[:, i] * h + dB[:, i] * x[:, i].unsqueeze(-1)
                ys.append((h * C_ssm[:, i].unsqueeze(1)).sum(-1))
            return torch.stack(ys, dim=1) + self.D * x

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            res = x; x = self.norm(x)
            x1, z = self.in_proj(x).chunk(2, dim=-1)
            x1 = x1.transpose(1, 2)
            x1 = self.conv1d(x1)[..., :x1.shape[-1]]
            x1 = F.silu(x1).transpose(1, 2)
            return res + self.out_proj(self._ssm(x1) * F.silu(z))

    def make_mamba(d_model: int, d_state: int = 16,
                   d_conv: int = 4, expand: int = 2) -> nn.Module:
        return _PurePyTorchMamba(d_model, d_state, d_conv, expand)


# ══════════════════════════════════════════════════════════════════════════════
# ▌B. GSL LOSS
# ══════════════════════════════════════════════════════════════════════════════

class GSLoss(nn.Module):
    """
    Generalised Surface Loss (GSL): soft Dice + boundary-weighted BCE.

    _boundary_bce runs in fp32 (autocast disabled) and clamps predictions
    to (1e-7, 1-1e-7) before calling F.binary_cross_entropy.

    The clamp is FIX 2 and is the direct solution to the recurring crash:
        CUDA Loss.cu:90 "input_val >= zero && input_val <= one"
    caused by fp16 trilinear upsampling at 16× ratio pushing Sigmoid outputs
    infinitesimally outside [0,1].
    """
    def __init__(self, dice_w: float = 0.5, bdr_w: float = 0.5,
                 smooth: float = 1e-6):
        super().__init__()
        self.dice_w = dice_w
        self.bdr_w  = bdr_w
        self.smooth = smooth

    @staticmethod
    def _to_onehot(target_raw: torch.Tensor) -> torch.Tensor:
        wt = (target_raw > 0).float()
        tc = torch.isin(target_raw,
                        torch.tensor([1, 4], device=target_raw.device)).float()
        et = (target_raw == 4).float()
        return torch.stack([wt, tc, et], dim=1)

    def _dice(self, pred, tgt):
        B, C = pred.shape[:2]
        p = pred.reshape(B, C, -1); t = tgt.reshape(B, C, -1)
        num   = (p * t).sum(-1) * 2 + self.smooth
        denom = p.sum(-1) + t.sum(-1) + self.smooth
        return (1.0 - num / denom).mean()

    def _boundary_bce(self, pred, tgt):
        with torch.cuda.amp.autocast(enabled=False):
            # ── FIX 2: clamp after float() cast ──────────────────────────────
            # fp16 trilinear upsample (16× in SegDecoder.upsample_to_full) can
            # produce values like 1.0001 or -0.0001 that survive .float() and
            # fail the BCE assertion.  The clamp is a no-op for normal in-range
            # values; it only fires on the tiny fraction of boundary voxels
            # where fp16 rounding caused the overflow.
            pred = pred.float().clamp(min=1e-7, max=1 - 1e-7)
            tgt  = tgt.float()
            dilated  = F.max_pool3d(tgt,  kernel_size=3, stride=1, padding=1)
            eroded   = -F.max_pool3d(-tgt, kernel_size=3, stride=1, padding=1)
            boundary = (dilated - eroded).clamp(0, 1)
            weights  = 1.0 + 9.0 * boundary
            return F.binary_cross_entropy(pred, tgt,
                                           weight=weights.detach(),
                                           reduction='mean')

    def forward(self, pred, target_raw):
        tgt = self._to_onehot(target_raw)
        return self.dice_w * self._dice(pred, tgt) + \
               self.bdr_w  * self._boundary_bce(pred, tgt)


# ══════════════════════════════════════════════════════════════════════════════
# ▌C. ENCODER / DECODER BUILDING BLOCKS
# ══════════════════════════════════════════════════════════════════════════════

def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_ch,  out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.LeakyReLU(0.2, inplace=True),
    )


class Encoder3D(nn.Module):
    """
    Five-level 3-D CNN encoder.
    Returns skips [128³,64³,32³,16³,8³] and bottleneck at 4³.
    """
    def __init__(self, in_ch: int, chs: tuple = CH):
        super().__init__()
        self.enc = nn.ModuleList([
            _conv_block(in_ch,   chs[0]),
            _conv_block(chs[0],  chs[1]),
            _conv_block(chs[1],  chs[2]),
            _conv_block(chs[2],  chs[3]),
            _conv_block(chs[3],  chs[4]),
        ])
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.enc):
            x = _maybe_checkpoint(layer, x)
            if i < 4:
                skips.append(x)
                x = self.pool(x)
        bottleneck = self.pool(x)
        skips.append(x)
        return skips, bottleneck


class _UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='trilinear',
                                 align_corners=False)
        self.conv = _conv_block(in_ch + skip_ch, out_ch)

    def _forward_impl(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))

    def forward(self, x, skip):
        return _maybe_checkpoint(self._forward_impl, x, skip)


class Decoder3D(nn.Module):
    def __init__(self, chs: tuple = CH, n_cls: int = N_CLS):
        super().__init__()
        self.up5  = _UpBlock(chs[4], chs[4], chs[3])
        self.up4  = _UpBlock(chs[3], chs[3], chs[2])
        self.up3  = _UpBlock(chs[2], chs[2], chs[1])
        self.up2  = _UpBlock(chs[1], chs[1], chs[0])
        self.up1  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            _conv_block(chs[0], chs[0]),
        )
        self.head = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())

    def forward(self, bottleneck, skips):
        x = self.up5(bottleneck, skips[4])
        x = self.up4(x,         skips[3])
        x = self.up3(x,         skips[2])
        x = self.up2(x,         skips[1])
        x = _maybe_checkpoint(self.up1, x)
        return self.head(x)


# ══════════════════════════════════════════════════════════════════════════════
# ▌D. UFE — Unimodal Feature Enhancement
# ══════════════════════════════════════════════════════════════════════════════

class UFE(nn.Module):
    """
    Parallel MHSA + Mamba at the bottleneck, per modality.
    Eq. (2): F″_m = F′_m + MHSA[LN(F′_m)] + Mamba[LN(F′_m)]
    Eq. (3): F‴_m = F″_m + MLP[LN(F″_m)]
    """
    def __init__(self, d_model=BOTTLENECK_DIM, n_heads=ATTN_HEADS,
                 mlp_ratio=MLP_RATIO):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mhsa  = nn.MultiheadAttention(d_model, n_heads,
                                            batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)
        d_ff = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, feat):
        B, C, H, W, D = feat.shape; N = H * W * D
        x    = feat.reshape(B, C, N).transpose(1, 2)
        x_ln = self.norm1(x)
        attn_out, _ = self.mhsa(x_ln, x_ln, x_ln)
        mba_out     = self.mamba(x_ln)
        x = x + attn_out + mba_out
        x = x + self.mlp(self.norm2(x))
        return x.transpose(1, 2).reshape(B, C, H, W, D)


# ══════════════════════════════════════════════════════════════════════════════
# ▌E. CMF — Cross-Modal Fusion
# ══════════════════════════════════════════════════════════════════════════════

class CMF(nn.Module):
    """
    Eq. (4)-(9): concatenate δ-masked modality tokens, apply MHSA ∥ Mamba,
    pool across modality groups.  F_fusion = F_trans ⊕ F_conv.
    """
    def __init__(self, d_model=BOTTLENECK_DIM, n_heads=ATTN_HEADS,
                 n_mod=N_MOD):
        super().__init__()
        self.n_mod = n_mod
        self.norm  = nn.LayerNorm(d_model)
        self.mhsa  = nn.MultiheadAttention(d_model, n_heads,
                                            batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)

    def forward(self, features, deltas):
        B, C, H, W, D = features[0].shape; N = H * W * D
        seqs = []
        for m, feat in enumerate(features):
            s = feat.reshape(B, C, N).transpose(1, 2)
            seqs.append(s * deltas[:, m].view(B, 1, 1))
        x    = torch.cat(seqs, dim=1)
        x_ln = self.norm(x)
        F_trans, _ = self.mhsa(x_ln, x_ln, x_ln)
        F_conv     = self.mamba(x_ln)
        fused = (F_trans + F_conv).reshape(B, self.n_mod, N, C).mean(dim=1)
        return fused.transpose(1, 2).reshape(B, C, H, W, D)


# ══════════════════════════════════════════════════════════════════════════════
# ▌F. SEGMENTATION DECODER WITH DEEP SUPERVISION
# ══════════════════════════════════════════════════════════════════════════════

class SegDecoder(nn.Module):
    """
    Dseg: 5 up-sampling levels from 4³ → 128³.
    Deep supervision on levels 1-4 (each upsampled to 128³ for L_layer).

    NOTE: upsample_to_full runs in fp16 under AMP and upsamples at 16× ratio
    from 8³.  This is the source of the out-of-range values that caused the
    BCE crash — fixed by the clamp in GSLoss._boundary_bce (FIX 2).
    """
    def __init__(self, chs=CH, n_cls=N_CLS):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
            _conv_block(chs[0], chs[0]),
        )
        self.head_final = nn.Sequential(
            nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())
        self.ds_heads = nn.ModuleList([
            nn.Sequential(nn.Conv3d(chs[3-i], n_cls, 1), nn.Sigmoid())
            for i in range(4)
        ])
        self.upsample_to_full = nn.Upsample(size=(128, 128, 128),
                                              mode='trilinear',
                                              align_corners=False)

    def forward(self, bottleneck, avg_skips):
        x5 = self.up5(bottleneck, avg_skips[4])
        x4 = self.up4(x5,        avg_skips[3])
        x3 = self.up3(x4,        avg_skips[2])
        x2 = self.up2(x3,        avg_skips[1])
        x1 = _maybe_checkpoint(self.up1, x2)
        final = self.head_final(x1)
        deep_outs = [
            self.upsample_to_full(self.ds_heads[0](x5)),
            self.upsample_to_full(self.ds_heads[1](x4)),
            self.upsample_to_full(self.ds_heads[2](x3)),
            self.upsample_to_full(self.ds_heads[3](x2)),
        ]
        return final, deep_outs


# ══════════════════════════════════════════════════════════════════════════════
# ▌G. FULL MMTSeg MODEL
# ══════════════════════════════════════════════════════════════════════════════

class MMTSeg(nn.Module):
    """
    Complete MMTSeg model.
    Training  : forward(xm_list, xM, delta)    → dict of losses and outputs
    Inference : forward_inference(xm_list, delta) → seg tensor
    """
    def __init__(self, chs=CH, n_mod=N_MOD, n_cls=N_CLS):
        super().__init__()
        self.n_mod   = n_mod
        self.enc_M   = Encoder3D(in_ch=n_mod, chs=chs)
        self.dec_M   = Decoder3D(chs=chs, n_cls=n_cls)
        self.enc_m   = nn.ModuleList([Encoder3D(in_ch=1, chs=chs)
                                       for _ in range(n_mod)])
        self.dec_m   = nn.ModuleList([Decoder3D(chs=chs, n_cls=n_cls)
                                       for _ in range(n_mod)])
        self.ufe     = nn.ModuleList([UFE(d_model=chs[4])
                                       for _ in range(n_mod)])
        self.cmf     = CMF(d_model=chs[4], n_mod=n_mod)
        self.seg_dec = SegDecoder(chs=chs, n_cls=n_cls)
        self._mfd_layers = (2, 3, 4)   # paper layers 3,4,5 (0-indexed)

    def _mfd_loss(self, skips_M, skips_m_list):
        """L_MFD = Σ_m Σ_{l=3,4,5} ‖FM_l − Fm_l‖₁   (Eq.1)"""
        loss = skips_M[0].new_zeros(1)
        for skips_m in skips_m_list:
            for l in self._mfd_layers:
                loss = loss + (skips_M[l] - skips_m[l]).abs().mean()
        return loss

    def _avg_skips(self, all_skips_m, delta):
        n_levels = len(all_skips_m[0]); avg = []
        for l in range(n_levels):
            acc   = all_skips_m[0][l].new_zeros(all_skips_m[0][l].shape)
            denom = delta.sum(1).clamp(min=1.0)
            for m in range(self.n_mod):
                dm = delta[:, m].view(-1, *([1] * (acc.ndim - 1)))
                acc = acc + all_skips_m[m][l] * dm
            avg.append(acc / denom.view(-1, *([1] * (acc.ndim - 1))))
        return avg

    def forward(self, xm_list, xM, delta):
        skips_M, bot_M = self.enc_M(xM)
        seg_mm = self.dec_M(bot_M, skips_M)
        all_skips_m, all_bots_m, seg_um_list = [], [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            all_skips_m.append(sk); all_bots_m.append(bt)
            seg_um_list.append(self.dec_m[m](bt, sk))
        mfd = self._mfd_loss(skips_M, all_skips_m)
        enh = [self.ufe[m](all_bots_m[m]) for m in range(self.n_mod)]
        f_fusion = self.cmf(enh, delta)
        avg_sk = self._avg_skips(all_skips_m, delta)
        seg, deep_sup = self.seg_dec(f_fusion, avg_sk)
        return {'seg': seg, 'deep_sup': deep_sup,
                'seg_mm': seg_mm, 'seg_um': seg_um_list, 'mfd_loss': mfd}

    @torch.no_grad()
    def forward_inference(self, xm_list, delta):
        """Fast inference: Em → UFE → CMF → Dseg (no EM / DM / Dm)."""
        all_skips_m, all_bots_m = [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            all_skips_m.append(sk); all_bots_m.append(bt)
        enh = [self.ufe[m](all_bots_m[m]) for m in range(self.n_mod)]
        f_fusion = self.cmf(enh, delta)
        avg_sk = self._avg_skips(all_skips_m, delta)
        seg, _ = self.seg_dec(f_fusion, avg_sk)
        return seg


# ══════════════════════════════════════════════════════════════════════════════
# ▌H. DATASET  (full-resolution 240×240×155 + on-the-fly paper augmentation)
# ══════════════════════════════════════════════════════════════════════════════

def _random_crop_128(x, seg, target=128, rng=None):
    """Random 128³ crop.  Paper: "Randomly crop … to 128×128×128" §IV-C."""
    if rng is None: rng = np.random.default_rng()
    H, W, D = x.shape[1:]
    assert H >= target and W >= target and D >= target, (
        f'Volume {x.shape} < {target}³. Run brats2018_preprocess_mmtseg_v2.py')
    h0 = int(rng.integers(0, H - target + 1))
    w0 = int(rng.integers(0, W - target + 1))
    d0 = int(rng.integers(0, D - target + 1))
    return (x[:, h0:h0+target, w0:w0+target, d0:d0+target],
            seg[h0:h0+target, w0:w0+target, d0:d0+target])


def _center_crop_128(x, seg, target=128):
    """Deterministic center crop — evaluation only."""
    H, W, D = x.shape[1:]
    h0 = (H - target) // 2
    w0 = (W - target) // 2
    d0 = (D - target) // 2
    return (x[:, h0:h0+target, w0:w0+target, d0:d0+target],
            seg[h0:h0+target, w0:w0+target, d0:d0+target])


def _random_rotate_3d(x, seg, max_angle_deg=15.0, probability=0.3, rng=None):
    """Fast 3-D rotation via affine_grid + grid_sample on CPU (~5-15 ms)."""
    if rng is None: rng = np.random.default_rng()
    if rng.random() > probability: return x, seg
    angle = float(rng.uniform(-max_angle_deg, max_angle_deg))
    axis  = int(rng.integers(0, 3))
    a     = np.deg2rad(angle); c, s = float(np.cos(a)), float(np.sin(a))
    if axis == 0:   R = [[1,0,0],[0,c,-s],[0,s,c]]
    elif axis == 1: R = [[c,0,s],[0,1,0],[-s,0,c]]
    else:           R = [[c,-s,0],[s,c,0],[0,0,1]]
    theta = torch.from_numpy(
        np.hstack([np.array(R, np.float32),
                   np.zeros((3,1), np.float32)])).unsqueeze(0)
    H, W, D = x.shape[1:]
    grid = F.affine_grid(theta, (1,1,H,W,D), align_corners=False)
    x_rot = F.grid_sample(torch.from_numpy(x).unsqueeze(0), grid,
                           mode='bilinear', padding_mode='zeros',
                           align_corners=False).squeeze(0).numpy()
    seg_rot = F.grid_sample(
        torch.from_numpy(seg.astype(np.float32)).unsqueeze(0).unsqueeze(0),
        grid, mode='nearest', padding_mode='zeros',
        align_corners=False).squeeze().numpy().astype(np.int64)
    return x_rot.astype(np.float32), seg_rot


class BraTS2018Dataset(Dataset):
    """
    Loads full-resolution (4, 240, 240, 155) v2 .npz files.

    Training augmentation (paper Section IV-C):
        1. Random 128³ crop
        2. Random 3-D rotation ±15°  (p=0.3)
        3. Random intensity shift / scale per modality
        4. Random mirror flip per axis

    Evaluation: deterministic center crop to 128³ only.
    """
    def __init__(self, ids, data_dir, augment=False):
        self.ids       = ids
        self.cases_dir = os.path.join(data_dir, 'cases')
        self.augment   = augment

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        pid  = self.ids[idx]
        data = np.load(os.path.join(self.cases_dir, f'{pid}.npz'))
        x    = data['x'].astype(np.float32)   # (4, 240, 240, 155)
        seg  = data['seg'].astype(np.int64)   # (240, 240, 155)
        rng  = np.random.default_rng(seed=None if self.augment else 0)

        if self.augment:
            x, seg = _random_crop_128(x, seg, rng=rng)
            x, seg = _random_rotate_3d(x, seg, rng=rng)
            for m in range(4):
                if x[m].max() > 0:
                    brain = x[m] != 0
                    x[m][brain] = (x[m][brain]
                                   * float(rng.uniform(0.9, 1.1))
                                   + float(rng.uniform(-0.1, 0.1)))
            for ax in (1, 2, 3):
                if rng.random() > 0.5:
                    x   = np.flip(x,   ax).copy()
                    seg = np.flip(seg, ax-1).copy()
            combo = ALL_COMBOS[int(rng.integers(len(ALL_COMBOS)))]
        else:
            x, seg = _center_crop_128(x, seg)
            combo  = (1, 1, 1, 1)

        delta = np.array(combo, dtype=np.float32)
        return {
            'xm_list': [torch.from_numpy(x[m:m+1]) for m in range(4)],
            'xM':      torch.from_numpy(x),
            'seg':     torch.from_numpy(seg),
            'delta':   torch.from_numpy(delta),
            'pid':     pid,
        }


def collate_fn(batch):
    xm_list = [torch.stack([b['xm_list'][m] for b in batch])
               for m in range(N_MOD)]
    return {'xm_list': xm_list,
            'xM':    torch.stack([b['xM']    for b in batch]),
            'seg':   torch.stack([b['seg']   for b in batch]),
            'delta': torch.stack([b['delta'] for b in batch]),
            'pid':   [b['pid'] for b in batch]}


# ══════════════════════════════════════════════════════════════════════════════
# ▌I. TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def poly_lr(optimizer, epoch, max_epochs, lr_init, power=POLY_POWER):
    lr = lr_init * (1 - epoch / max_epochs) ** power
    for g in optimizer.param_groups: g['lr'] = lr
    return lr


@torch.no_grad()
def dice_scores(pred, target_raw, smooth=1e-6):
    p    = (pred >= 0.5).float()
    wt_t = (target_raw > 0).float()
    tc_t = torch.isin(target_raw,
                      torch.tensor([1, 4], device=target_raw.device)).float()
    et_t = (target_raw == 4).float()
    def _d(pp, tt):
        B = pp.shape[0]; pp = pp.reshape(B,-1); tt = tt.reshape(B,-1)
        return ((2*(pp*tt).sum(1)+smooth) / (pp.sum(1)+tt.sum(1)+smooth)
                ).mean().item()
    return {'WT': _d(p[:,0], wt_t),
            'TC': _d(p[:,1], tc_t),
            'ET': _d(p[:,2], et_t)}

def _avg_hausdorff_single(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """
    Balanced Average Hausdorff Distance for one binary 3-D mask.
    bAHD(G,S) = ( mean_{g∈G} min_{s∈S} d(g,s) + mean_{s∈S} min_{g∈G} d(s,g) ) / 2
    Edge cases:
        both empty                -> 0.0   (perfect agreement)
        exactly one side empty    -> diagonal of the volume (worst-case)
    """
    pred_bin = pred_bin.astype(bool)
    gt_bin   = gt_bin.astype(bool)

    # Both empty → perfect
    if not pred_bin.any() and not gt_bin.any():
        return 0.0

    # One empty, the other not → worst-case distance
    if not pred_bin.any() or not gt_bin.any():
        D, H, W = pred_bin.shape
        return float(np.sqrt(D * D + H * H + W * W))

    # Distance from every voxel to the nearest GT voxel, and vice-versa
    dist_pred_to_gt = distance_transform_edt(~gt_bin)
    dist_gt_to_pred = distance_transform_edt(~pred_bin)

    # mean distance from each predicted voxel to its nearest GT voxel
    avg_p_to_g = float(dist_pred_to_gt[pred_bin].mean())
    # mean distance from each GT voxel to its nearest predicted voxel
    avg_g_to_p = float(dist_gt_to_pred[gt_bin].mean())

    return (avg_p_to_g + avg_g_to_p) / 2.0


@torch.no_grad()
def bahd_scores(pred: torch.Tensor, target_raw: torch.Tensor) -> dict:
    """bAHD per class (WT, TC, ET). Mirrors dice_scores()."""
    p   = (pred >= 0.5).float().cpu().numpy()
    tgt = target_raw.cpu().numpy()

    wt_t = (tgt > 0).astype(np.float32)
    tc_t = np.isin(tgt, np.array([1, 4])).astype(np.float32)
    et_t = (tgt == 4).astype(np.float32)

    B = p.shape[0]
    wt_s, tc_s, et_s = [], [], []
    for b in range(B):
        wt_s.append(_avg_hausdorff_single(p[b, 0], wt_t[b]))
        tc_s.append(_avg_hausdorff_single(p[b, 1], tc_t[b]))
        et_s.append(_avg_hausdorff_single(p[b, 2], et_t[b]))

    return {'WT': float(np.mean(wt_s)),
            'TC': float(np.mean(tc_s)),
            'ET': float(np.mean(et_s))}

def train_one_epoch(model, loader, optimizer, gsl, epoch, max_epochs, scaler):
    model.train()
    tot = dict(loss=0, L_mfd=0, L_um=0, L_mm=0, L_seg=0, L_layer=0,
               WT=0, TC=0, ET=0, n=0)
    for batch in loader:
        xm  = [v.to(device) for v in batch['xm_list']]
        xM  = batch['xM'].to(device)
        seg = batch['seg'].to(device)
        dlt = batch['delta'].to(device)

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            out     = model(xm, xM, dlt)
            L_mfd   = MFD_WEIGHT * out['mfd_loss']
            L_mm    = gsl(out['seg_mm'], seg)
            L_um    = sum(gsl(su, seg) for su in out['seg_um'])
            L_seg   = gsl(out['seg'], seg)
            L_layer = sum(gsl(ds, seg) for ds in out['deep_sup'])
            loss    = L_mfd + L_um + L_mm + L_seg + L_layer

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        # ── FIX 3: gradient clipping ──────────────────────────────────────────
        # unscale_ converts fp16-scaled gradients back to fp32 magnitudes so
        # clip_grad_norm_ measures the correct gradient norm.
        # Without clipping, gradient spikes drive weights into saturation,
        # making fp16 overflow more likely and amplifying the BCE crash risk.
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer); scaler.update()

        B = xM.shape[0]; d = dice_scores(out['seg'].float(), seg)
        tot['loss']    += loss.item()    * B
        tot['L_mfd']   += L_mfd.item()  * B
        tot['L_um']    += L_um.item()   * B
        tot['L_mm']    += L_mm.item()   * B
        tot['L_seg']   += L_seg.item()  * B
        tot['L_layer'] += L_layer.item()* B
        tot['WT'] += d['WT']*B; tot['TC'] += d['TC']*B
        tot['ET'] += d['ET']*B; tot['n']  += B

    N = tot['n']
    return {k: v/N for k, v in tot.items() if k != 'n'}


# ══════════════════════════════════════════════════════════════════════════════
# ▌J. EVALUATION — all 15 missing-modality combinations
# ══════════════════════════════════════════════════════════════════════════════

# def evaluate_15_combos(model, val_ids, data_dir):
#     model.eval()
#     val_ds = BraTS2018Dataset(val_ids, data_dir, augment=False)
#     loader = DataLoader(val_ds, batch_size=1, shuffle=False,
#                         num_workers=0, collate_fn=collate_fn)
#     results = {}
#     for combo in ALL_COMBOS:
#         key = ''.join(str(c) for c in combo)
#         wt_s, tc_s, et_s = [], [], []
#         for batch in loader:
#             xm  = [v.to(device) for v in batch['xm_list']]
#             seg = batch['seg'].to(device); B = seg.shape[0]
#             dlt = torch.tensor([combo], dtype=torch.float32,
#                                device=device).expand(B, -1)
#             xm_masked = [xm[m] * dlt[:, m].view(B,1,1,1,1)
#                          for m in range(N_MOD)]
#             pred = model.forward_inference(xm_masked, dlt)
#             d    = dice_scores(pred.float(), seg)
#             wt_s.append(d['WT']); tc_s.append(d['TC']); et_s.append(d['ET'])
#         results[key] = {
#             'delta': combo,
#             'mods':  [MODALITY_NAMES[m] for m in range(4) if combo[m]],
#             'WT':    float(np.mean(wt_s)),
#             'TC':    float(np.mean(tc_s)),
#             'ET':    float(np.mean(et_s)),
#         }
#     results['mean15'] = {
#         'WT': float(np.mean([v['WT'] for v in results.values()])),
#         'TC': float(np.mean([v['TC'] for v in results.values()])),
#         'ET': float(np.mean([v['ET'] for v in results.values()])),
#     }
#     return results
def evaluate_15_combos(model, val_ids, data_dir):
    model.eval()
    val_ds = BraTS2018Dataset(val_ids, data_dir, augment=False)
    loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                        num_workers=0, collate_fn=collate_fn)
    results = {}
    for combo in ALL_COMBOS:
        key = ''.join(str(c) for c in combo)
        wt_s, tc_s, et_s = [], [], []
        wt_h, tc_h, et_h = [], [], []
        for batch in loader:
            xm  = [v.to(device) for v in batch['xm_list']]
            seg = batch['seg'].to(device); B = seg.shape[0]
            dlt = torch.tensor([combo], dtype=torch.float32,
                               device=device).expand(B, -1)
            xm_masked = [xm[m] * dlt[:, m].view(B, 1, 1, 1, 1)
                         for m in range(N_MOD)]
            pred = model.forward_inference(xm_masked, dlt)
            d = dice_scores(pred.float(), seg)
            h = bahd_scores(pred.float(), seg)
            wt_s.append(d['WT']); tc_s.append(d['TC']); et_s.append(d['ET'])
            wt_h.append(h['WT']); tc_h.append(h['TC']); et_h.append(h['ET'])
        results[key] = {
            'delta'  : combo,
            'mods'   : [MODALITY_NAMES[m] for m in range(4) if combo[m]],
            'WT'     : float(np.mean(wt_s)),
            'TC'     : float(np.mean(tc_s)),
            'ET'     : float(np.mean(et_s)),
            'WT_bAHD': float(np.mean(wt_h)),
            'TC_bAHD': float(np.mean(tc_h)),
            'ET_bAHD': float(np.mean(et_h)),
        }
    results['mean15'] = {
        'WT'     : float(np.mean([v['WT'     ] for v in results.values()])),
        'TC'     : float(np.mean([v['TC'     ] for v in results.values()])),
        'ET'     : float(np.mean([v['ET'     ] for v in results.values()])),
        'WT_bAHD': float(np.mean([v['WT_bAHD'] for v in results.values()])),
        'TC_bAHD': float(np.mean([v['TC_bAHD'] for v in results.values()])),
        'ET_bAHD': float(np.mean([v['ET_bAHD'] for v in results.values()])),
    }
    return results

# def print_combo_table(results):
#     W = 72
#     print(f"\n{'═'*W}")
#     print(f"  {'Combo':<8}  {'Modalities':<25}  {'WT':>7}  {'TC':>7}  {'ET':>7}")
#     print(f"  {'─'*8}  {'─'*25}  {'─'*7}  {'─'*7}  {'─'*7}")
#     for key, v in results.items():
#         if key == 'mean15': continue
#         print(f"  {key:<8}  {'+'.join(v['mods']):<25}  "
#               f"{v['WT']*100:>6.2f}%  {v['TC']*100:>6.2f}%  {v['ET']*100:>6.2f}%")
#     m = results['mean15']
#     print(f"  {'─'*8}  {'─'*25}  {'─'*7}  {'─'*7}  {'─'*7}")
#     print(f"  {'MEAN 15':<8}  {'':25}  "
#           f"{m['WT']*100:>6.2f}%  {m['TC']*100:>6.2f}%  {m['ET']*100:>6.2f}%")
#     print(f"{'═'*W}")
def print_combo_table(results):
    W = 110
    print(f"\n{'═' * W}")
    print(f"  {'Combo':<8}  {'Modalities':<25}  "
          f"{'WT':>7}  {'TC':>7}  {'ET':>7}  "
          f"{'WT_bAHD':>9}  {'TC_bAHD':>9}  {'ET_bAHD':>9}")
    print(f"  {'─' * 8}  {'─' * 25}  "
          f"{'─' * 7}  {'─' * 7}  {'─' * 7}  "
          f"{'─' * 9}  {'─' * 9}  {'─' * 9}")
    for key, v in results.items():
        if key == 'mean15': continue
        print(f"  {key:<8}  {'+'.join(v['mods']):<25}  "
              f"{v['WT'] * 100:>6.2f}%  {v['TC'] * 100:>6.2f}%  {v['ET'] * 100:>6.2f}%  "
              f"{v['WT_bAHD']:>9.3f}  {v['TC_bAHD']:>9.3f}  {v['ET_bAHD']:>9.3f}")
    m = results['mean15']
    print(f"  {'─' * 8}  {'─' * 25}  "
          f"{'─' * 7}  {'─' * 7}  {'─' * 7}  "
          f"{'─' * 9}  {'─' * 9}  {'─' * 9}")
    print(f"  {'MEAN 15':<8}  {'':25}  "
          f"{m['WT'] * 100:>6.2f}%  {m['TC'] * 100:>6.2f}%  {m['ET'] * 100:>6.2f}%  "
          f"{m['WT_bAHD']:>9.3f}  {m['TC_bAHD']:>9.3f}  {m['ET_bAHD']:>9.3f}")
    print(f"{'═' * W}")

# ══════════════════════════════════════════════════════════════════════════════
# ▌K. PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def plot_history(history, save_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('MMTSeg Training History (BraTS 2018)', fontsize=13,
                 fontweight='bold')
    metrics = [('loss','Total Loss'),('L_seg','L_seg'),('L_um','L_um'),
               ('L_mm','L_mm'),('L_layer','L_layer'),('L_mfd','L_MFD')]
    for ax, (key, title) in zip(axes.flat, metrics):
        if key in history['train']:
            ax.plot(history['train'][key], label='train', lw=2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Epoch'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(save_dir, 'training_history.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  History plot → {p}")


# ══════════════════════════════════════════════════════════════════════════════
# ▌L. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"\n{'═'*65}")
    print(f"  MMTSeg  ─  BraTS 2018  ─  Missing Modality Segmentation  [v2-fixed]")
    print(f"  Fixes: MFD_WEIGHT=0.5 | pred.clamp in BCE | grad_clip=1.0")
    print(f"{'═'*65}")

    with open(os.path.join(DATA_DIR, 'split_lists.json')) as f:
        splits = json.load(f)
    train_ids = splits['train']
    val_ids   = splits['val']
    test_ids  = splits['test']

    if MAX_TRAIN_SAMPLES is not None and MAX_TRAIN_SAMPLES < len(train_ids):
        rng = np.random.RandomState(SEED)
        train_ids = list(rng.choice(train_ids, MAX_TRAIN_SAMPLES, replace=False))

    print(f"  Train={len(train_ids)}  Val={len(val_ids)}  Test={len(test_ids)}")

    train_ds = BraTS2018Dataset(train_ids, DATA_DIR, augment=True)
    val_ds   = BraTS2018Dataset(val_ids,   DATA_DIR, augment=False)

    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, collate_fn=collate_fn,
                          pin_memory=torch.cuda.is_available(),
                          persistent_workers=False)

    model     = MMTSeg(chs=CH, n_mod=N_MOD, n_cls=N_CLS).to(device)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters : {n_params:,}  ({n_params/1e6:.1f} M)")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR_INIT,
                                  betas=(0.9, 0.999),
                                  weight_decay=WEIGHT_DECAY)
    scaler    = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    gsl       = GSLoss(dice_w=0.5, bdr_w=0.5)

    ckpt_best   = os.path.join(SAVE_DIR, 'best.pt')
    ckpt_latest = os.path.join(SAVE_DIR, 'latest.pt')
    start_epoch = 1; best_wt = -1.0
    history = {'train': {k: [] for k in
                          ['loss','L_mfd','L_um','L_mm','L_seg','L_layer',
                           'WT','TC','ET']}}

    # ── Checkpoint resume (cross-session aware) ───────────────────────────────
    # Priority 1: local working directory (written by this session or a prior
    #             session that already saved to /kaggle/working/).
    # Priority 2: RESUME_CKPT — a checkpoint uploaded as a Kaggle input dataset
    #             to bridge across the 12-hour session boundary.
    # Priority 3: nothing found → train from scratch.
    _ckpt_to_load = None
    if os.path.exists(ckpt_latest):
        _ckpt_to_load = ckpt_latest                  # prefer local (more recent)
    elif RESUME_CKPT and os.path.exists(RESUME_CKPT):
        _ckpt_to_load = RESUME_CKPT                  # fall back to input dataset

    if _ckpt_to_load:
        ck = torch.load(_ckpt_to_load, map_location=device, weights_only=False)  # release: weights_only=False for torch>=2.6 (own checkpoint)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optim'])
        start_epoch = ck['epoch'] + 1
        best_wt     = ck.get('best_wt', -1.0)
        history     = ck.get('history', history)
        src = 'local' if _ckpt_to_load == ckpt_latest else 'input dataset'
        print(f"  Resumed from {src}: {_ckpt_to_load}")
        print(f"  Continuing from epoch {start_epoch}"
              f"  (best WT = {best_wt*100:.2f}%)")

    print(f"\n  Training {EPOCHS} epochs | batch_size={BATCH_SIZE}"
          f" | LR={LR_INIT} | MFD_WEIGHT={MFD_WEIGHT}")
    t0 = time.time()

    for epoch in range(start_epoch, EPOCHS + 1):
        lr = poly_lr(optimizer, epoch - 1, EPOCHS, LR_INIT)
        tr = train_one_epoch(model, train_ld, optimizer, gsl,
                             epoch, EPOCHS, scaler)
        for k, v in tr.items():
            history['train'].setdefault(k, []).append(v)

        print(f"  Ep {epoch:4d}/{EPOCHS} | lr={lr:.2e} | "
              f"loss={tr['loss']:.4f} mfd={tr['L_mfd']:.4f} "
              f"seg={tr['L_seg']:.4f} | "
              f"WT={tr['WT']*100:.1f}%  TC={tr['TC']*100:.1f}%  "
              f"ET={tr['ET']*100:.1f}%")

        if tr['WT'] > best_wt:
            best_wt = tr['WT']
            torch.save({'epoch': epoch, 'model': model.state_dict(),
                        'optim': optimizer.state_dict(),
                        'best_wt': best_wt, 'history': history}, ckpt_best)
            print(f"    ✓ New best WT = {best_wt*100:.2f}%")

        if epoch % SAVE_EVERY == 0 or epoch == EPOCHS:
            torch.save({'epoch': epoch, 'model': model.state_dict(),
                        'optim': optimizer.state_dict(),
                        'best_wt': best_wt, 'history': history}, ckpt_latest)

        if epoch % 100 == 0:
            print(f"\n  ── Validation (all 15 combos) ──")
            res = evaluate_15_combos(model, val_ids, DATA_DIR)
            print_combo_table(res)
            with open(os.path.join(SAVE_DIR, f'val_ep{epoch:04d}.json'), 'w') as f:
                json.dump(res, f, indent=2)
            model.train()

        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    print(f"\n  Training complete in {(time.time()-t0)/3600:.2f} h")
    plot_history(history, SAVE_DIR)

    print(f"\n{'═'*65}")
    print(f"  FINAL EVALUATION  ({len(test_ids)} patients)")
    ck = torch.load(ckpt_best, map_location=device, weights_only=False)  # release: weights_only=False for torch>=2.6 (own checkpoint)
    model.load_state_dict(ck['model'])
    print(f"  Best epoch {ck['epoch']}  (train WT={ck['best_wt']*100:.2f}%)")
    test_res = evaluate_15_combos(model, test_ids, DATA_DIR)
    print_combo_table(test_res)
    with open(os.path.join(SAVE_DIR, 'test_results_15combos.json'), 'w') as f:
        json.dump(test_res, f, indent=2)
    m = test_res['mean15']
    print(f"\n  Paper targets (BraTS 2018, mean 15 combos):")
    print(f"    WT 87.50%  TC ~57%  ET 64.63%")
    print(f"  This run:")
    print(f"    WT {m['WT']*100:.2f}%  TC {m['TC']*100:.2f}%  ET {m['ET']*100:.2f}%")


if __name__ == '__main__':
    main()
