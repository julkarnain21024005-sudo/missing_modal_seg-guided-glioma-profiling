"""
═══════════════════════════════════════════════════════════════════════════════
MMTSeg replication — evaluation v3 (paper-faithful metrics, one inference pass)
═══════════════════════════════════════════════════════════════════════════════

    python mmtseg_eval_v3.py                     # val + test, all 15 subsets
    python mmtseg_eval_v3.py --splits test       # test only (no post-proc.)
    python mmtseg_eval_v3.py --limit 3           # quick trial
    python mmtseg_eval_v3.py --selftest          # CPU self-test, tiny model

WHAT CHANGED vs the previous evaluation scripts
  1. bAHD is computed EXACTLY as in the MMTSeg paper (Eq. 16, Aydin et al.
     2021): voxel point sets, BOTH directed sums divided by |G|:
         bAHD = (GtoS/|G| + StoG/|G|) / 2
     The previous scripts computed (GtoS/|G| + StoG/|S|)/2 — the ordinary
     average Hausdorff distance (v1 on all voxels, v3 on surface voxels),
     which is a different metric and not comparable with Table I.
     Both old variants are still reported (ahd_voxel, ahd_surface) so the
     earlier numbers can be traced.
  2. HD95 (BraTS standard) added: 95th percentile of the symmetric surface
     distances; 373.13 mm when exactly one of GT / prediction is empty
     (BraTS convention), 0 when both are empty.
  3. Empty-mask cases are never silently dropped. bAHD is undefined when
     exactly one side is empty; the summary reports (a) bAHD over defined
     cases + the failure rate, and (b) a penalised bAHD (373.13 mm).
  4. Dice follows the BraTS convention (1 when both empty, 0 when one empty).
  5. 95% patient-level bootstrap CIs for every Mean-15 value, and the
     paper's published value is shown next to each CI.
  6. (v3.1) the self-test writes to <out>_selftest, never to the real
     results folder; rows of patients not in split_lists.json are dropped on
     resume; resuming with a different checkpoint is refused;
     --summary-only rebuilds the summary from the saved CSV in seconds.
  6b. ET post-processing (remove predicted ET when its volume < T voxels,
     standard BraTS practice) is reported as a SEPARATE, secondary result;
     T is chosen on the VALIDATION split only and applied once to test.
  7. Speed: each modality encoder + UFE runs ONCE per window; only CMF + the
     segmentation decoder run per subset. This is exact (absent branches
     are multiplied by delta = 0 in _avg_skips and CMF) and is verified
     against the literal masked forward on the first patient.
  8. Checkpoint SHA-256 and epoch are recorded with the results.

OUTPUT  ./mmtseg_eval_v3/
  per_patient_metrics.csv   split, pid, combo, region, dice, hd95, bahd,
                            ahd_voxel, ahd_surface, assd, gt_vol, pred_vol,
                            status (TP-overlap / TN / FP / FN)
  summary_test.csv          per subset + Mean-15 with 95% CIs
  paper_comparison.csv      ours vs MMTSeg Table I (bAHD) / Table III (Dice)
  run_meta.json
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import (binary_erosion, distance_transform_edt,
                           generate_binary_structure)

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=os.environ.get("BRATS_PRE", "mmtseg_preprocessed_v2"))
ap.add_argument("--ckpt", default=os.environ.get("BACKBONE_CKPT", "latest.pt"))
ap.add_argument("--out", default=os.path.join(os.environ.get("SEG_EVAL_OUT", "."), "mmtseg_eval_v3"))
ap.add_argument("--splits", default="val,test")
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--overlap", type=float, default=0.5)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--verify-patients", type=int, default=1,
                help="patients on which the fast path is checked against "
                     "the literal masked forward (0 = skip)")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--summary-only", action="store_true",
                help="no inference: rebuild the summary from per_patient_metrics.csv")
args = ap.parse_args()

SEED = 42
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
N_MOD, N_CLS = 4, 3
CH = (32, 64, 128, 256, 256) if not args.selftest else (4, 8, 8, 16, 16)
BOTTLENECK_DIM = CH[4]
ATTN_HEADS = 4 if not args.selftest else 2
MLP_RATIO = 2
REGIONS = ("WT", "TC", "ET")
BRATS_MAX_DIST = 373.13      # diagonal of 240x240x155 at 1 mm (BraTS)

ALL_COMBOS = []
for r in range(1, N_MOD + 1):
    for idxs in itertools.combinations(range(N_MOD), r):
        m = [0] * N_MOD
        for i in idxs:
            m[i] = 1
        ALL_COMBOS.append(tuple(m))
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
MODS = {k: "+".join(MODALITY_NAMES[i] for i in range(4) if k[i] == "1")
        for k in COMBO_KEYS}

# MMTSeg paper, BraTS 2018 — key order FLAIR, T1ce, T1, T2 (our convention)
PAPER_BAHD = {   # Table I (mm)
    "0001": (4.45, 9.06, 5.01), "0100": (7.15, 7.48, 4.49),
    "0010": (8.42, 14.24, 6.08), "1000": (2.77, 6.68, 3.92),
    "0101": (3.93, 4.80, 3.35), "0110": (6.45, 6.66, 3.64),
    "1010": (3.10, 6.97, 5.60), "0011": (4.89, 7.00, 5.67),
    "1001": (2.67, 5.65, 3.58), "1100": (3.11, 3.93, 2.57),
    "1110": (3.35, 4.08, 2.53), "1011": (2.85, 6.03, 2.93),
    "1101": (2.94, 3.53, 2.27), "0111": (3.34, 3.72, 2.49),
    "1111": (2.79, 3.86, 2.19)}
PAPER_BAHD_AVG = (4.14, 6.24, 3.75)      # Table I "Avg"
PAPER_DICE_AVG = (87.50, 72.58, 64.63)   # Table III (Mean of 15, %)


# ═════════════════════════════════════════════════════════════════════════════
# A. ARCHITECTURE — verbatim from the training / evaluation scripts
# ═════════════════════════════════════════════════════════════════════════════
def _try_import_mamba():
    try:
        import mamba_ssm  # noqa: F401
        return True
    except ImportError:
        pass
    if args.selftest or args.summary_only:
        return False
    print("  Installing mamba-ssm ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "mamba-ssm", "causal-conv1d"], capture_output=True)
    try:
        import mamba_ssm  # noqa: F401
        return True
    except ImportError:
        return False


MAMBA_OK = _try_import_mamba()
if MAMBA_OK:
    from mamba_ssm import Mamba as _MambaSSM

    def make_mamba(d_model, d_state=16, d_conv=4, expand=2):
        return _MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv,
                         expand=expand)
else:
    class _PurePyTorchMamba(nn.Module):
        def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
            super().__init__()
            self.d_inner = int(expand * d_model)
            self.d_state = d_state
            self.norm = nn.LayerNorm(d_model)
            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
            self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                    padding=d_conv - 1, groups=self.d_inner, bias=True)
            self.x_proj = nn.Linear(self.d_inner, d_state + d_state + self.d_inner,
                                    bias=False)
            self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
            A = torch.arange(1, d_state + 1, dtype=torch.float32)
            self.A_log = nn.Parameter(torch.log(A.unsqueeze(0).expand(self.d_inner, -1)))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        def _ssm(self, x):
            B, L, di = x.shape
            ds = self.d_state
            bcdt = self.x_proj(x)
            B_ssm, C_ssm = bcdt[..., :ds], bcdt[..., ds:2 * ds]
            dt = F.softplus(self.dt_proj(bcdt[..., 2 * ds:]))
            A = -torch.exp(self.A_log.float())
            dt4 = dt.unsqueeze(-1)
            dA = torch.exp(dt4 * A[None, None])
            dB = dt4 * B_ssm.unsqueeze(2)
            h = x.new_zeros(B, di, ds)
            ys = []
            for i in range(L):
                h = dA[:, i] * h + dB[:, i] * x[:, i].unsqueeze(-1)
                ys.append((h * C_ssm[:, i].unsqueeze(1)).sum(-1))
            return torch.stack(ys, dim=1) + self.D * x

        def forward(self, x):
            res = x
            x = self.norm(x)
            x1, z = self.in_proj(x).chunk(2, dim=-1)
            x1 = x1.transpose(1, 2)
            x1 = self.conv1d(x1)[..., :x1.shape[-1]]
            x1 = F.silu(x1).transpose(1, 2)
            return res + self.out_proj(self._ssm(x1) * F.silu(z))

    def make_mamba(d_model, d_state=16, d_conv=4, expand=2):
        return _PurePyTorchMamba(d_model, d_state, d_conv, expand)


def _conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True), nn.LeakyReLU(0.2, inplace=True),
        nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True), nn.LeakyReLU(0.2, inplace=True))


class Encoder3D(nn.Module):
    def __init__(self, in_ch, chs=CH):
        super().__init__()
        self.enc = nn.ModuleList([_conv_block(in_ch if i == 0 else chs[i - 1], chs[i])
                                  for i in range(5)])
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
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.conv = _conv_block(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class Decoder3D(nn.Module):
    def __init__(self, chs=CH, n_cls=N_CLS):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear",
                                             align_corners=False),
                                 _conv_block(chs[0], chs[0]))
        self.head = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())


class SegDecoder(nn.Module):
    def __init__(self, chs=CH, n_cls=N_CLS):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear",
                                             align_corners=False),
                                 _conv_block(chs[0], chs[0]))
        self.head_final = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())
        self.ds_heads = nn.ModuleList([nn.Sequential(nn.Conv3d(chs[3 - i], n_cls, 1),
                                                     nn.Sigmoid()) for i in range(4)])
        self.upsample_to_full = nn.Upsample(size=(128, 128, 128), mode="trilinear",
                                            align_corners=False)

    def forward(self, bottleneck, avg_skips):
        x5 = self.up5(bottleneck, avg_skips[4])
        x4 = self.up4(x5, avg_skips[3])
        x3 = self.up3(x4, avg_skips[2])
        x2 = self.up2(x3, avg_skips[1])
        x1 = self.up1(x2)
        final = self.head_final(x1)
        deep = [self.upsample_to_full(self.ds_heads[0](x5)),
                self.upsample_to_full(self.ds_heads[1](x4)),
                self.upsample_to_full(self.ds_heads[2](x3)),
                self.upsample_to_full(self.ds_heads[3](x2))]
        return final, deep

    def forward_final(self, bottleneck, avg_skips):
        """Same as forward() without the deep-supervision heads."""
        x5 = self.up5(bottleneck, avg_skips[4])
        x4 = self.up4(x5, avg_skips[3])
        x3 = self.up3(x4, avg_skips[2])
        x2 = self.up2(x3, avg_skips[1])
        return self.head_final(self.up1(x2))


class UFE(nn.Module):
    def __init__(self, d_model=BOTTLENECK_DIM, n_heads=ATTN_HEADS, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_ratio), nn.GELU(),
                                 nn.Linear(d_model * mlp_ratio, d_model))

    def forward(self, feat):
        B, C, H, W, D = feat.shape
        N = H * W * D
        x = feat.reshape(B, C, N).transpose(1, 2)
        x_ln = self.norm1(x)
        attn_out, _ = self.mhsa(x_ln, x_ln, x_ln)
        x = x + attn_out + self.mamba(x_ln)
        x = x + self.mlp(self.norm2(x))
        return x.transpose(1, 2).reshape(B, C, H, W, D)


class CMF(nn.Module):
    def __init__(self, d_model=BOTTLENECK_DIM, n_heads=ATTN_HEADS, n_mod=N_MOD):
        super().__init__()
        self.n_mod = n_mod
        self.norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)

    def forward(self, features, deltas):
        B, C, H, W, D = features[0].shape
        N = H * W * D
        seqs = [f.reshape(B, C, N).transpose(1, 2) * deltas[:, m].view(B, 1, 1)
                for m, f in enumerate(features)]
        x = torch.cat(seqs, dim=1)
        x_ln = self.norm(x)
        F_trans, _ = self.mhsa(x_ln, x_ln, x_ln)
        fused = (F_trans + self.mamba(x_ln)).reshape(B, self.n_mod, N, C).mean(dim=1)
        return fused.transpose(1, 2).reshape(B, C, H, W, D)


class MMTSeg(nn.Module):
    def __init__(self, chs=CH, n_mod=N_MOD, n_cls=N_CLS):
        super().__init__()
        self.n_mod = n_mod
        self.enc_M = Encoder3D(in_ch=n_mod, chs=chs)
        self.dec_M = Decoder3D(chs=chs, n_cls=n_cls)
        self.enc_m = nn.ModuleList([Encoder3D(in_ch=1, chs=chs) for _ in range(n_mod)])
        self.dec_m = nn.ModuleList([Decoder3D(chs=chs, n_cls=n_cls) for _ in range(n_mod)])
        self.ufe = nn.ModuleList([UFE(d_model=chs[4]) for _ in range(n_mod)])
        self.cmf = CMF(d_model=chs[4], n_mod=n_mod)
        self.seg_dec = SegDecoder(chs=chs, n_cls=n_cls)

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
    def forward_inference(self, xm_list, delta):
        """LITERAL path (as in the original evaluation script)."""
        sk_all, bt_all = [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            sk_all.append(sk)
            bt_all.append(bt)
        enh = [self.ufe[m](bt_all[m]) for m in range(self.n_mod)]
        seg, _ = self.seg_dec(self.cmf(enh, delta), self._avg_skips(sk_all, delta))
        return seg

    @torch.no_grad()
    def forward_all_subsets(self, xm_list, deltas):
        """FAST path: encoders + UFE once, CMF + decoder per subset.
        Exact: absent modalities enter only through delta-weighted sums."""
        sk_all, enh = [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            sk[0] = None                                  # 128^3 skip unused
            sk_all.append(sk)
            enh.append(self.ufe[m](bt))
            del bt
        outs = []
        for delta in deltas:
            denom = delta.sum(1).clamp(min=1.0)
            avg = [None]
            for l in range(1, 5):
                acc = sk_all[0][l].new_zeros(sk_all[0][l].shape)
                for m in range(self.n_mod):
                    if float(delta[0, m]) != 0.0:
                        acc = acc + sk_all[m][l] * delta[:, m].view(-1, 1, 1, 1, 1)
                avg.append(acc / denom.view(-1, 1, 1, 1, 1))
            outs.append(self.seg_dec.forward_final(self.cmf(enh, delta), avg))
            del avg
        return outs


# ═════════════════════════════════════════════════════════════════════════════
# B. SLIDING WINDOW (identical tiling to the original script)
# ═════════════════════════════════════════════════════════════════════════════
def _starts(n, p, stride):
    if n <= p:
        return [0]
    s = list(range(0, n - p + 1, stride))
    if s[-1] + p < n:
        s.append(n - p)
    return s


@torch.no_grad()
def sliding_all_subsets(model, x, device, patch, overlap):
    """x: (4,H,W,D) float32 numpy. Returns (15,3,H,W,D) probabilities (CPU)."""
    xt = torch.from_numpy(x).to(device)[None]               # (1,4,H,W,D)
    _, _, H, W, D = xt.shape
    ph, pw, pd = max(0, patch - H), max(0, patch - W), max(0, patch - D)
    if ph or pw or pd:
        xt = F.pad(xt, (0, pd, 0, pw, 0, ph))
    _, _, Hp, Wp, Dp = xt.shape
    stride = int(patch * (1 - overlap))
    deltas = [torch.tensor([c], dtype=torch.float32, device=device)
              for c in ALL_COMBOS]
    acc = torch.zeros((len(ALL_COMBOS), N_CLS, Hp, Wp, Dp), device=device)
    cnt = torch.zeros((1, 1, Hp, Wp, Dp), device=device)
    for sh in _starts(Hp, patch, stride):
        for sw in _starts(Wp, patch, stride):
            for sd in _starts(Dp, patch, stride):
                sl = (slice(sh, sh + patch), slice(sw, sw + patch), slice(sd, sd + patch))
                pl = [xt[:, m:m + 1][(slice(None), slice(None)) + sl] for m in range(N_MOD)]
                outs = model.forward_all_subsets(pl, deltas)
                for k, o in enumerate(outs):
                    acc[(k, slice(None)) + sl] += o[0].float()
                cnt[(0, 0) + sl] += 1.0
                del outs, pl
    acc /= cnt.clamp(min=1.0)
    return acc[:, :, :H, :W, :D].cpu().numpy()


@torch.no_grad()
def sliding_literal(model, x, combo, device, patch, overlap):
    """Original evaluation: masked input, one subset at a time."""
    xt = torch.from_numpy(x).to(device)[None]
    dlt = torch.tensor([combo], dtype=torch.float32, device=device)
    xm = [xt[:, m:m + 1] * dlt[:, m].view(1, 1, 1, 1, 1) for m in range(N_MOD)]
    _, _, H, W, D = xt.shape
    ph, pw, pd = max(0, patch - H), max(0, patch - W), max(0, patch - D)
    if ph or pw or pd:
        xm = [F.pad(v, (0, pd, 0, pw, 0, ph)) for v in xm]
    _, _, Hp, Wp, Dp = xm[0].shape
    stride = int(patch * (1 - overlap))
    acc = torch.zeros((1, N_CLS, Hp, Wp, Dp), device=device)
    cnt = torch.zeros_like(acc)
    for sh in _starts(Hp, patch, stride):
        for sw in _starts(Wp, patch, stride):
            for sd in _starts(Dp, patch, stride):
                sl = (slice(None), slice(None), slice(sh, sh + patch),
                      slice(sw, sw + patch), slice(sd, sd + patch))
                acc[sl] += model.forward_inference([v[sl] for v in xm], dlt).float()
                cnt[sl] += 1.0
    return (acc / cnt.clamp(min=1.0))[0, :, :H, :W, :D].cpu().numpy()


# ═════════════════════════════════════════════════════════════════════════════
# C. METRICS
# ═════════════════════════════════════════════════════════════════════════════
_STRUCT = generate_binary_structure(3, 1)


def region_masks(seg):
    return {"WT": seg > 0, "TC": np.isin(seg, (1, 4)), "ET": seg == 4}


def _crop(g, s):
    u = g | s
    idx = np.nonzero(u)
    sl = tuple(slice(max(0, int(i.min()) - 2), int(i.max()) + 3) for i in idx)
    gp = np.pad(g[sl], 2)          # pad so erosion/EDT never touch the box edge
    sp = np.pad(s[sl], 2)
    return gp, sp


def pair_metrics(g, s, spacing=(1.0, 1.0, 1.0)):
    """All metrics for one binary GT g and prediction s (bool arrays)."""
    ng, ns = int(g.sum()), int(s.sum())
    out = {"gt_vol": ng, "pred_vol": ns}
    if ng == 0 and ns == 0:
        out.update(status="TN", dice=1.0, hd95=0.0, bahd=0.0, ahd_voxel=0.0,
                   ahd_surface=0.0, assd=0.0)
        return out
    if ng == 0 or ns == 0:
        out.update(status="FP" if ng == 0 else "FN", dice=0.0,
                   hd95=BRATS_MAX_DIST, bahd=np.nan, ahd_voxel=np.nan,
                   ahd_surface=np.nan, assd=np.nan)
        return out
    gp, sp = _crop(g, s)
    inter = int((gp & sp).sum())
    dice = 2.0 * inter / (ng + ns)
    # voxel point sets (Aydin et al.; MMTSeg Eq. 16)
    d_to_g = distance_transform_edt(~gp, sampling=spacing)
    d_to_s = distance_transform_edt(~sp, sampling=spacing)
    s_to_g = float(d_to_g[sp].sum())      # StoG
    g_to_s = float(d_to_s[gp].sum())      # GtoS
    bahd = (g_to_s / ng + s_to_g / ng) / 2.0
    ahd_voxel = (g_to_s / ng + s_to_g / ns) / 2.0
    # surface distances (HD95, ASSD, previous v3 'bAHD')
    gs = gp ^ binary_erosion(gp, structure=_STRUCT, border_value=0)
    ss = sp ^ binary_erosion(sp, structure=_STRUCT, border_value=0)
    d1 = distance_transform_edt(~gs, sampling=spacing)[ss]   # pred surf -> GT surf
    d2 = distance_transform_edt(~ss, sampling=spacing)[gs]   # GT surf -> pred surf
    both = np.concatenate([d1, d2])
    out.update(status="overlap" if inter > 0 else "no-overlap", dice=dice,
               hd95=float(np.percentile(both, 95)), bahd=bahd,
               ahd_voxel=ahd_voxel,
               ahd_surface=(float(d1.mean()) + float(d2.mean())) / 2.0,
               assd=float(both.mean()))
    return out


def _metrics_job(job):
    combo, region, g, s = job
    r = pair_metrics(g, s)
    r.update(combo=combo, region=region)
    return r


# ═════════════════════════════════════════════════════════════════════════════
# D. SELF-TEST (CPU, tiny random model + synthetic volumes)
# ═════════════════════════════════════════════════════════════════════════════
def brute_force_check():
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        g = np.zeros((14, 13, 12), bool)
        s = np.zeros_like(g)
        g[rng.integers(2, 6):rng.integers(7, 12), rng.integers(2, 6):rng.integers(7, 11),
          rng.integers(2, 5):rng.integers(6, 10)] = True
        s[rng.integers(2, 6):rng.integers(7, 12), rng.integers(2, 6):rng.integers(7, 11),
          rng.integers(2, 5):rng.integers(6, 10)] = True
        s[rng.random(s.shape) < 0.03] = True
        G, S = np.argwhere(g), np.argwhere(s)
        D = cdist(G, S)
        GtoS, StoG = D.min(1).sum(), D.min(0).sum()
        ref_bahd = (GtoS / len(G) + StoG / len(G)) / 2
        ref_ahd = (GtoS / len(G) + StoG / len(S)) / 2
        gsurf = g ^ binary_erosion(g, structure=_STRUCT, border_value=0)
        ssurf = s ^ binary_erosion(s, structure=_STRUCT, border_value=0)
        Ds = cdist(np.argwhere(gsurf), np.argwhere(ssurf))
        both = np.concatenate([Ds.min(0), Ds.min(1)])
        r = pair_metrics(g, s)
        for a, b in ((r["bahd"], ref_bahd), (r["ahd_voxel"], ref_ahd),
                     (r["hd95"], np.percentile(both, 95)), (r["assd"], both.mean())):
            worst = max(worst, abs(a - b))
    print(f"  [selftest] metrics vs brute force: max abs diff = {worst:.2e}")
    assert worst < 1e-6
    e = np.zeros((8, 8, 8), bool)
    f = e.copy()
    f[2:4, 2:4, 2:4] = True
    assert pair_metrics(e, e)["dice"] == 1.0 and pair_metrics(e, e)["bahd"] == 0.0
    assert pair_metrics(e, f)["status"] == "FP" and np.isnan(pair_metrics(e, f)["bahd"])
    assert pair_metrics(f, e)["hd95"] == BRATS_MAX_DIST
    print("  [selftest] empty-mask conventions OK")


def make_synthetic(root, n=6):
    os.makedirs(os.path.join(root, "cases"), exist_ok=True)
    rng = np.random.default_rng(1)
    ids = [f"SYN_{i:02d}" for i in range(n)]
    for i, pid in enumerate(ids):
        x = rng.normal(0, 1, (4, 40, 36, 34)).astype(np.float32)
        seg = np.zeros((40, 36, 34), np.int64)
        seg[10:25, 10:24, 8:20] = 2
        seg[14:20, 14:20, 11:17] = 1
        if i % 3:
            seg[15:19, 15:19, 12:16] = 4
        np.savez_compressed(os.path.join(root, "cases", f"{pid}.npz"), x=x, seg=seg)
    with open(os.path.join(root, "split_lists.json"), "w") as f:
        json.dump({"train": [], "val": ids[:3], "test": ids[3:]}, f)


# ═════════════════════════════════════════════════════════════════════════════
# E. SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
METRICS = ("dice", "hd95", "bahd", "bahd_pen", "ahd_voxel", "ahd_surface", "assd")


def apply_et_rule(df, T):
    """Remove predicted ET when its volume < T voxels (BraTS post-processing)."""
    d = df.copy()
    hit = (d.region == "ET") & (d.pred_vol > 0) & (d.pred_vol < T)
    gt_empty = d.gt_vol == 0
    for m in ("bahd", "ahd_voxel", "ahd_surface", "assd"):
        d.loc[hit & gt_empty, m] = 0.0
        d.loc[hit & ~gt_empty, m] = np.nan
    d.loc[hit & gt_empty, ["dice", "hd95"]] = [1.0, 0.0]
    d.loc[hit & ~gt_empty, ["dice", "hd95"]] = [0.0, BRATS_MAX_DIST]
    d.loc[hit & gt_empty, "status"] = "TN"
    d.loc[hit & ~gt_empty, "status"] = "FN"
    d.loc[hit, "pred_vol"] = 0
    d["bahd_pen"] = d["bahd"].fillna(BRATS_MAX_DIST)
    return d


def mean15_boot(df, metric, region, n_boot, seed=SEED):
    """Point estimate and 95% CI of the Mean-15 (average over subsets of the
    per-subset mean over patients). Patients are the resampling unit."""
    sub = df[df.region == region].pivot_table(index="pid", columns="combo",
                                              values=metric, aggfunc="first")
    sub = sub.reindex(columns=COMBO_KEYS)
    A = sub.values.astype(float)
    point = float(np.nanmean(np.nanmean(A, axis=0)))
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    bs = []
    for _ in range(n_boot):
        B = A[rng.integers(0, n, n)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bs.append(np.nanmean(np.nanmean(B, axis=0)))
    return point, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def summarise(df, label, n_boot):
    rows = []
    for k in COMBO_KEYS:
        d = df[df.combo == k]
        r = {"set": label, "combo": k, "mods": MODS[k]}
        for reg in REGIONS:
            e = d[d.region == reg]
            r[f"{reg}_dice"] = 100 * e.dice.mean()
            r[f"{reg}_hd95"] = e.hd95.mean()
            r[f"{reg}_bahd"] = e.bahd.mean()
            r[f"{reg}_bahd_pen"] = e.bahd_pen.mean()
            r[f"{reg}_fail_pct"] = 100 * e.status.isin(["FP", "FN"]).mean()
        rows.append(r)
    per = pd.DataFrame(rows)
    mean_row = {"set": label, "combo": "MEAN15", "mods": ""}
    for reg in REGIONS:
        for m in ("dice", "hd95", "bahd", "bahd_pen"):
            p, lo, hi = mean15_boot(df, m, reg, n_boot)
            sc = 100 if m == "dice" else 1
            mean_row[f"{reg}_{m}"] = p * sc
            mean_row[f"{reg}_{m}_lo"] = lo * sc
            mean_row[f"{reg}_{m}_hi"] = hi * sc
        mean_row[f"{reg}_fail_pct"] = 100 * df[df.region == reg].status.isin(
            ["FP", "FN"]).mean()
    return pd.concat([per, pd.DataFrame([mean_row])], ignore_index=True)


def print_table(summ, title):
    print("\n" + "═" * 132)
    print(f"  {title}")
    print("═" * 132)
    print(f"  {'combo':<7}{'mods':<22}" + "".join(
        f"{r + ' Dice':>9}" for r in REGIONS) + "".join(
        f"{r + ' HD95':>9}" for r in REGIONS) + "".join(
        f"{r + ' bAHD':>9}" for r in REGIONS) + "".join(
        f"{r + ' fail':>8}" for r in REGIONS))
    for _, r in summ.iterrows():
        if r.combo == "MEAN15":
            print("  " + "─" * 128)
        print(f"  {r.combo:<7}{r.mods:<22}" + "".join(
            f"{r[f'{g}_dice']:>8.2f}%" for g in REGIONS) + "".join(
            f"{r[f'{g}_hd95']:>9.2f}" for g in REGIONS) + "".join(
            f"{r[f'{g}_bahd']:>9.3f}" for g in REGIONS) + "".join(
            f"{r[f'{g}_fail_pct']:>7.1f}%" for g in REGIONS))
    m = summ[summ.combo == "MEAN15"].iloc[0]
    print("\n  Mean-15 with 95% patient-bootstrap CI:")
    for g in REGIONS:
        print(f"    {g}: Dice {m[f'{g}_dice']:.2f}% [{m[f'{g}_dice_lo']:.2f}, "
              f"{m[f'{g}_dice_hi']:.2f}]   HD95 {m[f'{g}_hd95']:.2f} "
              f"[{m[f'{g}_hd95_lo']:.2f}, {m[f'{g}_hd95_hi']:.2f}] mm   bAHD "
              f"{m[f'{g}_bahd']:.3f} [{m[f'{g}_bahd_lo']:.3f}, "
              f"{m[f'{g}_bahd_hi']:.3f}] mm (defined cases)   bAHD penalised "
              f"{m[f'{g}_bahd_pen']:.2f} mm")


def paper_comparison(summ):
    m = summ[summ.combo == "MEAN15"].iloc[0]
    rows = []
    for i, g in enumerate(REGIONS):
        for metric, paper in (("dice", PAPER_DICE_AVG[i]), ("bahd", PAPER_BAHD_AVG[i])):
            lo, hi = m[f"{g}_{metric}_lo"], m[f"{g}_{metric}_hi"]
            better = (m[f"{g}_{metric}"] > paper) if metric == "dice" \
                else (m[f"{g}_{metric}"] < paper)
            rows.append({"region": g, "metric": metric, "paper": paper,
                         "ours": m[f"{g}_{metric}"], "ours_lo": lo, "ours_hi": hi,
                         "paper_outside_our_CI": not (lo <= paper <= hi),
                         "direction": "ours better" if better else "paper better"})
    per = []
    for _, r in summ[summ.combo != "MEAN15"].iterrows():
        pw = PAPER_BAHD[r.combo]
        per.append({"combo": r.combo, "mods": r.mods,
                    **{f"{g}_bahd_paper": pw[i] for i, g in enumerate(REGIONS)},
                    **{f"{g}_bahd_ours": r[f"{g}_bahd"] for g in REGIONS},
                    **{f"{g}_bahd_ours_pen": r[f"{g}_bahd_pen"] for g in REGIONS},
                    **{f"{g}_fail_pct": r[f"{g}_fail_pct"] for g in REGIONS}})
    return pd.DataFrame(rows), pd.DataFrame(per)


# ═════════════════════════════════════════════════════════════════════════════
# F. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.selftest:
        # never share a results folder with real runs (v3.0 bug: the self-test
        # wrote 6 synthetic patients into ./mmtseg_eval_v3, and the real run
        # resumed on top of them)
        args.out = args.out.rstrip("/") + "_selftest"
    os.makedirs(args.out, exist_ok=True)

    if args.selftest:
        brute_force_check()
        args.data_dir = os.path.join(args.out, "_synthetic")
        make_synthetic(args.data_dir)
        args.patch, args.n_boot = 32, 200
        model = MMTSeg().to(device).eval()
        ck_meta = {"ckpt": "random-init (selftest)", "epoch": None, "sha256": None}
    elif args.summary_only:
        model = None
        ck_meta = {"ckpt": args.ckpt, "epoch": None, "sha256": None}
        mp = os.path.join(args.out, "csv_meta.json")
        if os.path.exists(mp):
            with open(mp) as f:
                ck_meta.update(json.load(f))
    else:
        model = MMTSeg().to(device)
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)  # release: weights_only=False for torch>=2.6 (own checkpoint)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        ck_meta = {"ckpt": args.ckpt, "epoch": ck.get("epoch"),
                   "sha256": sha256(args.ckpt)}
        del ck
        print(f"  checkpoint epoch {ck_meta['epoch']}  sha256 "
              f"{ck_meta['sha256'][:16]}…  mamba_ssm={MAMBA_OK}")

    with open(os.path.join(args.data_dir, "split_lists.json")) as f:
        splits = json.load(f)
    want = [s.strip() for s in args.splits.split(",") if s.strip()]

    valid_pairs = {(sp, p) for sp in ("train", "val", "test")
                   for p in splits.get(sp, [])}
    csv_path = os.path.join(args.out, "per_patient_metrics.csv")
    meta_path = os.path.join(args.out, "csv_meta.json")
    done = set()
    if os.path.exists(csv_path) and not args.selftest:
        prev = pd.read_csv(csv_path, dtype={"combo": str, "pid": str})
        prev["combo"] = prev.combo.str.zfill(4)
        keep = np.array([(a, b) in valid_pairs
                         for a, b in zip(prev.split, prev.pid)], dtype=bool)
        foreign = prev.loc[~keep, "pid"].unique().tolist()
        if foreign:
            print(f"  [clean] dropping {len(foreign)} patient(s) that are not in "
                  f"split_lists.json: {foreign}")
            prev = prev[keep]
            prev.to_csv(csv_path, index=False)
        if os.path.exists(meta_path) and ck_meta.get("sha256"):
            with open(meta_path) as f:
                old = json.load(f)
            if old.get("sha256") and old["sha256"] != ck_meta["sha256"]:
                raise SystemExit(
                    f"  STOP: {csv_path} was computed with checkpoint "
                    f"{old['sha256'][:16]}…, current is "
                    f"{ck_meta['sha256'][:16]}…. Use another --out.")
        done = set(zip(prev.split, prev.pid))
        print(f"  resuming: {len(done)} (split, patient) pairs already done")
    elif os.path.exists(csv_path):
        os.remove(csv_path)
    if ck_meta.get("sha256") and not os.path.exists(meta_path):
        with open(meta_path, "w") as f:
            json.dump({k: ck_meta[k] for k in ("ckpt", "epoch", "sha256")}, f)
    if args.summary_only:
        want = []

    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    verified = 0
    t0 = time.time()
    for split in want:
        ids = splits.get(split, [])
        if args.limit:
            ids = ids[:args.limit]
        for i, pid in enumerate(ids):
            if (split, pid) in done:
                continue
            z = np.load(os.path.join(args.data_dir, "cases", f"{pid}.npz"))
            x, seg = z["x"].astype(np.float32), z["seg"].astype(np.int64)
            probs = sliding_all_subsets(model, x, device, args.patch, args.overlap)

            if verified < args.verify_patients:
                worst = 0.0
                for c in ((1, 1, 1, 1), (0, 1, 0, 0), (1, 0, 0, 1)):
                    lit = sliding_literal(model, x, c, device, args.patch, args.overlap)
                    worst = max(worst, float(np.abs(
                        lit - probs[ALL_COMBOS.index(c)]).max()))
                print(f"  [verify] fast vs literal masked forward on {pid}: "
                      f"max |Δp| = {worst:.2e}")
                assert worst < 1e-3, "fast path diverges from the literal path"
                verified += 1

            gtm = region_masks(seg)
            jobs = []
            for k, key in enumerate(COMBO_KEYS):
                pm = {"WT": probs[k, 0] >= 0.5, "TC": probs[k, 1] >= 0.5,
                      "ET": probs[k, 2] >= 0.5}
                for reg in REGIONS:
                    jobs.append((key, reg, gtm[reg], pm[reg]))
            del probs
            res = list(pool.map(_metrics_job, jobs, chunksize=3)) if pool \
                else [_metrics_job(j) for j in jobs]
            rows = pd.DataFrame(res)
            rows.insert(0, "pid", pid)
            rows.insert(0, "split", split)
            rows.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path),
                        index=False)
            del jobs, res, x, seg
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            el = time.time() - t0
            print(f"  [{split} {i + 1}/{len(ids)}] {pid}  {el / 60:.1f} min", flush=True)
    if pool:
        pool.shutdown()

    df = pd.read_csv(csv_path, dtype={"combo": str, "pid": str})
    df["combo"] = df.combo.str.zfill(4)
    # boolean ARRAY, not a list: df[[]] on an empty list selects zero columns
    df = df.loc[np.array([(a, b) in valid_pairs for a, b in zip(df.split, df.pid)],
                         dtype=bool)].copy()
    if df.empty:
        raise SystemExit(
            f"\n  STOP: {csv_path} holds no patients from {args.data_dir}/"
            f"split_lists.json — there are no results to summarise in this "
            f"folder. Run the evaluation here (python mmtseg_eval_v3.py), or "
            f"copy the per_patient_metrics.csv of your real run into {args.out}/ "
            f"and rerun with --summary-only.")
    df["bahd_pen"] = df["bahd"].fillna(BRATS_MAX_DIST)
    for sp in ("val", "test"):
        n_got, n_exp = df[df.split == sp].pid.nunique(), len(splits.get(sp, []))
        if n_got and n_got != n_exp and not args.limit:
            print(f"  [warn] {sp}: {n_got} patients in the results, "
                  f"{n_exp} in split_lists.json")

    meta = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), **ck_meta,
            "data_dir": args.data_dir, "patch": args.patch, "overlap": args.overlap,
            "threshold": 0.5, "n_boot": args.n_boot, "mamba_ssm": MAMBA_OK,
            "bahd_definition": "(GtoS/|G| + StoG/|G|)/2, voxel point sets "
                               "(MMTSeg Eq.16, Aydin et al. 2021)",
            "hd95_definition": "95th pct of symmetric surface distances "
                               "(6-connected surface); 373.13 mm if one side empty",
            "empty_conventions": "both empty: Dice 1, HD95 0, bAHD 0; one empty: "
                                 "Dice 0, HD95 373.13, bAHD undefined (reported "
                                 "as fail; bahd_pen = 373.13)"}

    # ── primary result: TEST, no post-processing ───────────────────────────
    if "test" in set(df.split):
        test = df[df.split == "test"]
        meta["n_test"] = int(test.pid.nunique())
        summ = summarise(test, "test_raw", args.n_boot)
        summ.to_csv(os.path.join(args.out, "summary_test.csv"), index=False)
        print_table(summ, f"TEST (n={meta['n_test']}) — no post-processing "
                          f"[PRIMARY]")
        comp, per = paper_comparison(summ)
        comp.to_csv(os.path.join(args.out, "paper_comparison.csv"), index=False)
        per.to_csv(os.path.join(args.out, "paper_comparison_per_subset.csv"),
                   index=False)
        print("\n  vs MMTSeg paper (BraTS 2018, Mean-15):")
        for _, r in comp.iterrows():
            print(f"    {r.region} {r.metric:<5} paper {r.paper:>7.2f}   ours "
                  f"{r.ours:>7.2f} [{r.ours_lo:.2f}, {r.ours_hi:.2f}]   "
                  f"{'paper OUTSIDE our CI' if r.paper_outside_our_CI else 'paper inside our CI'}"
                  f" ({r.direction})")

        print("\n  bAHD per subset (mm): paper Table I vs ours (paper-exact formula, "
              "defined cases)")
        print(f"  {'combo':<7}{'mods':<22}" + "".join(
            f"{g + ' paper':>10}{g + ' ours':>9}" for g in REGIONS))
        for _, r in per.iterrows():
            print(f"  {r.combo:<7}{r.mods:<22}" + "".join(
                f"{r[f'{g}_bahd_paper']:>10.2f}{r[f'{g}_bahd_ours']:>9.2f}"
                for g in REGIONS))
        print("\n  Definition sensitivity, Mean-15 over defined cases (mm):")
        for name, col in (("bAHD (paper Eq.16, voxels, /|G| twice)", "bahd"),
                          ("AHD, voxels, /|G| and /|S|  [old v1]", "ahd_voxel"),
                          ("AHD, surface voxels        [old v3]", "ahd_surface"),
                          ("ASSD (surface, pooled)", "assd"),
                          ("HD95 (BraTS, failures = 373.13)", "hd95")):
            vals = [test[test.region == g].groupby("combo")[col].mean().mean()
                    for g in REGIONS]
            print(f"    {name:<42}" + "".join(
                f"{g} {v:>7.3f}   " for g, v in zip(REGIONS, vals)))

        # ── secondary: ET post-processing, T chosen on VALIDATION only ─────
        if "val" in set(df.split):
            val = df[df.split == "val"]
            grid = [0] + list(range(50, 1001, 50)) + [1500, 2000]
            score = []
            for T in grid:
                v = apply_et_rule(val, T)
                score.append(v[v.region == "ET"].groupby("combo").dice.mean().mean())
            T_best = grid[int(np.argmax(score))]
            meta.update(et_rule_T=T_best, et_rule_val_dice=float(max(score)),
                        n_val=int(val.pid.nunique()))
            print(f"\n  ET post-processing: T = {T_best} voxels chosen on "
                  f"validation (n={meta['n_val']}, Mean-15 ET Dice "
                  f"{100 * max(score):.2f}% vs {100 * score[0]:.2f}% without)")
            summ_pp = summarise(apply_et_rule(test, T_best), "test_etpp", args.n_boot)
            summ_pp.to_csv(os.path.join(args.out, "summary_test_et_postproc.csv"),
                           index=False)
            print_table(summ_pp, f"TEST — ET post-processing T={T_best} "
                                 f"(chosen on val) [SECONDARY]")

    with open(os.path.join(args.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print(f"\n  -> {args.out}/  (per_patient_metrics.csv, summary_test.csv, "
          f"paper_comparison*.csv, run_meta.json)")


if __name__ == "__main__":
    main()
