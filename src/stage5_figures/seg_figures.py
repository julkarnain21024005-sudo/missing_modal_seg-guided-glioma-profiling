"""
═══════════════════════════════════════════════════════════════════════════════
Stage 1 (Modified-MMTSeg): ground truth vs predicted masks, 15 sequence subsets
═══════════════════════════════════════════════════════════════════════════════
One script for every cohort. The frozen Stage 1 checkpoint (the BraTS 2018
weights used by the proposed pipeline) is applied to N random patients per
cohort (default 10). Figure set i holds random patient i of each cohort, one
cohort per row.

    python seg_figures.py --check-paths         # show resolved folders, then stop
    python seg_figures.py                       # inference + figures
    python seg_figures.py --plot-only           # re-plot from the cache, no GPU
    python seg_figures.py --plot-only --pick BraTS18=<pid> EGD=<pid> UTSW=<pid> UPenn=<pid>
    python seg_figures.py --selftest            # CPU, tiny random network, synthetic data

Paths
  Defaults come from configs/paths.env (BACKBONE_CKPT, BRATS_PRE, EGD_PRE,
  UTSW_FULL, UPENN_PRE, FIG_OUT). Every path option accepts ~ and $HOME; on WSL,
  Windows paths (D:\\data\\... or D:/data/...) are converted to /mnt/d/data/....
  All folders are checked before anything runs; a missing one stops the run and
  folders with the same name under ~ are suggested.

Cohorts (rows, top to bottom)
  BraTS18  BraTS 2018 validation split (split_lists.json "val"), labels 1/2/4
  EGD      128^3 volumes given to Stage 2 (EGD_MMTSeg_Preprocessed); GT = whole tumor
  UTSW     UTSW_Preprocessed_v3 (full volumes, labels 1/2/3/4: TC = {1,3,4}, ET = {4})
  UPenn    UPenn-GBM (split_lists.json "test"), labels 1/2/4

Figure 1  figures/fig1_setNN.<fmt>   4 rows x 16 columns
  column 1      preprocessed FLAIR slice exactly as given to the network, GT filled;
                the white box marks the crop shown in columns 2-16
  columns 2-16  predicted mask of each sequence subset (paper table order), tumor
                crop only; dots above a column = sequences available to the network
Figure 2  figures/fig2_setNN.<fmt>   4 rows x 7 columns
  GT | worst | best | 1 sequence | 2 sequences | 3 sequences | ALL4 (subset named
  under each tile)
Regions: nested WT, TC, ET filled in bright colors (TC drawn over WT, ET over TC),
read from seg_full when the npz has it, else seg. A cohort with whole-tumor GT
only (EGD) shows its GT in the WT color. Dice values are written to the CSV files,
not to the figures.
  worst / best  = lowest / highest 3-D WT Dice among the 15 subsets
  1 / 2 / 3 seq = the subset with the median WT Dice among the subsets of that
                  size (lower median for an even count; ties: paper table order)

What is identical to mmtseg_eval_v3.py / mmtseg_external_seg.py
  architecture (verbatim), strict checkpoint load, fast 15-subset path (encoders
  + UFE once, CMF + decoder per subset; exact), sliding window 128^3 with overlap
  0.5 (a 128^3 volume is one window = the Stage 2 forward), threshold 0.5 per
  region channel (0 WT, 1 TC, 2 ET). The fast path was verified against the literal
  masked forward in the evaluation runs, so --verify is off by default.

Patient selection (reproducible, --seed 42)
  ids from the split (BraTS18, UPenn) or every cases/*.npz (EGD, UTSW), minus
  --exclude (EGD-0047: empty reference; BT0812/BT0848: misregistered UTSW
  references), shuffled once; patients with fewer than --min-gt-vox GT voxels
  are skipped. Raising --n keeps the first patients unchanged.

Display slice: through the largest GT whole-tumor cross-section; axial (last array
axis) by default. Axial, coronal and sagittal slices are all cached, so --plane
changes the view without new inference. Arrays are assumed LPS (i Left, j
Posterior, k Superior) as in mmtseg_external_seg.py and shown in radiological
view. If a cohort is stored differently, fix it with --orient COHORT=ops.
Tumor crop: GT plus every predicted component within --crop-reach pixels of it
(a distant false-positive speck would otherwise make the crop the whole brain);
pixels left out are counted in selection.csv (pred_px_outside_crop).

OUTPUT  --out (default ./seg_figures)
  cache/<cohort>/<pid>.npz   per plane: 4 inputs, GT labels, 15 predicted label maps
                             of the display slice; 3-D Dice; re-plot with --plot-only
  selection.json             chosen / skipped patients, label scheme per cohort
  selection.csv              per figure set and cohort: patient, slice, picked subsets
  dice_per_subset.csv        3-D Dice (WT, and TC/ET where the GT has them)
  run_meta.json              checkpoint path, epoch, SHA-256, settings
  figures/fig1_setNN, fig2_setNN
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import hashlib
import itertools
import json
import math
import glob
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

HOME = Path.home()
# defaults: the paths of configs/paths.env (source it first)
DEFAULT_PATHS = {
    "ckpt": os.environ.get("BACKBONE_CKPT", "latest.pt"),
    "brats": os.environ.get("BRATS_PRE", "brats2018_mmtseg_preprocessed_v2"),
    "egd": os.environ.get("EGD_PRE", "EGD_MMTSeg_Preprocessed"),
    "utsw": os.environ.get("UTSW_FULL", "UTSW_Preprocessed_v3"),   # full volumes, labels 1-4
    "upenn": os.environ.get("UPENN_PRE", "UPENN_Preprocessed_v2"),
}

ap = argparse.ArgumentParser(description=__doc__.split("\n")[2],
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt", default=DEFAULT_PATHS["ckpt"],
                help="Stage 1 checkpoint (the one behind the Stage 2 caches; compare "
                     "the printed SHA-256 with run_meta.json of the evaluations). "
                     "Default %(default)s")
ap.add_argument("--brats-dir", default=DEFAULT_PATHS["brats"], help="default %(default)s")
ap.add_argument("--egd-dir", default=DEFAULT_PATHS["egd"], help="default %(default)s")
ap.add_argument("--utsw-dir", default=DEFAULT_PATHS["utsw"], help="default %(default)s")
ap.add_argument("--upenn-dir", default=DEFAULT_PATHS["upenn"], help="default %(default)s")
ap.add_argument("--cohorts", nargs="+", default=["BraTS18", "EGD", "UTSW", "UPenn"],
                help="rows of both figures, top to bottom")
ap.add_argument("--ids", nargs="*", default=None,
                help="COHORT=SPEC to change where ids come from; SPEC = split:<key> "
                     "(split_lists.json), all (every cases/*.npz) or a .txt/.json/.csv "
                     "file. Defaults: BraTS18=split:val UPenn=split:test EGD=all UTSW=all")
ap.add_argument("--n", type=int, default=10, help="random patients per cohort")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--exclude", nargs="*", default=["EGD-0047", "BT0812", "BT0848"])
ap.add_argument("--min-gt-vox", type=int, default=1,
                help="skip patients whose GT whole tumor has fewer voxels")
ap.add_argument("--out", default=os.path.join(os.environ.get("FIG_OUT", "."), "segmentation"))
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--overlap", type=float, default=0.5)
ap.add_argument("--acc-device", default="auto", choices=["auto", "cuda", "cpu"],
                help="where the 15-subset probability buffer lives; auto = cpu when "
                     "the GPU has < 12 GB")
ap.add_argument("--verify", type=int, default=0,
                help="patients on which the fast path is checked against the literal "
                     "masked forward (0 = off)")
ap.add_argument("--plot-only", action="store_true", help="no inference: figures from cache/")
ap.add_argument("--refresh", action="store_true",
                help="ignore the cache and run every patient again")
ap.add_argument("--check-paths", action="store_true",
                help="print the resolved checkpoint and cohort folders, then stop")
ap.add_argument("--pick", nargs="*", default=None,
                help="COHORT=PID ... adds one figure set named 'custom' (a patient not "
                     "yet cached is run first, unless --plot-only)")
ap.add_argument("--plane", nargs="*", default=["axial"],
                help="display plane: axial | coronal | sagittal, or COHORT=plane for one "
                     "cohort. All three are cached, so this needs no new inference. "
                     "axial = slice along the last array axis")
ap.add_argument("--orient", nargs="*", default=None,
                help="COHORT=op,op,... applied in order to the displayed slice; ops: T "
                     "flipud fliplr rot90 rot180 rot270. Default T for axial and "
                     "T,flipud for coronal/sagittal (LPS arrays, radiological view)")
ap.add_argument("--crop-reach", type=int, default=10,
                help="the tumor crop covers the GT and every predicted component within "
                     "this many pixels of it; components farther away are left out of "
                     "the crop (still counted in Dice; listed in selection.csv). -1 = "
                     "include all predictions")
ap.add_argument("--bg", default="FLAIR", choices=["FLAIR", "T1ce", "T1", "T2"],
                help="sequence shown in column 1 and behind every mask (display only)")
ap.add_argument("--width", type=float, default=7.16,
                help="final width of figure 1 in inches (7.16 = full page width)")
ap.add_argument("--width2", type=float, default=7.16, help="final width of figure 2")
ap.add_argument("--dpi", type=int, default=600)
ap.add_argument("--fmt", default="png", choices=["png", "pdf", "tiff"])
ap.add_argument("--no-gt-contour", action="store_true",
                help="omit the GT whole-tumor boundary on the predicted masks")
ap.add_argument("--show-ids", action="store_true",
                help="patient id under the cohort name in figure 2 (figure 1 rows are too "
                     "short; ids are always in selection.csv)")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()


def wsl_path(p):
    """'~', $HOME and Windows paths ('E:\\a\\b', 'E:/a/b') -> WSL path '/mnt/e/a/b'.
    Surrounding quotes, as pasted from Explorer, are removed."""
    if p is None:
        return None
    p = str(p).strip().strip('"').strip("'")
    m = re.match(r"^([A-Za-z]):[\\/]*(.*)$", p)
    if m:
        p = f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    p = os.path.expandvars(os.path.expanduser(p))
    return os.path.normpath(p) if p else p


for _a in ("ckpt", "brats_dir", "egd_dir", "utsw_dir", "upenn_dir", "out"):
    setattr(args, _a, wsl_path(getattr(args, _a)))

SEED = 42
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
ABBR = ["F", "Tc", "T1", "T2"]
N_MOD, N_CLS = 4, 3
CH = (32, 64, 128, 256, 256) if not args.selftest else (4, 8, 8, 16, 16)
BOTTLENECK_DIM = CH[4]
ATTN_HEADS = 4 if not args.selftest else 2
MLP_RATIO = 2
REGIONS = ("WT", "TC", "ET")

# subsets in the paper's table order: 1-sequence, 2-, 3-, ALL4 (bits = F, Tc, T1, T2)
ALL_COMBOS = []
for r in range(1, N_MOD + 1):
    for idxs in itertools.combinations(range(N_MOD), r):
        m = [0] * N_MOD
        for i in idxs:
            m[i] = 1
        ALL_COMBOS.append(tuple(m))
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
assert COMBO_KEYS[:4] == ["1000", "0100", "0010", "0001"] and COMBO_KEYS[-1] == "1111"


def subset_name(key):
    """Paper naming: FLAIR, T1ce, T1, T2, F+Tc, ..., Tc+T1+T2, ALL4."""
    on = [i for i in range(4) if key[i] == "1"]
    if len(on) == 4:
        return "ALL4"
    if len(on) == 1:
        return MODALITY_NAMES[on[0]]
    return "+".join(ABBR[i] for i in on)


NAMES = {k: subset_name(k) for k in COMBO_KEYS}
SIZE = {k: k.count("1") for k in COMBO_KEYS}

DIR_FLAG = {"BraTS18": "--brats-dir", "EGD": "--egd-dir", "UTSW": "--utsw-dir",
            "UPenn": "--upenn-dir"}
COHORT_DEFAULTS = {
    "BraTS18": {"label": "BraTS-18", "dir": args.brats_dir, "ids": "split:val"},
    "EGD": {"label": "EGD", "dir": args.egd_dir, "ids": "all"},
    "UTSW": {"label": "UTSW", "dir": args.utsw_dir, "ids": "all"},
    "UPenn": {"label": "UPenn", "dir": args.upenn_dir, "ids": "split:test"},
}


def parse_kv(items, what):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"  STOP: {what} expects COHORT=VALUE, got '{it}'")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


# ═════════════════════════════════════════════════════════════════════════════
# A. ARCHITECTURE — verbatim from mmtseg_eval_v3.py / mmtseg_external_seg.py.
#    The pure-PyTorch Mamba fallback is the architecture-exact one from
#    mmtseg_multitask_heads.py (same parameter names and shapes as mamba_ssm,
#    so the real checkpoint loads with strict=True; only slower).
# ═════════════════════════════════════════════════════════════════════════════
try:
    from mamba_ssm import Mamba as _MambaSSM
    MAMBA_OK = True
except ImportError:
    MAMBA_OK = False

if MAMBA_OK:
    def make_mamba(d_model, d_state=16, d_conv=4, expand=2):
        return _MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
else:
    class _PurePyTorchMamba(nn.Module):
        """Reference implementation of mamba_ssm.Mamba (sequential scan)."""

        def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank=None):
            super().__init__()
            self.d_model = d_model
            self.d_state = d_state
            self.d_inner = int(expand * d_model)
            self.dt_rank = dt_rank if dt_rank is not None else math.ceil(d_model / 16)
            self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
            self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                    padding=d_conv - 1, groups=self.d_inner, bias=True)
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            A = torch.arange(1, d_state + 1, dtype=torch.float32)
            self.A_log = nn.Parameter(torch.log(A.unsqueeze(0).repeat(self.d_inner, 1)))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        def forward(self, hidden_states):
            B, L, _ = hidden_states.shape
            x, z = self.in_proj(hidden_states).chunk(2, dim=-1)
            x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L]).transpose(1, 2)
            dt, Bm, Cm = torch.split(self.x_proj(x),
                                     [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt))
            A = -torch.exp(self.A_log.float())
            h = x.new_zeros(B, self.d_inner, self.d_state)
            ys = []
            for t in range(L):
                dt_t = dt[:, t]
                h = (torch.exp(dt_t.unsqueeze(-1) * A) * h
                     + dt_t.unsqueeze(-1) * Bm[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1))
                ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
            y = torch.stack(ys, dim=1) + x * self.D
            return self.out_proj(y * F.silu(z))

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
            sk[0] = None                                  # full-resolution skip unused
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
# B. SLIDING WINDOW — verbatim from mmtseg_external_seg.py
# ═════════════════════════════════════════════════════════════════════════════
ACC_DEVICE = None      # set in main()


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
    xt = torch.from_numpy(x).to(device)[None]
    _, _, H, W, D = xt.shape
    ph, pw, pd = max(0, patch - H), max(0, patch - W), max(0, patch - D)
    if ph or pw or pd:
        xt = F.pad(xt, (0, pd, 0, pw, 0, ph))
    _, _, Hp, Wp, Dp = xt.shape
    stride = int(patch * (1 - overlap))
    deltas = [torch.tensor([c], dtype=torch.float32, device=device) for c in ALL_COMBOS]
    acc_dev = ACC_DEVICE or device
    acc = torch.zeros((len(ALL_COMBOS), N_CLS, Hp, Wp, Dp), device=acc_dev)
    cnt = torch.zeros((1, 1, Hp, Wp, Dp), device=acc_dev)
    for sh in _starts(Hp, patch, stride):
        for sw in _starts(Wp, patch, stride):
            for sd in _starts(Dp, patch, stride):
                sl = (slice(sh, sh + patch), slice(sw, sw + patch), slice(sd, sd + patch))
                pl = [xt[:, m:m + 1][(slice(None), slice(None)) + sl] for m in range(N_MOD)]
                outs = model.forward_all_subsets(pl, deltas)
                for k, o in enumerate(outs):
                    acc[(k, slice(None)) + sl] += o[0].float().to(acc_dev)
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
# C. DATA, LABELS, SELECTION
# ═════════════════════════════════════════════════════════════════════════════
def cohort_cfg(name):
    if name not in COHORT_DEFAULTS:
        raise SystemExit(f"  STOP: unknown cohort {name}; known: {list(COHORT_DEFAULTS)}")
    cfg = dict(COHORT_DEFAULTS[name])
    cfg["name"] = name
    cfg["dir"] = wsl_path(cfg["dir"])
    spec = IDS_OVERRIDE.get(name, cfg["ids"])
    cfg["ids"] = spec if spec == "all" or spec.startswith("split:") else wsl_path(spec)
    return cfg


def case_path(cfg, pid):
    return os.path.join(cfg["dir"], "cases", f"{pid}.npz")


def gt_array(z):
    """Raw label map: seg_full when the build stores it, else seg."""
    return (z["seg_full"] if "seg_full" in z.files else z["seg"]).astype(np.int64)


def list_ids(cfg):
    cdir = os.path.join(cfg["dir"], "cases")
    if not os.path.isdir(cdir):
        raise SystemExit(f"  STOP: {cdir} not found (set {DIR_FLAG[cfg['name']]})")
    have = sorted(f[:-4] for f in os.listdir(cdir)
                  if f.endswith(".npz") and not f.startswith("."))
    spec = cfg["ids"]
    if spec == "all":
        return have
    if spec.startswith("split:"):
        key = spec.split(":", 1)[1]
        sp = os.path.join(cfg["dir"], "split_lists.json")
        if not os.path.exists(sp):
            raise SystemExit(f"  STOP: {sp} not found for {cfg['name']} ({spec})")
        splits = json.load(open(sp))
        if key not in splits:
            raise SystemExit(f"  STOP: '{key}' not in {sp}; keys: {list(splits)}")
        ids = list(splits[key])
    elif spec.endswith(".json"):
        v = json.load(open(spec))
        ids = v if isinstance(v, list) else [i for vv in v.values() for i in vv]
    elif spec.endswith(".csv"):
        d = pd.read_csv(spec, dtype=str)
        col = next((c for c in ("patient_id", "pid", "Subject ID") if c in d), d.columns[0])
        ids = d[col].str.strip().tolist()
    else:
        ids = [l.split()[0] for l in open(spec) if l.strip() and not l.lstrip().startswith("#")]
    miss = [i for i in ids if i not in set(have)]
    if miss:
        print(f"  [warn] {cfg['name']}: {len(miss)} listed ids have no npz: {miss[:5]}")
    return [i for i in ids if i in set(have)]


def detect_scheme(cfg, ids, n_scan=40):
    """Cohort-level label reading (as in mmtseg_external_seg.py).
    brats13 (label 4 present; BraTS 2018, UPenn, UTSW full build): TC = {1,3,4},
    ET = {4}. brats23 (only 3): TC = {1,3}, ET = {3}. Binary masks: WT only."""
    vals, n_multi = set(), 0
    step = max(1, len(ids) // n_scan)
    for pid in ids[::step][:n_scan]:
        with np.load(case_path(cfg, pid)) as z:
            u = set(np.unique(gt_array(z)).tolist()) - {0}
        n_multi += int(max(u, default=0) > 1)
        vals |= u
    if vals - {1, 2, 3, 4}:
        raise SystemExit(f"  STOP: {cfg['name']}: unexpected label values "
                         f"{sorted(vals - {1, 2, 3, 4})}")
    if n_multi == 0:
        return {"full": False, "tc": None, "et": None, "values": sorted(vals),
                "scheme": "wt-only"}
    if 4 in vals or 3 not in vals:
        return {"full": True, "tc": [1, 3, 4], "et": [4], "values": sorted(vals),
                "scheme": "brats13"}
    return {"full": True, "tc": [1, 3], "et": [3], "values": sorted(vals),
            "scheme": "brats23"}


def gt_regions(lab, conv):
    m = {"WT": lab > 0}
    if conv["full"]:
        m["TC"] = np.isin(lab, conv["tc"])
        m["ET"] = np.isin(lab, conv["et"])
    return m


def gt_display(m, conv):
    """Display codes: 2 ED (WT), 1 tumor core, 4 ET; 9 = whole tumor only."""
    d = np.zeros(m["WT"].shape, np.uint8)
    if not conv["full"]:
        d[m["WT"]] = 9
        return d
    d[m["WT"]] = 2
    d[m["TC"]] = 1
    d[m["ET"]] = 4
    return d


def regions_to_label(wt, tc, et):
    lab = np.zeros(wt.shape, np.uint8)
    lab[wt] = 2
    lab[tc] = 1
    lab[et] = 4
    return lab


def select_patients(cfg):
    """Reproducible random order; walk it until n patients with a non-empty GT."""
    ids = list_ids(cfg)
    excl = set(args.exclude or [])
    pool = [p for p in ids if p not in excl]
    order = [str(p) for p in np.random.default_rng(args.seed).permutation(pool)]
    chosen, skipped = [], []
    for pid in order:
        if len(chosen) == args.n:
            break
        with np.load(case_path(cfg, pid)) as z:
            nwt = int((gt_array(z) > 0).sum())
        if nwt < args.min_gt_vox:
            skipped.append({"pid": pid, "gt_wt_vox": nwt})
            continue
        chosen.append(pid)
    if len(chosen) < args.n:
        print(f"  [warn] {cfg['name']}: only {len(chosen)} eligible patients")
    return {"chosen": chosen, "skipped": skipped, "n_listed": len(ids),
            "n_pool": len(pool), "excluded_present": sorted(excl & set(ids)),
            "ids_source": cfg["ids"], "dir": cfg["dir"]}


def same_name_folders(path, limit=5):
    """Folders called like `path` under ~ (3 levels), the working folder (2) and
    $WORK_ROOT (3): suggestions only, never used automatically."""
    name = os.path.basename(path.rstrip("/"))
    roots = [(str(HOME), 3), (os.getcwd(), 2), (os.environ.get("WORK_ROOT", ""), 3)]
    found = []
    for root, depth in roots:
        if not os.path.isdir(root):
            continue
        for d in range(depth + 1):
            pat = os.path.join(root, *(["*"] * d), name)
            found += [f for f in glob.glob(pat) if os.path.isdir(os.path.join(f, "cases"))]
    out = []
    for f in found:
        f = os.path.normpath(f)
        if f not in out and f != os.path.normpath(path):
            out.append(f)
    return out[:limit]


def check_paths(need_ckpt):
    """Resolve and test every input before any work; stop with the flags to set."""
    print("  Paths (WSL):")
    problems = []
    if need_ckpt:
        ok = os.path.isfile(args.ckpt)
        print(f"    {'checkpoint':<10} {'ok' if ok else 'MISSING':<8} {args.ckpt}")
        if not ok:
            problems.append(("--ckpt <file>", args.ckpt, []))
    for c in args.cohorts:
        cfg = cohort_cfg(c)
        d = cfg["dir"]
        if not os.path.isdir(os.path.join(d, "cases")):
            what = "no cases/" if os.path.isdir(d) else "MISSING"
            print(f"    {c:<10} {what:<8} {d}")
            problems.append((DIR_FLAG[c] + " <folder>", d, same_name_folders(d)))
            continue
        n = sum(1 for f in os.listdir(os.path.join(d, "cases")) if f.endswith(".npz"))
        note = f"{n} cases"
        if cfg["ids"].startswith("split:"):
            sp = os.path.join(d, "split_lists.json")
            if not os.path.exists(sp):
                print(f"    {c:<10} {'no split':<8} {d}")
                problems.append((DIR_FLAG[c] + " <folder>  (split_lists.json missing; "
                                 f"or --ids {c}=all)", d, []))
                continue
            note += f", {cfg['ids']}"
        elif cfg["ids"] != "all" and not os.path.isfile(cfg["ids"]):
            problems.append((f"--ids {c}=<file>", cfg["ids"], []))
        print(f"    {c:<10} {'ok':<8} {d}  ({note})")
    print(f"    {'output':<10} {'':<8} {os.path.abspath(args.out)}")
    if problems:
        msg = ["  STOP: fix these paths (one line in Jupyter, ~ is allowed):"]
        for flag, p, sug in problems:
            msg.append(f"    {flag}    (not found: {p})")
            msg += [f"        found with the same name: {f}" for f in sug]
        raise SystemExit("\n".join(msg))


def dice(g, s):
    ng, ns = int(g.sum()), int(s.sum())
    if ng == 0 and ns == 0:
        return 1.0
    if ng == 0 or ns == 0:
        return 0.0
    return 2.0 * int((g & s).sum()) / (ng + ns)


# ═════════════════════════════════════════════════════════════════════════════
# D. INFERENCE → per-patient slice cache
# ═════════════════════════════════════════════════════════════════════════════
def mock_probs(gt_m, rng):
    """SELFTEST ONLY: plausible masks from the GT, worse with fewer sequences, so
    the layout can be judged. Never used outside --selftest."""
    from scipy.ndimage import binary_dilation, binary_erosion, shift
    wt = gt_m["WT"]
    tc = gt_m.get("TC", binary_erosion(wt, iterations=3))
    et = gt_m.get("ET", tc & ~binary_erosion(tc, iterations=1))
    out = np.zeros((15, 3) + wt.shape, np.float32)
    for k, key in enumerate(COMBO_KEYS):
        q = SIZE[key] + (1 if key[1] == "1" else 0)     # T1ce helps, as in the data
        d = rng.integers(-1, 2, size=3) * (5 - q)
        regs = []
        for r in (wt, tc, et):
            r2 = shift(r.astype(float), d, order=0) > 0.5
            r2 = binary_dilation(r2, iterations=1) if q % 2 else binary_erosion(r2)
            if q <= 2:
                r2 &= rng.random(r2.shape) > 0.15
            regs.append(r2)
        out[k] = np.stack(regs).astype(np.float32)
    return out


def run_patient(model, device, cfg, conv, pid, sha, verify):
    with np.load(case_path(cfg, pid)) as z:
        x = z["x"].astype(np.float32)
        lab = gt_array(z)
    assert x.ndim == 4 and x.shape[0] == 4 and x.shape[1:] == lab.shape, (pid, x.shape)
    gt_m = gt_regions(lab, conv)
    probs = sliding_all_subsets(model, x, device, args.patch, args.overlap)
    if verify:
        worst = 0.0
        for c in ((1, 1, 1, 1), (0, 1, 0, 0), (1, 0, 0, 1)):
            lit = sliding_literal(model, x, c, device, args.patch, args.overlap)
            worst = max(worst, float(np.abs(lit - probs[ALL_COMBOS.index(c)]).max()))
        print(f"    [verify] fast vs literal masked forward on {pid}: max |dp| = {worst:.2e}")
        assert worst < 1e-3, "fast path diverges from the literal path"
    if args.selftest:
        import zlib
        probs = mock_probs(gt_m, np.random.default_rng(zlib.crc32(pid.encode())))
    pred = probs >= 0.5                                   # threshold of every metric
    del probs

    rows = []
    for k, key in enumerate(COMBO_KEYS):
        r = {"cohort": cfg["name"], "pid": pid, "combo": key, "subset": NAMES[key],
             "n_seq": SIZE[key], "wt_dice": dice(gt_m["WT"], pred[k, 0]),
             "wt_pred_vox": int(pred[k, 0].sum()), "wt_gt_vox": int(gt_m["WT"].sum())}
        if conv["full"]:
            r["tc_dice"] = dice(gt_m["TC"], pred[k, 1])
            r["et_dice"] = dice(gt_m["ET"], pred[k, 2])
        rows.append(r)

    # one slice per plane through the largest GT whole-tumor cross-section
    gtd = gt_display(gt_m, conv)
    arrays = {}
    for axis, plane in PLANE_AXIS.items():
        other = tuple(a for a in range(3) if a != axis)
        k = int(gt_m["WT"].sum(other).argmax())
        arrays[f"bg_{plane}"] = np.take(x, k, axis=axis + 1).astype(np.float16)
        arrays[f"gt_{plane}"] = np.take(gtd, k, axis=axis)
        arrays[f"pred_{plane}"] = np.stack([regions_to_label(
            *(np.take(pred[j, r], k, axis=axis) for r in range(3))) for j in range(15)])
        arrays[f"k_{plane}"] = k
    path = os.path.join(args.out, "cache", cfg["name"], f"{pid}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, dice=json.dumps(rows), shape=np.array(x.shape[1:]),
                        full=conv["full"], sha=str(sha), data_dir=cfg["dir"],
                        scheme=conv["scheme"], **arrays)
    os.replace(tmp, path)
    return rows


PLANE_AXIS = {2: "axial", 1: "coronal", 0: "sagittal"}     # array axis -> plane


def load_cache(cohort, pid):
    p = os.path.join(args.out, "cache", cohort, f"{pid}.npz")
    if not os.path.exists(p):
        return None
    pl = PLANE.get(cohort, PLANE.get("*", "axial"))
    with np.load(p, allow_pickle=False) as z:
        return {"bg": z[f"bg_{pl}"].astype(np.float32), "gt": z[f"gt_{pl}"],
                "pred": z[f"pred_{pl}"], "k": int(z[f"k_{pl}"]), "plane": pl,
                "rows": json.loads(str(z["dice"])), "full": bool(z["full"]),
                "sha": str(z["sha"]), "pid": pid, "cohort": cohort,
                "data_dir": str(z["data_dir"]) if "data_dir" in z.files else None,
                "scheme": str(z["scheme"]) if "scheme" in z.files else None}


# ═════════════════════════════════════════════════════════════════════════════
# E. FIGURES
# ═════════════════════════════════════════════════════════════════════════════
# brighter versions of the Okabe-Ito blue / vermillion / yellow; whole-tumor-only GT
# uses the WT color, so the figures show exactly three regions
C_WT, C_TC, C_ET = "#1EC8FF", "#FF4D1A", "#FFE81A"
ALPHA = 0.72
OPS = {"T": lambda a: a.T, "flipud": lambda a: a[::-1], "fliplr": lambda a: a[:, ::-1],
       "rot90": lambda a: np.rot90(a, 1), "rot180": lambda a: np.rot90(a, 2),
       "rot270": lambda a: np.rot90(a, 3)}


def orient(a, cohort, plane):
    """LPS arrays (i Left, j Posterior, k Superior) -> radiological display, as in
    mmtseg_external_seg.py: axial a.T, coronal/sagittal a.T flipped (superior up)."""
    for op in ORIENT.get(cohort, ["T"] if plane == "axial" else ["T", "flipud"]):
        a = OPS[op](a)
    return np.ascontiguousarray(a)


def label_rgba(lab):
    from matplotlib.colors import to_rgba
    out = np.zeros(lab.shape + (4,), np.float32)
    for v, c in ((2, C_WT), (9, C_WT), (1, C_TC), (4, C_ET)):
        out[lab == v] = to_rgba(c, ALPHA)
    return out


def bbox(mask):
    r, c = np.nonzero(mask)
    return int(r.min()), int(r.max()) + 1, int(c.min()), int(c.max()) + 1


def square_box(box, pad):
    """Square box around (r0,r1,c0,c1) with padding; may extend past the image
    (crop_pad fills with zeros), so every tile is square and the same scale."""
    r0, r1, c0, c1 = box
    side = max(r1 - r0, c1 - c0) + 2 * pad
    rc, cc = (r0 + r1) / 2.0, (c0 + c1) / 2.0
    R0, C0 = int(round(rc - side / 2.0)), int(round(cc - side / 2.0))
    return R0, R0 + side, C0, C0 + side


def crop_pad(a, box):
    r0, r1, c0, c1 = box
    out = np.zeros((r1 - r0, c1 - c0) + a.shape[2:], a.dtype)
    rs, re = max(r0, 0), min(r1, a.shape[0])
    cs, ce = max(c0, 0), min(c1, a.shape[1])
    if rs < re and cs < ce:
        out[rs - r0:re - r0, cs - c0:ce - c0] = a[rs:re, cs:ce]
    return out


def prepare(c):
    """Oriented display arrays, crop boxes and window for one cached patient."""
    from scipy.ndimage import binary_dilation, label as cc_label
    co, pl = c["cohort"], c["plane"]
    bi = MODALITY_NAMES.index(args.bg)
    bg = orient(c["bg"][bi], co, pl)
    brain = orient(np.any(c["bg"] != 0, axis=0), co, pl)
    gt = orient(c["gt"], co, pl)
    pred = np.stack([orient(p, co, pl) for p in c["pred"]])
    nz = bg[brain & (bg != 0)]
    lo, hi = (np.percentile(nz, [1, 99.5]) if nz.size > 20 else (bg.min(), bg.max() + 1e-6))
    bbox_brain = square_box(bbox(brain if brain.any() else np.ones_like(brain)), pad=2)
    # tumor crop: GT + predicted components touching the GT (dilated by --crop-reach);
    # a distant false-positive speck would otherwise turn the crop into the whole brain
    gtw, predu = gt > 0, (pred > 0).any(0)
    if args.crop_reach < 0:
        region = gtw | predu
    else:
        near = binary_dilation(gtw, iterations=args.crop_reach) if args.crop_reach else gtw
        cc, _ = cc_label(predu)
        ids = np.unique(cc[near & predu])
        region = gtw | np.isin(cc, ids[ids > 0])
    b = bbox(region)
    side = max(b[1] - b[0], b[3] - b[2])
    bbox_tum = square_box(b, pad=max(3, int(round(0.12 * side))))
    outside = int(predu.sum() - crop_pad(predu, bbox_tum).sum())
    rows = {r["combo"]: r for r in c["rows"]}
    return {"bg": bg, "gt": gt, "pred": pred, "lo": float(lo), "hi": float(hi),
            "brain_box": bbox_brain, "tum_box": bbox_tum, "rows": rows,
            "gt_wt": gtw, "pred_px_outside_crop": outside}


def draw_tile(ax, P, lab, box, contour):
    import matplotlib.patheffects as pe
    bg = crop_pad(P["bg"], box)
    ax.imshow(bg, cmap="gray", vmin=P["lo"], vmax=P["hi"], interpolation="nearest")
    ax.imshow(label_rgba(crop_pad(lab, box)), interpolation="nearest")
    g = crop_pad(P["gt_wt"], box)
    if contour and g.any() and not g.all():
        cs = ax.contour(g.astype(float), levels=[0.5], colors="white", linewidths=0.5)
        for coll in getattr(cs, "collections", [cs]):
            coll.set_path_effects([pe.Stroke(linewidth=1.1, foreground="black"),
                                   pe.Normal()])
    h, w = bg.shape
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def pick_subsets(rows):
    """worst/best of the 15 and the (lower) median of each subset size, by 3-D WT
    Dice; ties broken by the paper table order (COMBO_KEYS)."""
    d = {k: rows[k]["wt_dice"] for k in COMBO_KEYS}
    order = {k: i for i, k in enumerate(COMBO_KEYS)}
    worst = min(COMBO_KEYS, key=lambda k: (d[k], order[k]))
    best = min(COMBO_KEYS, key=lambda k: (-d[k], order[k]))
    med = {}
    for s in (1, 2, 3):
        g = sorted([k for k in COMBO_KEYS if SIZE[k] == s], key=lambda k: (d[k], order[k]))
        med[s] = g[(len(g) - 1) // 2]
    return {"worst": worst, "best": best, "med1": med[1], "med2": med[2],
            "med3": med[3], "all4": "1111"}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.dpi": args.dpi, "figure.dpi": 100})
    return plt


def legend_handles():
    """The three regions only; cohorts and the GT boundary go in the caption."""
    from matplotlib.patches import Patch
    return [Patch(facecolor=C_WT, alpha=ALPHA, label="Whole tumor (WT)"),
            Patch(facecolor=C_TC, alpha=ALPHA, label="Tumor core (TC)"),
            Patch(facecolor=C_ET, alpha=ALPHA, label="Enhancing tumor (ET)")]


def check_layout(fig, path):
    """Warn about overlapping or clipped text (the figure is drawn at its final size)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    from matplotlib.text import Text
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
    bad = []
    for i in range(len(boxes)):
        a = boxes[i][1]
        if a.x0 < fb.x0 - 1 or a.x1 > fb.x1 + 1 or a.y0 < fb.y0 - 1 or a.y1 > fb.y1 + 1:
            bad.append(f"outside: '{boxes[i][0]}'")
        for j in range(i + 1, len(boxes)):
            b = boxes[j][1]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5:
                bad.append(f"overlap: '{boxes[i][0]}' / '{boxes[j][0]}'")
    if bad:
        print(f"    [layout] {os.path.basename(path)}: " + "; ".join(bad[:6]))
    return bad


def fig1(set_rows, path):
    """rows = cohorts; col 1 input + GT, cols 2-16 the 15 subsets (tumor crop)."""
    plt = setup_mpl()
    from matplotlib.patches import Rectangle
    n = len(set_rows)
    W = args.width
    LEFT, RIGHT, TOP, HEAD, HGAP = 0.20, 0.36, 0.03, 0.46, 0.03
    ROWGAP, LEG, BOT = 0.04, 0.20, 0.03
    gap, ggap, gap1 = 0.025, 0.07, 0.06
    R1 = 1.3                                          # column 1 is 1.3 tiles wide
    t = (W - LEFT - RIGHT - gap1 - 11 * gap - 3 * ggap) / (15.0 + R1)
    c1 = R1 * t
    H = TOP + HEAD + HGAP + n * c1 + (n - 1) * ROWGAP + 0.06 + LEG + BOT
    fig = plt.figure(figsize=(W, H))

    def add_ax(x, y, w, h):                           # inches, y from the top
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    xs, x = [], LEFT + c1 + gap1                      # left edge of every subset tile
    for j, key in enumerate(COMBO_KEYS):
        xs.append(x)
        nxt = COMBO_KEYS[j + 1] if j + 1 < 15 else None
        x += t + (ggap if nxt and SIZE[nxt] != SIZE[key] else gap)
    x_end = xs[-1] + t

    # header: dots = sequences available to the network for that column
    hy = [TOP + HEAD - 0.056 - (3 - r) * 0.112 for r in range(4)]   # FLAIR on top
    hax = add_ax(0, 0, W, H)
    hax.set_xlim(0, W)
    hax.set_ylim(H, 0)
    hax.set_axis_off()
    for j, key in enumerate(COMBO_KEYS):
        cx = xs[j] + t / 2
        for r in range(4):
            on = key[r] == "1"
            hax.scatter([cx], [hy[r]], s=11, marker="o", linewidths=0.6,
                        facecolors="#1a1a1a" if on else "white",
                        edgecolors="#1a1a1a" if on else "#8c8c8c", zorder=3)
    for r in range(4):
        hax.text(x_end + 0.05, hy[r], MODALITY_NAMES[r], ha="left", va="center", fontsize=7)
    hax.text(LEFT + c1 / 2, TOP + HEAD, f"{args.bg}\n+ GT", ha="center", va="bottom",
             fontsize=7, linespacing=1.1)

    for i, c in enumerate(set_rows):
        P = prepare(c)
        y0 = TOP + HEAD + HGAP + i * (c1 + ROWGAP)
        yt = y0 + (c1 - t) / 2                        # subset tiles centred in the row
        lab = COHORT_DEFAULTS[c["cohort"]]["label"]
        hax.text(LEFT * 0.5, y0 + c1 / 2, lab, rotation=90, ha="center",
                 va="center", fontsize=7.5, linespacing=1.1)
        ax = add_ax(LEFT, y0, c1, c1)                  # column 1: input as seen + GT
        draw_tile(ax, P, P["gt"], P["brain_box"], contour=False)
        R0, _, C0, _ = P["brain_box"]
        r0, r1, cc0, cc1 = P["tum_box"]
        ax.add_patch(Rectangle((cc0 - C0 - 0.5, r0 - R0 - 0.5), cc1 - cc0, r1 - r0,
                               fill=False, ec="white", lw=0.6))
        for j, key in enumerate(COMBO_KEYS):
            ax = add_ax(xs[j], yt, t, t)
            draw_tile(ax, P, P["pred"][j], P["tum_box"], contour=not args.no_gt_contour)
    fig.legend(handles=legend_handles(), loc="lower center",
               bbox_to_anchor=(0.5, BOT / H), ncol=3, frameon=False, fontsize=7,
               handlelength=1.4, handletextpad=0.5, columnspacing=1.4)
    check_layout(fig, path)
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)


def fig2(set_rows, path):
    """rows = cohorts; GT | worst | best | 1 | 2 | 3 sequences | ALL4 (tumor crop)."""
    plt = setup_mpl()
    n = len(set_rows)
    W = args.width2
    LEFT = 0.34 if args.show_ids else 0.20
    RIGHT, TOP, HEAD, HGAP = 0.04, 0.03, 0.15, 0.03
    LAB, ROWGAP, LEG, BOT = 0.13, 0.05, 0.20, 0.03
    gap, gap1 = 0.05, 0.10
    t = (W - LEFT - RIGHT - gap1 - 5 * gap) / 7.0
    H = TOP + HEAD + HGAP + n * (t + LAB) + (n - 1) * ROWGAP + 0.06 + LEG + BOT
    fig = plt.figure(figsize=(W, H))

    def add_ax(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    cols = [("GT", None), ("Worst", "worst"), ("Best", "best"), ("1 sequence", "med1"),
            ("2 sequences", "med2"), ("3 sequences", "med3"), ("ALL4", "all4")]
    xs = [LEFT] + [LEFT + t + gap1 + j * (t + gap) for j in range(6)]
    hax = add_ax(0, 0, W, H)
    hax.set_xlim(0, W)
    hax.set_ylim(H, 0)
    hax.set_axis_off()
    for j, (title, _) in enumerate(cols):
        hax.text(xs[j] + t / 2, TOP + HEAD, title, ha="center", va="bottom", fontsize=8)
    picks_out = []
    for i, c in enumerate(set_rows):
        P = prepare(c)
        picks = pick_subsets(P["rows"])
        picks_out.append(picks)
        y0 = TOP + HEAD + HGAP + i * (t + LAB + ROWGAP)
        lab = COHORT_DEFAULTS[c["cohort"]]["label"]
        if args.show_ids:
            lab += f"\n{c['pid']}"
        hax.text(LEFT * 0.5, y0 + t / 2, lab, rotation=90, ha="center", va="center",
                 fontsize=8 if not args.show_ids else 7, linespacing=1.15)
        for j, (_, which) in enumerate(cols):
            ax = add_ax(xs[j], y0, t, t)
            if which is None:
                draw_tile(ax, P, P["gt"], P["tum_box"], contour=False)
                continue
            key = picks[which]
            draw_tile(ax, P, P["pred"][COMBO_KEYS.index(key)], P["tum_box"],
                      contour=not args.no_gt_contour)
            if which != "all4":
                hax.text(xs[j] + t / 2, y0 + t + 0.015, NAMES[key], ha="center",
                         va="top", fontsize=7)
    fig.legend(handles=legend_handles(), loc="lower center",
               bbox_to_anchor=(0.5, BOT / H), ncol=3, frameon=False, fontsize=7,
               handlelength=1.4, handletextpad=0.5, columnspacing=1.4)
    check_layout(fig, path)
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    return picks_out


# ═════════════════════════════════════════════════════════════════════════════
# F. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_model(path, device):
    try:
        ck = torch.load(path, map_location=device)
    except Exception:
        ck = torch.load(path, map_location=device, weights_only=False)
    state = ck
    if isinstance(ck, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in ck and isinstance(ck[key], dict):
                state = ck[key]
                break
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model = MMTSeg().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, (ck.get("epoch") if isinstance(ck, dict) else None)


def make_synthetic(root, rng):
    """SELFTEST: four small cohorts in the real formats (full labels with a split
    file; binary masks without one), each with one empty-GT case."""
    specs = {"BraTS18": ((56, 60, 44), True, "val", "Brats18_SYN_{:03d}"),
             "EGD": ((48, 48, 48), False, None, "EGD-{:04d}"),
             "UTSW": ((60, 60, 44), True, None, "BT{:04d}"),
             "UPenn": ((56, 60, 44), True, "test", "UPENN-GBM-{:05d}_11")}
    for name, (shp, full, split, fmt) in specs.items():
        d = os.path.join(root, name)
        os.makedirs(os.path.join(d, "cases"), exist_ok=True)
        ids = [fmt.format(i) for i in range(14)]
        if name == "EGD":
            ids[3] = "EGD-0047"                         # excluded by default
        g = np.mgrid[[slice(0, s) for s in shp]].astype(np.float32)
        ctr = np.array(shp) / 2
        brain = sum(((g[a] - ctr[a]) / (0.44 * shp[a])) ** 2 for a in range(3)) < 1
        for i, pid in enumerate(ids):
            c = ctr + rng.uniform(-0.18, 0.18, 3) * np.array(shp)
            rad = rng.uniform(5, 9, 3)
            rr = sum(((g[a] - c[a]) / rad[a]) ** 2 for a in range(3))
            lab = np.zeros(shp, np.uint8)
            if i != 5:                                  # case 5: empty GT -> skipped
                lab[rr < 1] = 2
                lab[rr < 0.45] = 1
                lab[(rr < 0.45) & (rr > 0.22)] = 4
            lab &= brain.astype(np.uint8) * 255
            x = np.stack([brain * (0.6 + 0.15 * rng.standard_normal(shp))
                          + (m + 1) * 0.25 * (lab > 0) + 0.4 * (lab == 4) * (m == 1)
                          for m in range(4)]).astype(np.float32) * brain
            seg = lab if full else (lab > 0).astype(np.uint8)
            np.savez_compressed(os.path.join(d, "cases", f"{pid}.npz"), x=x, seg=seg)
        if split:
            json.dump({"train": [], split: ids, "other": []},
                      open(os.path.join(d, "split_lists.json"), "w"))
    return {"BraTS18": "brats_dir", "EGD": "egd_dir", "UTSW": "utsw_dir", "UPenn": "upenn_dir"}


def main():
    global ACC_DEVICE, IDS_OVERRIDE, ORIENT, PLANE
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if args.selftest:
        args.out = args.out.rstrip("/") + "_selftest"
        root = os.path.join(args.out, "_synthetic")
        for name, attr in make_synthetic(root, np.random.default_rng(7)).items():
            setattr(args, attr, os.path.join(root, name))
            COHORT_DEFAULTS[name]["dir"] = os.path.join(root, name)
        args.patch = 32
        args.verify = max(args.verify, 1)
    IDS_OVERRIDE = parse_kv(args.ids, "--ids")
    ORIENT = {k: v.split(",") for k, v in parse_kv(args.orient, "--orient").items()}
    PLANE = {"*": "axial"}
    for it in args.plane or []:
        k, v = it.split("=", 1) if "=" in it else ("*", it)
        if v not in PLANE_AXIS.values():
            raise SystemExit(f"  STOP: --plane {it}: use axial, coronal or sagittal")
        PLANE[k.strip()] = v.strip()
    for k, ops in ORIENT.items():
        bad = [o for o in ops if o not in OPS]
        if bad:
            raise SystemExit(f"  STOP: --orient {k}: unknown op(s) {bad}; use {list(OPS)}")
    if not args.plot_only:
        check_paths(need_ckpt=not args.selftest)
    if args.check_paths:
        return
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    sel_path = os.path.join(args.out, "selection.json")
    picks = parse_kv(args.pick, "--pick")

    # ── selection ────────────────────────────────────────────────────────────
    if args.plot_only:
        if not os.path.exists(sel_path):
            raise SystemExit(f"  STOP: {sel_path} not found; run without --plot-only first")
        sel = json.load(open(sel_path))
        convs = {c: sel[c]["labels"] for c in args.cohorts if c in sel}
    else:
        sel, convs = {}, {}
        for name in args.cohorts:
            cfg = cohort_cfg(name)
            s = select_patients(cfg)
            convs[name] = detect_scheme(cfg, s["chosen"] + list_ids(cfg)[:40])
            s["labels"] = convs[name]
            sel[name] = s
            print(f"  {name:<8} {s['n_listed']} listed ({s['ids_source']}), "
                  f"{len(s['chosen'])} chosen, {len(s['skipped'])} skipped (GT < "
                  f"{args.min_gt_vox} vox), excluded present: {s['excluded_present']}; "
                  f"labels {convs[name]['scheme']} {convs[name]['values']}")
        json.dump(sel, open(sel_path, "w"), indent=1)

    # ── inference (resumable; a cached patient is not run again) ─────────────
    todo = [(c, p) for c in args.cohorts if c in sel for p in sel[c]["chosen"]]
    todo += [(c, p) for c, p in picks.items() if (c, p) not in todo]
    model, device, sha, epoch = None, None, None, None
    if not args.plot_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.selftest:
            model = MMTSeg().to(device).eval()
            sha, ckpt = "random-init-selftest", "random-init (selftest)"
        else:
            ckpt = args.ckpt
            if not os.path.isfile(ckpt):
                raise SystemExit(f"  STOP: checkpoint {ckpt} not found (--ckpt)")
            model, epoch = load_model(ckpt, device)
            sha = sha256(ckpt)
        if device.type == "cuda":
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            ACC_DEVICE = (torch.device("cpu") if args.acc_device == "cpu" or
                          (args.acc_device == "auto" and gb < 12) else device)
        print(f"  checkpoint {ckpt}\n    epoch {epoch}  sha256 {str(sha)[:16]}…  "
              f"mamba_ssm={MAMBA_OK}  device={device}  buffer={ACC_DEVICE or device}")
        if not MAMBA_OK and not args.selftest:
            print("  [warn] mamba_ssm not importable: the exact pure-PyTorch Mamba is "
                  "used (same weights and maths, much slower)")
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "ckpt": ckpt,
                   "epoch": epoch, "sha256": sha, "mamba_ssm": MAMBA_OK,
                   "seed": args.seed, "n": args.n, "patch": args.patch,
                   "overlap": args.overlap, "threshold": 0.5, "cohorts": args.cohorts,
                   "dirs": {c: cohort_cfg(c)["dir"] for c in args.cohorts},
                   "display_slice": "largest GT WT cross-section; axial = last axis",
                   "background": args.bg},
                  open(os.path.join(args.out, "run_meta.json"), "w"), indent=1, default=str)
        t0, n_run, verified = time.time(), 0, 0
        for i, (c, pid) in enumerate(todo):
            cfg = cohort_cfg(c)
            if c not in convs:
                convs[c] = detect_scheme(cfg, [pid] + list_ids(cfg)[:40])
            # a cached patient is reused only if checkpoint, data folder and label
            # reading all match (a cache made from another build of the cohort,
            # e.g. the whole-tumor-only 128^3 UTSW files, would show the old GT)
            cached = None if args.refresh else load_cache(c, pid)
            if cached is not None:
                why = [w for w, bad in (
                    ("checkpoint", cached["sha"] != str(sha)),
                    ("data folder", cached["data_dir"] != cfg["dir"]),
                    ("label reading", cached["scheme"] != convs[c]["scheme"]))
                    if bad]
                if not why:
                    continue
                print(f"  [cache] {c}/{pid}: {', '.join(why)} changed; rerunning")
            run_patient(model, device, cfg, convs[c], pid, sha, verified < args.verify)
            verified += 1
            n_run += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            el = time.time() - t0
            print(f"  [{i + 1}/{len(todo)}] {c} {pid}  {el / 60:.1f} min", flush=True)
        print(f"  inference: {n_run} patient(s) run, {len(todo) - n_run} from the cache")
        del model

    # ── tables and figures ───────────────────────────────────────────────────
    caches = {}
    for c, pid in todo:
        z = load_cache(c, pid)
        if z is None:
            print(f"  [warn] no cache for {c}/{pid}; skipped")
            continue
        if not args.plot_only and z["sha"] != str(sha):
            raise SystemExit(f"  STOP: cache {c}/{pid} does not match the checkpoint")
        if z["data_dir"] is None:
            print(f"  [warn] {c}/{pid}: cache from an older version (data folder not "
                  f"recorded); run with --refresh if the GT looks wrong")
        caches[(c, pid)] = z
    shas = {z["sha"] for z in caches.values()}
    if len(shas) > 1:
        raise SystemExit(f"  STOP: the cache mixes checkpoints {sorted(shas)}; use a new --out")
    pd.DataFrame([r for z in caches.values() for r in z["rows"]]).to_csv(
        os.path.join(args.out, "dice_per_subset.csv"), index=False)

    sets = []
    n_sets = max([len(sel[c]["chosen"]) for c in args.cohorts if c in sel] or [0])
    for i in range(n_sets):
        rows = [caches[(c, sel[c]["chosen"][i])] for c in args.cohorts
                if c in sel and i < len(sel[c]["chosen"])
                and (c, sel[c]["chosen"][i]) in caches]
        sets.append((f"set{i + 1:02d}", rows))
    if picks:
        rows = [caches[(c, picks[c])] for c in args.cohorts
                if c in picks and (c, picks[c]) in caches]
        sets.append(("custom", rows))
    sel_rows = []
    for tag, rows in sets:
        if not rows:
            continue
        p1 = os.path.join(args.out, "figures", f"fig1_{tag}.{args.fmt}")
        p2 = os.path.join(args.out, "figures", f"fig2_{tag}.{args.fmt}")
        fig1(rows, p1)
        chosen = fig2(rows, p2)
        for z, pk in zip(rows, chosen):
            d = {r["combo"]: r["wt_dice"] for r in z["rows"]}
            outside = prepare(z)["pred_px_outside_crop"]
            if outside:
                print(f"    [crop] {z['cohort']} {z['pid']}: {outside} predicted pixels "
                      f"(all 15 subsets, this slice) lie outside the tumor crop")
            sel_rows.append({"set": tag, "cohort": z["cohort"], "pid": z["pid"],
                             "plane": z["plane"], "slice": z["k"],
                             "pred_px_outside_crop": outside,
                             "gt_wt_vox": z["rows"][0]["wt_gt_vox"],
                             "mean15_wt_dice": float(np.mean(list(d.values()))),
                             **{f"{w}_subset": NAMES[k] for w, k in pk.items()},
                             **{f"{w}_wt_dice": d[k] for w, k in pk.items()}})
        print(f"  figures {tag}: " + ", ".join(
            f"{z['cohort']} {z['pid']} (GT {'WT/TC/ET' if z['full'] else 'WT only'})"
            for z in rows))
    pd.DataFrame(sel_rows).to_csv(os.path.join(args.out, "selection.csv"), index=False)

    if args.selftest:
        selftest_checks(sel, caches)
    print(f"\n  -> {args.out}/figures/  (fig1_setNN, fig2_setNN), selection.csv, "
          f"dice_per_subset.csv, run_meta.json")


def selftest_checks(sel, caches):
    assert "EGD-0047" not in sel["EGD"]["chosen"], "exclusion ignored"
    for c in sel:
        assert len(sel[c]["chosen"]) == args.n, (c, len(sel[c]["chosen"]))
        assert all(s["gt_wt_vox"] < args.min_gt_vox for s in sel[c]["skipped"])
    assert sel["BraTS18"]["labels"]["full"] and sel["UPenn"]["labels"]["full"]
    assert not sel["EGD"]["labels"]["full"] and sel["UTSW"]["labels"]["full"]
    for z in caches.values():
        P = prepare(z)
        r0, r1, c0, c1 = P["tum_box"]
        assert r1 - r0 == c1 - c0, "tumor crop not square"
        assert crop_pad(P["gt_wt"], P["tum_box"]).sum() == P["gt_wt"].sum(), \
            "GT outside the tumor crop"
        assert P["pred_px_outside_crop"] == 0, "prediction near the GT left outside"
        pk = pick_subsets(P["rows"])
        d = {k: P["rows"][k]["wt_dice"] for k in COMBO_KEYS}
        assert d[pk["worst"]] == min(d.values()) and d[pk["best"]] == max(d.values())
        for s in (1, 2, 3):
            vals = sorted(d[k] for k in COMBO_KEYS if SIZE[k] == s)
            assert d[pk[f"med{s}"]] == vals[(len(vals) - 1) // 2]
    # a distant false-positive speck stays out of the crop and is counted
    z = dict(next(iter(caches.values())))
    box0 = prepare(z)["tum_box"]
    z["pred"] = z["pred"].copy()
    brain = np.argwhere(np.any(z["bg"] != 0, axis=0))
    gtp = np.argwhere(z["gt"] > 0).mean(0)
    far = brain[np.argmax(((brain - gtp) ** 2).sum(1))]
    z["pred"][3, far[0], far[1]] = 2
    P = prepare(z)
    assert P["tum_box"] == box0 and P["pred_px_outside_crop"] == 1, (P["tum_box"], box0)
    reach, args.crop_reach = args.crop_reach, -1
    assert prepare(z)["pred_px_outside_crop"] == 0
    args.crop_reach = reach
    print("  [selftest] selection, exclusions, label schemes, crops and subset picks OK")


IDS_OVERRIDE, ORIENT, PLANE = {}, {}, {"*": "axial"}

if __name__ == "__main__":
    main()
