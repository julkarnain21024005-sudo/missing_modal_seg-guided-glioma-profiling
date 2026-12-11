"""
═══════════════════════════════════════════════════════════════════════════════
MMTSeg — EXTERNAL segmentation evaluation (zero-shot, all patients of a cohort)
═══════════════════════════════════════════════════════════════════════════════

The MMTSeg backbone trained on BraTS 2018 is applied, frozen and without any
adaptation, to every preprocessed patient of an external cohort (default:
UTSW-Glioma, ~/projects/UTSW_MMTSeg_Preprocessed/cases/*.npz). All 15
sequence subsets are scored for WT, TC and ET with the same metric code as the
BraTS 2018 replication (mmtseg_eval_v3.py), so the two tables are directly
comparable. Fine-tuning is NOT part of this script (it is the step-2 ablation).

    python mmtseg_external_seg.py                     # UTSW (./UTSW_Preprocessed_v3), default ckpt
    python mmtseg_external_seg.py --ckpt /mnt/e/ICSETEP/Tumor_MRI/latest.pt
    python mmtseg_external_seg.py --limit 3                     # quick trial
    python mmtseg_external_seg.py --summary-only                # tables+figures only
    python mmtseg_external_seg.py --summary-only --viz-pids UTSW_001 --viz-planes axial coronal
    python mmtseg_external_seg.py --selftest                    # CPU, tiny model
    # other cohorts, same code:
    python mmtseg_external_seg.py --cohort EGD  --data-dir ~/projects/EGD_MMTSeg_Preprocessed
    python mmtseg_external_seg.py --cohort UCSF --data-dir <ucsf out dir>

What is identical to the BraTS 2018 evaluation (mmtseg_eval_v3.py)
  • architecture (verbatim), checkpoint loading with strict=True
  • fast path: encoders + UFE once, CMF + decoder per subset (exact; verified
    against the literal masked forward on the first patient)
  • sliding window 128³, overlap 0.5, threshold 0.5 per region channel
    (channel 0 WT, 1 TC, 2 ET)
  • metrics: Dice (BraTS), HD95 (373.13 mm if exactly one mask is empty),
    bAHD = MMTSeg Eq. 16 = (GtoS/|G| + StoG/|G|)/2 on voxel sets,
    sAHD (surface AHD, the older 'bAHD'), ASSD, voxel AHD
  • failures (exactly one mask empty) are excluded from bAHD and counted;
    bahd_pen sets them to 373.13 mm
  • Mean-15 with 95% patient-bootstrap CIs
  • no ET post-processing (the BraTS validation split selected none)

Added for the external setting
  • ground-truth labels are read from seg_full (raw labels); the ET label
    (4 = BraTS ≤2021, 3 = BraTS 2023 style) is detected from the data and
    stored. Without seg_full only WT is scored.
  • failure breakdown FP vs FN, with the number of ET-negative patients
  • subgroups: grade (labels.csv grade_bin_brats/grade_bin: 1 = LGG, 0 = HGG)
    and tumours touching the 128³ crop border (possibly truncated)
  • generalisation gap vs your BraTS 2018 test summary (--internal-summary)
  • figures: per-patient per-combo label overlays, per-combo distributions,
    internal-vs-external Dice per combo

v4 (2026-11-03)
  • --save-pred (default on): the binarised prediction of every patient,
    subset and region is written to <out>/pred/<pid>.npz (bit-packed, ~1-3 MB
    per patient). utsw_rescore.py re-scores them under any label protocol,
    reference mask or prediction rule on the CPU — no second GPU run.
  • id files (--ids, --exclude-ids) accept "ID  # comment" lines. The v3
    reader kept the comment, so exclusions.txt from utsw_exclusion_screen.py
    matched nobody ("[exclude] 0 patient(s) left out").

OUTPUT  --out (default ./seg_external_utsw/)
  per_patient_metrics.csv     pid, combo, region, dice, hd95, bahd, ahd_surface,
                              ahd_voxel, assd, gt_vol, pred_vol, status
  summary_per_combo.csv       per combo × region (+ MEAN15 row with CIs)
  summary_mean15.csv          paper table: Mean-15 ± 95% CI per region/metric
  summary_subgroups.csv       T1ce / no-T1ce, grade, crop-border subgroups
  generalisation_gap.csv      BraTS 2018 test vs external, per combo
  run_meta.json               checkpoint sha256, label convention, settings
  viz_cache/<pid>.npz         slices for plotting (re-plot without the GPU)
  pred/<pid>.npz              (v4, --save-pred) bits = packbits(pred >= 0.5) of
                              shape (15 subsets, 3 regions WT/TC/ET, X, Y, Z);
                              combo order = COMBO_KEYS, read with utsw_rescore.py
  figures/                    see make_figures()
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import gc
import glob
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
ap.add_argument("--cohort", default="UTSW", help="name used in tables/figures")
ap.add_argument("--data-dir", default=os.environ.get("UTSW_FULL", "UTSW_Preprocessed_v3"),
                help="folder with cases/*.npz holding x (4,H,W,D) and the RAW "
                     "label map (seg or seg_full). Default: the full-volume UTSW "
                     "build of utsw_preprocess.py (240x240x155, labels 0-4), which "
                     "has the same format as the BraTS 2018 evaluation data. "
                     "~/projects/UTSW_MMTSeg_Preprocessed (128^3 crop, WT only) is "
                     "the classification input and is NOT suitable here.")
# ap.add_argument("--ckpt", default=None,
#                 help="MMTSeg BraTS-2018 checkpoint (the same file used for the "
#                      "BraTS 2018 evaluation); default /mnt/e/ICSETEP/Tumor_MRI/"
#                      "latest.pt, then ab_config.BASE_CKPT")
ap.add_argument("--ckpt", default=None,
                help="MMTSeg BraTS-2018 checkpoint (the same file used for the "
                     "BraTS 2018 evaluation); default $BACKBONE_CKPT, then ab_config.BASE_CKPT")
ap.add_argument("--out", default=None, help="default ./seg_external_<cohort>")
ap.add_argument("--ids", default="auto",
                help="'auto' = split_lists.json['test'] if present, else every "
                     "cases/*.npz; 'cases'; 'labels' = cases listed in the labels "
                     "csv; or a .json/.txt/.csv file of ids")
ap.add_argument("--labels-csv", default=None,
                help="patient table for the grade subgroup; default: labels.csv / "
                     "labels_utsw.csv in --data-dir, then "
                     "~/projects/UTSW_MMTSeg_Preprocessed/labels.csv")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--overlap", type=float, default=0.5)
ap.add_argument("--workers", type=int, default=4, help="CPU processes for metrics")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--verify-patients", type=int, default=1)
ap.add_argument("--acc-device", default="auto", choices=["auto", "cuda", "cpu"],
                help="where the 15-subset probability buffer lives; auto = cpu "
                     "when the GPU has < 12 GB")
ap.add_argument("--label-scheme", default="auto",
                choices=["auto", "brats13", "brats23", "custom"],
                help="brats13: 1 NCR, 2 ED, 3 NET, 4 ET -> TC={1,3,4}, ET={4} "
                     "(also correct for BraTS 2018 files, which have no 3); "
                     "brats23: 1 NCR, 2 ED, 3 ET -> TC={1,3}, ET={3}; "
                     "auto: brats13 if label 4 occurs, brats23 if only 3 occurs")
ap.add_argument("--tc-labels", type=int, nargs="*", default=None,
                help="with --label-scheme custom")
ap.add_argument("--et-labels", type=int, nargs="*", default=None,
                help="with --label-scheme custom")
ap.add_argument("--reference-json", default="",
                help="eval_results_utsw.json of the previous utsw_eval.py run: "
                     "Dice, surface-AHD and fail rates are compared per combo to "
                     "prove that only the bAHD formula changed (skipped if missing)")
ap.add_argument("--internal-summary", default=os.path.join(os.environ.get("SEG_EVAL_OUT", "."), "mmtseg_eval_v3", "summary_test.csv"),
                help="summary_test.csv of the BraTS 2018 evaluation (for the "
                     "generalisation-gap table); skipped if missing")
ap.add_argument("--exclude-ids", nargs="*", default=None,
                help="patient ids (or one .txt/.csv/.json file) left out of the "
                     "summary — applied at summary time, no re-inference needed")
ap.add_argument("--exclude-misregistered", action="store_true",
                help="exclude cases whose verdict in <data-dir>/diagnose_cases.csv "
                     "(utsw_preprocess.py --diagnose) starts with 'misregistered'")
ap.add_argument("--min-inside-brain", type=float, default=None,
                help="exclude patients whose GT tumour lies less than this fraction "
                     "inside the brain mask (all four inputs zero outside it); "
                     "default: keep all, report as a subgroup")
ap.add_argument("--save-pred", dest="save_pred", action="store_true", default=True,
                help="(default) write <out>/pred/<pid>.npz with the 15x3 binary predictions")
ap.add_argument("--no-save-pred", dest="save_pred", action="store_false")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--selftest-wt-only", action="store_true",
                help="self-test with WT-only npz files (no seg_full)")
ap.add_argument("--summary-only", action="store_true")
# figures
ap.add_argument("--viz-n", type=int, default=4,
                help="patients plotted, spread from worst to best Mean-15 WT Dice")
ap.add_argument("--viz-pids", nargs="*", default=None)
ap.add_argument("--viz-all", action="store_true")
ap.add_argument("--viz-planes", nargs="*", default=["axial"],
                choices=["axial", "coronal", "sagittal"])
ap.add_argument("--viz-bg", default="FLAIR", help="background sequence of the "
                "combo panels (display only — not necessarily a model input)")
ap.add_argument("--viz-mode", default="auto", choices=["auto", "labels", "error"],
                help="labels = GT/pred label maps (needs seg_full); error = "
                     "TP/FP/FN of --viz-region")
ap.add_argument("--viz-region", default="WT", choices=["WT", "TC", "ET"])
ap.add_argument("--dpi", type=int, default=200)
args = ap.parse_args()

SEED = 42
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
SHORT = {"FLAIR": "F", "T1ce": "Tc", "T1": "T1", "T2": "T2"}
N_MOD, N_CLS = 4, 3
CH = (32, 64, 128, 256, 256) if not args.selftest else (4, 8, 8, 16, 16)
BOTTLENECK_DIM = CH[4]
ATTN_HEADS = 4 if not args.selftest else 2
MLP_RATIO = 2
REGIONS_ALL = ("WT", "TC", "ET")
BRATS_MAX_DIST = 373.13
PLANES = ("axial", "coronal", "sagittal")

ALL_COMBOS = []
for r in range(1, N_MOD + 1):
    for idxs in itertools.combinations(range(N_MOD), r):
        m = [0] * N_MOD
        for i in idxs:
            m[i] = 1
        ALL_COMBOS.append(tuple(m))
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
MODS = {k: "+".join(SHORT[MODALITY_NAMES[i]] for i in range(4) if k[i] == "1")
        for k in COMBO_KEYS}
HAS_T1CE = {k: k[1] == "1" for k in COMBO_KEYS}
# display order: ALL4, 3-, 2-, 1-sequence subsets
ORDER = sorted(COMBO_KEYS, key=lambda k: (-k.count("1"), -int(k, 2)))

# Our BraTS 2018 test result (n=57, mmtseg_eval_v3, Mean-15) — used only when
# --internal-summary is not found, for the headline gap.
INTERNAL_FALLBACK = {"dice": (87.58, 79.10, 57.92), "hd95": (6.83, 9.25, 52.25),
                     "bahd": (0.54, 2.93, 4.40)}


# ═════════════════════════════════════════════════════════════════════════════
# A. ARCHITECTURE — verbatim from mmtseg_eval_v3.py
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
# B. SLIDING WINDOW — verbatim from mmtseg_eval_v3.py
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
    xt = torch.from_numpy(x).to(device)[None]               # (1,4,H,W,D)
    _, _, H, W, D = xt.shape
    ph, pw, pd = max(0, patch - H), max(0, patch - W), max(0, patch - D)
    if ph or pw or pd:
        xt = F.pad(xt, (0, pd, 0, pw, 0, ph))
    _, _, Hp, Wp, Dp = xt.shape
    stride = int(patch * (1 - overlap))
    deltas = [torch.tensor([c], dtype=torch.float32, device=device)
              for c in ALL_COMBOS]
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
# C. METRICS — verbatim from mmtseg_eval_v3.py
# ═════════════════════════════════════════════════════════════════════════════
_STRUCT = generate_binary_structure(3, 1)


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
    # surface distances (HD95, ASSD, surface AHD)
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


def brute_force_check():
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        g = np.zeros((14, 13, 12), bool)
        s = np.zeros_like(g)
        for m in (g, s):
            m[rng.integers(2, 6):rng.integers(7, 12), rng.integers(2, 6):rng.integers(7, 11),
              rng.integers(2, 5):rng.integers(6, 10)] = True
        s[rng.random(s.shape) < 0.03] = True
        G, S = np.argwhere(g), np.argwhere(s)
        D = cdist(G, S)
        GtoS, StoG = D.min(1).sum(), D.min(0).sum()
        gsf = g ^ binary_erosion(g, structure=_STRUCT, border_value=0)
        ssf = s ^ binary_erosion(s, structure=_STRUCT, border_value=0)
        Ds = cdist(np.argwhere(gsf), np.argwhere(ssf))
        both = np.concatenate([Ds.min(0), Ds.min(1)])
        r = pair_metrics(g, s)
        for a, b in ((r["bahd"], (GtoS / len(G) + StoG / len(G)) / 2),
                     (r["ahd_voxel"], (GtoS / len(G) + StoG / len(S)) / 2),
                     (r["ahd_surface"], (Ds.min(0).mean() + Ds.min(1).mean()) / 2),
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


# ═════════════════════════════════════════════════════════════════════════════
# D. DATA
# ═════════════════════════════════════════════════════════════════════════════
def case_path(pid):
    return os.path.join(args.data_dir, "cases", f"{pid}.npz")


def list_ids():
    cases = sorted(os.path.basename(p)[:-4]
                   for p in glob.glob(os.path.join(args.data_dir, "cases", "*.npz"))
                   if not os.path.basename(p).startswith("."))
    if not cases:
        raise SystemExit(f"  STOP: no cases/*.npz under {args.data_dir}")
    have = set(cases)
    mode = args.ids
    split_p = os.path.join(args.data_dir, "split_lists.json")
    if mode == "auto":
        mode = split_p if os.path.exists(split_p) else "cases"
    if mode == "cases":
        return cases
    if mode == "labels":
        lab = load_labels()
        if lab is None:
            raise SystemExit("  STOP: --ids labels but no labels csv found")
        return [p for p in lab.index if p in have]
    p = mode
    if p.endswith(".json"):
        with open(p) as f:
            ids = json.load(f)
        if isinstance(ids, dict):
            ids = ids.get("test") or [i for v in ids.values() for i in v]
    elif p.endswith(".csv"):
        d = pd.read_csv(p, dtype=str)
        col = next((c for c in ("patient_id", "Subject ID") if c in d), d.columns[0])
        ids = d[col].tolist()
    else:
        ids = [l.split()[0] for l in open(p)
               if l.strip() and not l.lstrip().startswith("#")]      # "ID  # comment"
    miss = [i for i in ids if i not in have]
    if miss:
        print(f"  [warn] {len(miss)} ids in {p} have no npz and are skipped: {miss[:5]}")
    extra = sorted(have - set(ids))
    if extra:
        print(f"  [note] {len(extra)} npz files are not in {p} and are not evaluated")
    return [i for i in ids if i in have]


def _grade_bin(v):
    """1 = LGG (WHO 2-3), 0 = HGG (WHO 4), NaN otherwise. Accepts 0/1 encodings
    (grade_bin*) or raw grades such as '4', 'Grade 4', 'IV'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    t = str(v).strip().upper()
    for roman, num in (("IV", "4"), ("III", "3"), ("II", "2")):
        t = t.replace(roman, num)
    digits = [c for c in t if c.isdigit()]
    if not digits:
        return np.nan
    g = int(digits[-1])
    return {4: 0.0, 3: 1.0, 2: 1.0}.get(g, np.nan)


def load_labels():
    """Patient table indexed by patient id, with a 'grade' column (1 = LGG)."""
    cands = ([args.labels_csv] if args.labels_csv else []) + [
        os.path.join(args.data_dir, "labels.csv"),
        os.path.join(args.data_dir, "labels_utsw.csv"),
        os.path.join(os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"), "labels.csv")]
    for p in cands:
        if not p or not os.path.exists(p):
            continue
        sep = "\t" if p.endswith(".tsv") else ","
        d = pd.read_csv(p, sep=sep, dtype=str)
        idc = next((c for c in ("patient_id", "Subject ID", "pid") if c in d), None)
        if idc is None:
            continue
        d[idc] = d[idc].astype(str).str.strip()
        d = d.drop_duplicates(idc).set_index(idc)
        if "grade_bin_brats" in d:
            d["grade"] = pd.to_numeric(d["grade_bin_brats"], errors="coerce")
        elif "grade_bin" in d:
            d["grade"] = pd.to_numeric(d["grade_bin"], errors="coerce")
        else:
            gcol = next((c for c in d.columns if "grade" in c.lower()), None)
            d["grade"] = d[gcol].map(_grade_bin) if gcol else np.nan
        d.attrs["source"] = p
        return d
    return None


def raw_labels(z):
    """Raw multi-class label map if available, else None (WT only)."""
    if "seg_full" in z.files:
        return z["seg_full"].astype(np.int64)
    s = z["seg"].astype(np.int64)
    return s if s.max() > 1 else None


def detect_label_convention(ids, n_scan=40):
    """Which raw labels form TC and ET.
    brats13 (BraTS 2012-2016 = UTSW-Glioma files): 1 necrosis, 2 oedema,
        3 non-enhancing tumour, 4 enhancing tumour; TC = {1,3,4}, ET = {4}.
        BraTS 2017+ merged 3 into 1 (NCR/NET), so the BraTS-2018-trained
        model's TC corresponds to {1,3,4} here; for files without label 3
        (BraTS 2018 style) the same rule gives TC = {1,4}.
    brats23: 1 NCR, 2 ED, 3 ET; TC = {1,3}, ET = {3}."""
    vals, n_full = set(), 0
    step = max(1, len(ids) // n_scan)
    scan = ids[::step][:n_scan]
    for pid in scan:
        with np.load(case_path(pid)) as z:
            lab = raw_labels(z)
        if lab is not None:
            n_full += 1
            vals |= set(np.unique(lab).tolist())
    if n_full == 0:
        print("  [labels] no multi-class labels in the npz files → WT only")
        return {"has_full": False, "tc": None, "et": None, "values": [],
                "scheme": "wt-only"}
    vals.discard(0)
    scheme = args.label_scheme
    if scheme == "custom":
        if not args.tc_labels or not args.et_labels:
            raise SystemExit("  STOP: --label-scheme custom needs --tc-labels and --et-labels")
        tc, et = sorted(args.tc_labels), sorted(args.et_labels)
    else:
        if scheme == "auto":
            scheme = "brats13" if 4 in vals else ("brats23" if 3 in vals else "brats13")
        tc, et = ([1, 3, 4], [4]) if scheme == "brats13" else ([1, 3], [3])
    unexpected = vals - {1, 2, 3, 4}
    if unexpected:
        raise SystemExit(f"  STOP: label values {sorted(unexpected)} outside 1-4 in the "
                         f"evaluated cases (utsw_preprocess.py excludes label 5)")
    print(f"  [labels] {n_full}/{len(scan)} scanned cases carry multi-class labels; "
          f"values {sorted(vals)} → scheme {scheme}: WT = any > 0, TC = {tc}, ET = {et}")
    return {"has_full": True, "tc": tc, "et": et, "values": sorted(vals),
            "scheme": scheme}


def gt_regions(z, conv):
    # cohort-level decision: once multi-class labels exist, every case is read
    # as a raw label map (a case containing only label 1 has max == 1 but is
    # still multi-class)
    lab = None
    if conv["has_full"]:
        lab = (z["seg_full"] if "seg_full" in z.files else z["seg"]).astype(np.int64)
    if lab is None:
        wt = z["seg"] > 0
        return {"WT": wt}, None, ""
    tc, et = conv["tc"], conv["et"]
    m = {"WT": lab > 0, "TC": np.isin(lab, tc), "ET": np.isin(lab, et)}
    disp = np.zeros(lab.shape, np.uint8)       # display: ED 2, non-ET core 1, ET 4
    disp[lab > 0] = 2
    disp[m["TC"]] = 1
    disp[m["ET"]] = 4
    present = ",".join(str(v) for v in np.unique(lab).tolist() if v)
    return m, disp, present


def regions_to_label(wt, tc, et):
    """Nested BraTS regions → display label map (ED 2, NCR 1, ET 4)."""
    lab = np.zeros(wt.shape, np.uint8)
    lab[wt] = 2
    lab[tc] = 1
    lab[et] = 4
    return lab


def brain_overlap(x, wt):
    """Fraction of GT tumour voxels inside the brain mask (any input != 0).
    Voxels outside it are zero in all four sequences: no model can segment
    them, so they cap Dice regardless of the model."""
    brain = np.any(x != 0, axis=0)
    n = int(wt.sum())
    out_v = int((wt & ~brain).sum())
    return {"inside_brain_frac": (1.0 - out_v / n) if n else np.nan,
            "wt_outside_brain_vox": out_v}


def append_pinfo(path, info):
    """Rewrite the whole table (columns may grow between versions)."""
    old = pd.read_csv(path, dtype={"pid": str}) if os.path.exists(path) else pd.DataFrame()
    new = pd.concat([old[old.pid != info["pid"]] if len(old) else old,
                     pd.DataFrame([info])], ignore_index=True)
    new.to_csv(path, index=False)


def fill_missing_overlap(pinfo):
    """Patients evaluated before inside_brain_frac existed: compute from the npz."""
    if "inside_brain_frac" not in pinfo:
        pinfo["inside_brain_frac"] = np.nan
        pinfo["wt_outside_brain_vox"] = np.nan
    miss = pinfo.index[pinfo.inside_brain_frac.isna()]
    for pid in miss:
        if not os.path.exists(case_path(pid)):
            continue
        with np.load(case_path(pid)) as z:
            seg = (z["seg_full"] if "seg_full" in z.files else z["seg"]) > 0
            r = brain_overlap(z["x"], seg)
        pinfo.loc[pid, "inside_brain_frac"] = r["inside_brain_frac"]
        pinfo.loc[pid, "wt_outside_brain_vox"] = r["wt_outside_brain_vox"]
    if len(miss):
        print(f"  [info] tumour-inside-brain fraction computed from the npz for "
              f"{len(miss)} patient(s) evaluated by an earlier version")
    return pinfo


def read_id_list(items):
    if not items:
        return set()
    looks_like_file = len(items) == 1 and (
        "/" in items[0] or items[0].endswith((".txt", ".csv", ".json")))
    if looks_like_file and not os.path.exists(items[0]):
        raise SystemExit(f"  STOP: --exclude-ids file {items[0]} does not exist "
                         f"(previous versions silently excluded nobody here)")
    if len(items) == 1 and os.path.exists(items[0]):
        p = items[0]
        if p.endswith(".json"):
            v = json.load(open(p))
            return set(v if isinstance(v, list) else v.get("test", []))
        if p.endswith(".csv"):
            d = pd.read_csv(p, dtype=str)
            col = next((c for c in ("patient_id", "pid", "Subject ID") if c in d), d.columns[0])
            return set(d[col].str.strip())
        return {l.split()[0] for l in open(p)
                if l.strip() and not l.lstrip().startswith("#")}   # "ID  # reason"
    return set(items)


def touches_border(mask):
    if not mask.any():
        return False
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or
                mask[:, -1].any() or mask[:, :, 0].any() or mask[:, :, -1].any())


# ═════════════════════════════════════════════════════════════════════════════
# E. SLICE CACHE (for figures; re-plot with --summary-only)
# ═════════════════════════════════════════════════════════════════════════════
def pick_slice_idx(m):
    if not m.any():
        return {"sagittal": m.shape[0] // 2, "coronal": m.shape[1] // 2,
                "axial": m.shape[2] // 2}
    return {"sagittal": int(m.sum((1, 2)).argmax()),
            "coronal": int(m.sum((0, 2)).argmax()),
            "axial": int(m.sum((0, 1)).argmax())}


def take(vol, plane, i):
    """One plane only. (v2 built all three slices with the same index, which
    fails on non-cubic volumes: a sagittal index of 179 on the 155-slice axis.)"""
    if plane == "axial":
        return vol[..., :, :, i]
    if plane == "coronal":
        return vol[..., :, i, :]
    return vol[..., i, :, :]


def save_viz_cache(cache_dir, pid, x, gt_m, gt_disp, probs, regions):
    """x (4,X,Y,Z); probs (15,3,X,Y,Z). Stores 3 planes through the largest
    WT cross-section: inputs (float16), GT and 15 predicted label maps."""
    idx = pick_slice_idx(gt_m["WT"])
    if gt_disp is None:
        gt_disp = gt_m["WT"].astype(np.uint8) * 2
    arrays = {"idx": json.dumps(idx), "regions": json.dumps(list(regions))}
    for pl in PLANES:
        i = idx[pl]
        arrays[f"bg_{pl}"] = take(x, pl, i).astype(np.float16)
        arrays[f"gt_{pl}"] = take(gt_disp, pl, i).astype(np.uint8)
        pr = take(probs, pl, i) >= 0.5                       # (15,3,a,b)
        arrays[f"pred_{pl}"] = np.stack([regions_to_label(p[0], p[1], p[2])
                                         for p in pr]).astype(np.uint8)
    np.savez_compressed(os.path.join(cache_dir, f"{pid}.npz"), **arrays)


def save_pred(pred_dir, pid, probs):
    """probs (15,3,X,Y,Z) → bit-packed binary prediction (threshold 0.5, the
    rule used for every metric). Atomic write, so a crash never leaves a
    truncated file behind."""
    b = probs >= 0.5
    tmp = os.path.join(pred_dir, f".{pid}.tmp.npz")
    np.savez_compressed(tmp, bits=np.packbits(b.ravel()),
                        shape=np.array(b.shape, np.int32),
                        combos=np.array(COMBO_KEYS), regions=np.array(REGIONS_ALL))
    os.replace(tmp, os.path.join(pred_dir, f"{pid}.npz"))


def load_pred(path):
    """Inverse of save_pred → bool array (15,3,X,Y,Z)."""
    with np.load(path) as z:
        shp = tuple(int(v) for v in z["shape"])
        return np.unpackbits(z["bits"], count=int(np.prod(shp))).reshape(shp).astype(bool)


# ═════════════════════════════════════════════════════════════════════════════
# F. FIGURES
# ═════════════════════════════════════════════════════════════════════════════
C_NCR, C_ED, C_ET = "#D55E00", "#56B4E9", "#F0E442"      # Okabe-Ito, CVD-safe
TP_C, FP_C, FN_C = "#F0E442", "#D55E00", "#56B4E9"
TEAL, GREY = "#0E7C86", "#C9D1D6"


def _orient(img, plane):
    """Arrays are in the UTSW/BraTS orientation (LPS: i→Left, j→Posterior,
    k→Superior). Radiological display: patient right on the viewer's left,
    anterior/superior at the top. If a cohort is stored differently, change
    only this function."""
    return img.T if plane == "axial" else img.T[::-1]


def _window(img):
    nz = img[np.abs(img) > 1e-6]
    if nz.size < 10:
        return float(img.min()), float(img.max()) + 1e-6
    lo, hi = np.percentile(nz, [1, 99])
    return float(lo), float(hi)


def _crop_box(*imgs, pad=8):
    m = np.zeros(imgs[0].shape, bool)
    for im in imgs:
        m |= np.abs(im) > 1e-6
    if not m.any():
        return slice(None), slice(None)
    r, c = np.nonzero(m)
    return (slice(max(0, r.min() - pad), r.max() + pad + 1),
            slice(max(0, c.min() - pad), c.max() + pad + 1))


def _label_rgba(lab, alpha=0.55):
    from matplotlib.colors import to_rgba
    out = np.zeros(lab.shape + (4,), np.float32)
    for v, c in ((2, C_ED), (1, C_NCR), (4, C_ET)):
        out[lab == v] = to_rgba(c, alpha)
    return out


def _region_of(lab, region):
    return {"WT": lab > 0, "TC": np.isin(lab, (1, 4)), "ET": lab == 4}[region]


def _error_rgba(g, s, alpha=0.6):
    from matplotlib.colors import to_rgba
    out = np.zeros(g.shape + (4,), np.float32)
    for m, c in ((g & s, TP_C), (~g & s, FP_C), (g & ~s, FN_C)):
        out[m] = to_rgba(c, alpha)
    return out


def _dtxt(r):
    if r is None:
        return "–"
    if r["status"] == "TN":
        return "∅"                 # correctly empty (no GT, no prediction)
    if r["status"] in ("FP", "FN"):
        return r["status"]
    return f"{r['dice']:.2f}"


def plot_patient(pid, plane, cache, lut, regions, mode, vregion, bg_name, path, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    bgs = cache[f"bg_{plane}"].astype(np.float32)
    gt = _orient(cache[f"gt_{plane}"], plane)
    preds = cache[f"pred_{plane}"]
    bi = MODALITY_NAMES.index(bg_name) if bg_name in MODALITY_NAMES else 0
    bg = _orient(bgs[bi], plane)
    rs, cs = _crop_box(bg)
    lo, hi = _window(bg)
    idx = json.loads(str(cache["idx"]))[plane]

    ncol = 5
    fig, axes = plt.subplots(4, ncol, figsize=(ncol * 2.3, 4 * 2.75),
                             gridspec_kw=dict(hspace=0.42, wspace=0.06))
    for ax in axes.flat:
        ax.axis("off")
    for m in range(4):                                   # inputs + GT outline
        ax = axes[0, m]
        im = _orient(bgs[m], plane)
        l2, h2 = _window(im)
        ax.imshow(im[rs, cs], cmap="gray", vmin=l2, vmax=h2, interpolation="none")
        if (gt > 0).any():
            ax.contour((gt > 0)[rs, cs].astype(float), levels=[0.5], colors=["white"],
                       linewidths=0.6)
        ax.set_title(MODALITY_NAMES[m], fontsize=8)
    ax = axes[0, 4]                                      # GT
    ax.imshow(bg[rs, cs], cmap="gray", vmin=lo, vmax=hi, interpolation="none")
    if mode == "labels":
        ax.imshow(_label_rgba(gt)[rs, cs], interpolation="none")
    else:
        ax.imshow(_error_rgba(_region_of(gt, vregion), _region_of(gt, vregion))[rs, cs])
    ax.set_title("Ground truth", fontsize=8, fontweight="bold")

    for n, k in enumerate(ORDER):
        ax = axes[1 + n // ncol, n % ncol]
        pr = _orient(preds[COMBO_KEYS.index(k)], plane)
        ax.imshow(bg[rs, cs], cmap="gray", vmin=lo, vmax=hi, interpolation="none")
        if mode == "labels":
            ax.imshow(_label_rgba(pr)[rs, cs], interpolation="none")
            txt = "  ".join(f"{g} {_dtxt(lut.get((pid, k, g)))}" for g in regions)
        else:
            ax.imshow(_error_rgba(_region_of(gt, vregion),
                                  _region_of(pr, vregion))[rs, cs], interpolation="none")
            r = lut.get((pid, k, vregion))
            txt = (f"Dice {_dtxt(r)}" + (f" · bAHD {r['bahd']:.2f}"
                                         if r and r["bahd"] == r["bahd"] else ""))
        ax.set_title(f"{MODS[k]}\n{txt}", fontsize=7,
                     color="#0E4D64" if HAS_T1CE[k] else "#555555",
                     fontweight="bold" if HAS_T1CE[k] else "normal")
    if mode == "labels":
        handles = [Patch(color=C_ED, label="ED (edema)"),
                   Patch(color=C_NCR, label="NCR (necrosis / non-enhancing)"),
                   Patch(color=C_ET, label="ET (enhancing)")]
        sub = ("Dice per region; ∅ = no ET in GT and none predicted, FP/FN = "
               "detection failure")
    else:
        handles = [Patch(color=TP_C, label="TP"), Patch(color=FP_C, label="FP"),
                   Patch(color=FN_C, label="FN")]
        sub = f"{vregion}: Dice · bAHD (mm, Eq. 16)"
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{args.cohort} {pid} — zero-shot MMTSeg — {plane} slice {idx}\n"
                 f"bold: T1ce available · values are 3-D (whole volume) · {sub} · "
                 f"background {MODALITY_NAMES[bi]}", fontsize=8.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.05)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_distributions(df, regions, path, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = (("dice", "Dice"), ("bahd", "bAHD, Eq. 16 (mm)"),
               ("hd95_det", "HD95, detected cases (mm)"))
    d = df.copy()
    d["hd95_det"] = d.hd95.where(~d.status.isin(["FP", "FN"]))
    fig, axes = plt.subplots(len(metrics), len(regions),
                             figsize=(5.6 * len(regions), 3.0 * len(metrics)),
                             squeeze=False)
    for j, g in enumerate(regions):
        e = d[d.region == g]
        for i, (m, yl) in enumerate(metrics):
            ax = axes[i, j]
            data = [e.loc[e.combo == k, m].dropna().values for k in ORDER]
            bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                            medianprops=dict(color="black", lw=1),
                            flierprops=dict(marker=".", ms=2, alpha=0.4))
            for b, k in zip(bp["boxes"], ORDER):
                b.set_facecolor(TEAL if HAS_T1CE[k] else GREY)
            if i == 1:
                nf = [int(e.loc[e.combo == k, "status"].isin(["FP", "FN"]).sum())
                      for k in ORDER]
                for x, f in enumerate(nf, 1):
                    if f:
                        ax.annotate(str(f), (x, 1.0), xycoords=("data", "axes fraction"),
                                    ha="center", va="bottom", fontsize=6, color=FP_C)
            ax.set_xticks(range(1, len(ORDER) + 1))
            ax.set_xticklabels([MODS[k] for k in ORDER] if i == len(metrics) - 1
                               else [], rotation=70, fontsize=7)
            ax.grid(axis="y", alpha=0.3)
            if j == 0:
                ax.set_ylabel(yl, fontsize=9)
            if i == 0:
                ax.set_title(g)
    fig.suptitle(f"{args.cohort}, zero-shot MMTSeg — per-patient metrics per sequence "
                 f"combination (teal: T1ce available; numbers above bAHD = detection "
                 f"failures, excluded)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_gap(gap, regions, path, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(regions), figsize=(5.2 * len(regions), 4.2),
                             squeeze=False)
    y = np.arange(len(ORDER))[::-1]
    for j, g in enumerate(regions):
        ax = axes[0, j]
        a = gap.set_index("combo").loc[ORDER]
        ax.hlines(y, a[f"{g}_dice_ext"], a[f"{g}_dice_int"], color=GREY, lw=2)
        ax.scatter(a[f"{g}_dice_int"], y, color="#555555", s=18, label="BraTS 2018 test",
                   zorder=3)
        ax.scatter(a[f"{g}_dice_ext"], y, color=TEAL, s=18, label=f"{args.cohort} (external)",
                   zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([MODS[k] for k in ORDER], fontsize=7)
        for t, k in zip(ax.get_yticklabels(), ORDER):
            t.set_fontweight("bold" if HAS_T1CE[k] else "normal")
        ax.set_xlabel("Dice (%)")
        ax.set_title(g)
        ax.grid(axis="x", alpha=0.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Internal (BraTS 2018 test) vs external Dice per sequence combination "
                 "(bold: T1ce available)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# G. SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
def mean15_boot(df, metric, region, n_boot, seed=SEED, combos=None):
    combos = combos or COMBO_KEYS
    sub = df[df.region == region].pivot_table(index="pid", columns="combo",
                                              values=metric, aggfunc="first")
    A = sub.reindex(columns=combos).values.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = float(np.nanmean(np.nanmean(A, axis=0)))
        rng = np.random.default_rng(seed)
        n = A.shape[0]
        bs = [np.nanmean(np.nanmean(A[rng.integers(0, n, n)], axis=0))
              for _ in range(n_boot)]
    return point, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def per_combo_table(df, regions):
    rows = []
    for k in COMBO_KEYS:
        d = df[df.combo == k]
        r = {"combo": k, "mods": MODS[k], "has_t1ce": HAS_T1CE[k]}
        for g in regions:
            e = d[d.region == g]
            r[f"{g}_dice"] = 100 * e.dice.mean()
            r[f"{g}_dice_median"] = 100 * e.dice.median()
            r[f"{g}_hd95"] = e.hd95.mean()
            r[f"{g}_hd95_median"] = e.hd95.median()
            r[f"{g}_bahd"] = e.bahd.mean()
            r[f"{g}_bahd_median"] = e.bahd.median()
            r[f"{g}_bahd_pen"] = e.bahd_pen.mean()
            r[f"{g}_sahd"] = e.ahd_surface.mean()
            r[f"{g}_n_FP"] = int((e.status == "FP").sum())
            r[f"{g}_n_FN"] = int((e.status == "FN").sum())
            r[f"{g}_fail_pct"] = 100 * e.status.isin(["FP", "FN"]).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def mean15_table(df, regions, n_boot, label="all", combos=None):
    rows = []
    for g in regions:
        r = {"subset": label, "region": g, "n_patients": df.pid.nunique()}
        for m in ("dice", "hd95", "bahd", "bahd_pen", "ahd_surface"):
            p, lo, hi = mean15_boot(df, m, g, n_boot, combos=combos)
            sc = 100 if m == "dice" else 1
            r[m], r[f"{m}_lo"], r[f"{m}_hi"] = p * sc, lo * sc, hi * sc
        e = df[(df.region == g) & df.combo.isin(combos or COMBO_KEYS)]
        # robust companion of the mean: Mean-15 of per-combo MEDIANS
        r["bahd_med15"] = float(e.groupby("combo").bahd.median().mean())
        r["hd95_med15"] = float(e.groupby("combo").hd95.median().mean())
        r["fail_pct"] = 100 * e.status.isin(["FP", "FN"]).mean()
        r["n_FP"] = int((e.status == "FP").sum())
        r["n_FN"] = int((e.status == "FN").sum())
        rows.append(r)
    return pd.DataFrame(rows)


def print_per_combo(pc, regions, n):
    W = 30 + 33 * len(regions)
    print("\n" + "═" * W)
    print(f"  {args.cohort} EXTERNAL — zero-shot MMTSeg (BraTS 2018 weights), "
          f"n = {n} patients, all 15 sequence subsets")
    print("═" * W)
    print(f"  {'combo':<6}{'mods':<13}" + "".join(
        f"{g + ' Dice':>9}{'HD95md':>8}{'bAHD':>8}{'fail':>6}  " for g in regions))
    print("  " + "─" * (W - 2))
    for k in ORDER:
        r = pc.set_index("combo").loc[k]
        print(f"  {k:<6}{r.mods:<13}" + "".join(
            f"{r[f'{g}_dice']:>8.2f}%{r[f'{g}_hd95_median']:>8.2f}"
            f"{r[f'{g}_bahd']:>8.2f}{r[f'{g}_n_FP'] + r[f'{g}_n_FN']:>6d}  "
            for g in regions))
    print("  (HD95md = median HD95 in mm; bAHD = Eq. 16 mean over detected cases, mm;"
          " fail = patients with exactly one empty mask)")


def print_mean15(m15):
    print("\n  Mean-15 with 95% patient-bootstrap CI:")
    for _, r in m15.iterrows():
        print(f"    {r.region}: Dice {r.dice:.2f}% [{r.dice_lo:.2f}, {r.dice_hi:.2f}]   "
              f"HD95 {r.hd95:.2f} [{r.hd95_lo:.2f}, {r.hd95_hi:.2f}] mm   "
              f"bAHD {r.bahd:.3f} [{r.bahd_lo:.3f}, {r.bahd_hi:.3f}] mm   "
              f"bAHD-pen {r.bahd_pen:.2f} mm   fails {r.fail_pct:.1f}% "
              f"(FP {r.n_FP}, FN {r.n_FN})\n"
              f"        medians (Mean-15 of per-combo medians): HD95 {r.hd95_med15:.2f} mm"
              f"   bAHD {r.bahd_med15:.3f} mm")


def load_internal(path, regions):
    if not path or not os.path.exists(path):
        return None
    s = pd.read_csv(path, dtype={"combo": str})
    s["combo"] = s.combo.str.zfill(4).where(s.combo != "MEAN15", "MEAN15")
    need = [f"{g}_dice" for g in regions]
    if not all(c in s for c in need):
        print(f"  [gap] {path} lacks {need}; skipped")
        return None
    return s


def generalisation_gap(pc, m15, internal, regions):
    rows = []
    ip = internal.set_index("combo")
    for k in ORDER:
        r = {"combo": k, "mods": MODS[k], "has_t1ce": HAS_T1CE[k]}
        e = pc.set_index("combo").loc[k]
        for g in regions:
            for m in ("dice", "hd95", "bahd"):
                r[f"{g}_{m}_int"] = ip.loc[k, f"{g}_{m}"] if f"{g}_{m}" in ip else np.nan
                r[f"{g}_{m}_ext"] = e[f"{g}_{m}"]
                r[f"{g}_{m}_delta"] = r[f"{g}_{m}_ext"] - r[f"{g}_{m}_int"]
        rows.append(r)
    gap = pd.DataFrame(rows)
    print("\n  Generalisation gap, Mean-15 (BraTS 2018 test → "
          f"{args.cohort}; ΔDice in percentage points):")
    im = ip.loc["MEAN15"] if "MEAN15" in ip.index else None
    for _, r in m15.iterrows():
        g = r.region
        i_d = im[f"{g}_dice"] if im is not None else INTERNAL_FALLBACK["dice"][REGIONS_ALL.index(g)]
        i_b = im[f"{g}_bahd"] if im is not None else INTERNAL_FALLBACK["bahd"][REGIONS_ALL.index(g)]
        print(f"    {g}: Dice {i_d:.2f} → {r.dice:.2f} ({r.dice - i_d:+.2f} pp)   "
              f"bAHD {i_b:.2f} → {r.bahd:.2f} mm")
    for lab, msk in (("with T1ce", gap.has_t1ce), ("without T1ce", ~gap.has_t1ce)):
        print(f"    {lab:<13}" + "   ".join(
            f"{g} ΔDice {gap.loc[msk, f'{g}_dice_delta'].mean():+.2f} pp"
            for g in regions))
    return gap


def subgroup_tables(df, pinfo, regions, n_boot):
    out = [mean15_table(df, regions, n_boot, "all")]
    t1 = [k for k in COMBO_KEYS if HAS_T1CE[k]]
    nt = [k for k in COMBO_KEYS if not HAS_T1CE[k]]
    out.append(mean15_table(df, regions, n_boot, "subsets with T1ce (8)", combos=t1))
    out.append(mean15_table(df, regions, n_boot, "subsets without T1ce (7)", combos=nt))
    if pinfo is not None and "grade" in pinfo and pinfo.grade.notna().any():
        for gv, nm in ((0, "HGG (WHO 4)"), (1, "LGG (WHO 2-3)")):
            ids = set(pinfo.index[pinfo.grade == gv])
            if ids:
                out.append(mean15_table(df[df.pid.isin(ids)], regions, n_boot, nm))
    if pinfo is not None and "et_present" in pinfo and "ET" in regions:
        etp = pinfo.et_present.astype(str).str.lower().isin(["true", "1", "1.0"])
        for flag, nm in ((True, "ET present in GT"), (False, "ET absent in GT")):
            ids = set(pinfo.index[etp == flag])
            if ids:
                out.append(mean15_table(df[df.pid.isin(ids)], regions, n_boot, nm))
    if pinfo is not None and "labels_present" in pinfo:
        only3 = set(pinfo.index[pinfo.labels_present.fillna("").astype(str) == "3"])
        if only3 and len(only3) < len(pinfo):
            out.append(mean15_table(df[~df.pid.isin(only3)], regions, n_boot,
                                    f"excluding label-3-only GT (n={len(only3)})"))
            out.append(mean15_table(df[df.pid.isin(only3)], regions, n_boot,
                                    "label-3-only GT"))
    if pinfo is not None and "inside_brain_frac" in pinfo:
        ok = set(pinfo.index[pinfo.inside_brain_frac >= 0.95])
        if ok and len(ok) < len(pinfo):
            out.append(mean15_table(df[df.pid.isin(ok)], regions, n_boot,
                                    "GT tumour >= 95% inside brain"))
            out.append(mean15_table(df[~df.pid.isin(ok)], regions, n_boot,
                                    "GT tumour < 95% inside brain"))
    if pinfo is not None and "wt_touches_border" in pinfo:
        tb = pinfo.wt_touches_border.astype(str).str.lower().isin(["true", "1", "1.0"])
        ids = set(pinfo.index[tb])
        if ids and len(ids) < len(pinfo):
            out.append(mean15_table(df[~df.pid.isin(ids)], regions, n_boot,
                                    "WT not touching volume border"))
    return pd.concat(out, ignore_index=True)


def bahd_robustness(df, regions, out_csv):
    """Eq. 16 divides the false-positive term StoG by |G|. When the GT region
    is tiny and the prediction is not, the value is unbounded (e.g. |G| = 10,
    5,000 predicted voxels at 15 mm → 3,750 mm). Show how much of the mean
    comes from such cases."""
    rows = []
    print("\n  bAHD (Eq. 16) robustness — defined cases, all combos pooled:")
    for g in regions:
        e = df[(df.region == g) & df.bahd.notna()]
        if e.empty:
            continue
        k = max(1, int(round(0.01 * len(e))))
        share = e.nlargest(k, "bahd").bahd.sum() / max(e.bahd.sum(), 1e-12)
        r = {"region": g, "n": len(e), "mean": e.bahd.mean(), "median": e.bahd.median(),
             "p90": e.bahd.quantile(0.9), "top1pct_share_of_sum": share}
        for v in (100, 1000):
            s_ = e[e.gt_vol >= v]
            r[f"mean_gt_ge_{v}"] = s_.bahd.mean()
            r[f"n_gt_ge_{v}"] = len(s_)
        top = e.nlargest(3, "bahd")
        r["worst_cases"] = "; ".join(f"{t.pid}/{t.combo} |G|={t.gt_vol} |S|={t.pred_vol} "
                                     f"bAHD={t.bahd:.0f}" for t in top.itertuples())
        rows.append(r)
        print(f"    {g}: mean {r['mean']:9.2f}  median {r['median']:6.2f}  p90 {r['p90']:8.2f}"
              f"  | top 1% of cases = {share:.0%} of the sum"
              f"  | mean if |G| ≥ 100 vox {r['mean_gt_ge_100']:8.2f}, ≥ 1000 vox "
              f"{r['mean_gt_ge_1000']:7.2f}")
        print(f"       worst: {r['worst_cases']}")
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def label_set_table(df, pinfo, regions, out_csv):
    """ALL4 Dice by the label set present in the GT — shows whether a low
    TC/ET score comes from how the GT was annotated."""
    if "labels_present" not in pinfo:
        return
    m = df[df.combo == "1111"].merge(
        pinfo[["labels_present"]].rename_axis("pid").reset_index(), on="pid")
    m["labels_present"] = "{" + m.labels_present.fillna("").astype(str) + "}"
    t = m.pivot_table(index="labels_present", columns="region", values="dice",
                      aggfunc="mean").reindex(columns=list(regions)) * 100
    cnt = m[m.region == "WT"].groupby("labels_present").pid.nunique()
    fail = (m.assign(f=m.status.isin(["FP", "FN"]))
            .pivot_table(index="labels_present", columns="region", values="f",
                         aggfunc="mean").reindex(columns=list(regions)) * 100)
    out = t.round(1).add_suffix("_dice").join(fail.round(0).add_suffix("_fail%"))
    out.insert(0, "n", cnt)
    out = out.sort_values("n", ascending=False)
    out.to_csv(out_csv)
    print("\n  ALL4 (F+Tc+T1+T2) Dice % and failure % by the labels present in the GT:")
    with pd.option_context("display.width", 160):
        print("    " + out.to_string().replace("\n", "\n    "))


def compare_reference(pc, regions, path, out_csv):
    """Per-combo check against the previous utsw_eval.py results JSON. Dice,
    surface AHD (its 'bAHD') and fail rates must agree if the inference and
    the label grouping are the same; only the bAHD definition differs."""
    if not path or not os.path.exists(path):
        return
    ref = json.load(open(path))
    rows = []
    t = pc.set_index("combo")
    for k in COMBO_KEYS:
        if k not in ref or k not in t.index:
            continue
        r = {"combo": k, "mods": MODS[k]}
        for g in regions:
            if g not in ref[k]:
                continue
            n = t.loc[k, f"{g}_n_FP"] + t.loc[k, f"{g}_n_FN"]
            r[f"{g}_dice_old"] = 100 * ref[k][g]
            r[f"{g}_dice_new"] = t.loc[k, f"{g}_dice"]
            r[f"{g}_sAHD_old"] = ref[k].get(f"{g}_bAHD", np.nan)
            r[f"{g}_sAHD_new"] = t.loc[k, f"{g}_sahd"]
            r[f"{g}_bAHD_eq16_new"] = t.loc[k, f"{g}_bahd"]
            r[f"{g}_fail_old"] = 100 * ref[k].get(f"{g}_fail", np.nan)
            r[f"{g}_fail_new"] = t.loc[k, f"{g}_fail_pct"]
        rows.append(r)
    if not rows:
        print(f"  [reference] {path}: no matching combos")
        return
    c = pd.DataFrame(rows)
    c.to_csv(out_csv, index=False)
    print(f"\n  Reference check vs {path} (previous utsw_eval.py run):")
    for g in regions:
        if f"{g}_dice_old" not in c:
            continue
        dd = (c[f"{g}_dice_new"] - c[f"{g}_dice_old"]).abs().max()
        ds = (c[f"{g}_sAHD_new"] - c[f"{g}_sAHD_old"]).abs().max()
        df_ = (c[f"{g}_fail_new"] - c[f"{g}_fail_old"]).abs().max()
        print(f"    {g}: max |ΔDice| {dd:.3f} pp   max |ΔsAHD| {ds:.3f} mm   "
              f"max |Δfail| {df_:.2f} pp   → bAHD (Eq.16) Mean-15 "
              f"{c[f'{g}_bAHD_eq16_new'].mean():.3f} mm vs old surface "
              f"{c[f'{g}_sAHD_old'].mean():.3f} mm")
    print("    (agreement within ~0.1 pp / 0.05 mm = same inference and labels; the "
          "only change is the bAHD formula. Larger gaps: different data folder, "
          "patients or label grouping.)")


# ═════════════════════════════════════════════════════════════════════════════
# H. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


DEFAULT_CKPT = os.environ.get("BACKBONE_CKPT", "latest.pt")


def resolve_ckpt():
    """--ckpt if it exists; otherwise the default path, then ab_config.BASE_CKPT.
    The SHA-256 printed afterwards is what proves which weights were used."""
    tried = []
    cands = [args.ckpt, DEFAULT_CKPT]
    try:
        import ab_config as C
        cands.append(getattr(C, "BASE_CKPT", None))
    except Exception:
        pass
    for p in cands:
        if not p:
            continue
        p = os.path.expanduser(str(p))
        if os.path.isfile(p):
            if args.ckpt and os.path.abspath(p) != os.path.abspath(
                    os.path.expanduser(args.ckpt)):
                print(f"  [warn] --ckpt {args.ckpt} not found → using {p}")
            return p
        tried.append(p)
    raise SystemExit("  STOP: checkpoint not found. Tried:\n    " + "\n    ".join(tried)
                     + "\n  Pass the real file: --ckpt /mnt/e/.../latest.pt")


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
    epoch = ck.get("epoch") if isinstance(ck, dict) else None
    return model, epoch


def make_synthetic(root, n=6):
    """Small UTSW-like cohort: raw labels in 'seg' with the BraTS-2013 scheme
    (1 NCR, 2 ED, 3 NET, 4 ET), incl. a label-3-only and an ET-negative case."""
    os.makedirs(os.path.join(root, "cases"), exist_ok=True)
    rng = np.random.default_rng(1)
    rows, ids = [], []
    zz, yy, xx = np.mgrid[:64, :56, :40]          # non-cubic, like 240x240x155
    for i in range(n):
        pid = f"BT{i:04d}"
        brain = ((zz - 32) / 29) ** 2 + ((yy - 28) / 25) ** 2 + ((xx - 20) / 18) ** 2 < 1
        c = np.array([rng.integers(42, 52), rng.integers(20, 34), rng.integers(16, 24)])
        if i == 5:
            c[0] = 58                             # tumour partly outside the brain
        rr = ((zz - c[0]) / 8) ** 2 + ((yy - c[1]) / 6) ** 2 + ((xx - c[2]) / 5) ** 2
        lab = np.zeros(brain.shape, np.uint8)
        if i == 0:                                   # label-3-only annotation
            lab[rr < 0.6] = 3
        else:
            lab[rr < 1] = 2
            lab[rr < 0.45] = 1
            lab[(rr < 0.3) & (rr > 0.1)] = 3
            if i % 3:                                # ET present
                lab[(rr < 0.45) & (rr > 0.3)] = 4
        x = (rng.normal(0, 1, (4,) + brain.shape) * 0.3 + brain + (lab > 0)).astype(
            np.float32) * brain
        seg = (lab > 0).astype(np.uint8) if args.selftest_wt_only else lab
        np.savez_compressed(os.path.join(root, "cases", f"{pid}.npz"), x=x, seg=seg)
        rows.append({"Subject ID": pid, "WHO Grade": "4" if i % 3 else "2"})
        ids.append(pid)
    pd.DataFrame(rows).to_csv(os.path.join(root, "labels_utsw.csv"), index=False)
    with open(os.path.join(root, "split_lists.json"), "w") as f:
        json.dump({"test": ids, "train": [], "val": []}, f)


def make_figures(df, regions, conv, cache_dir, fig_dir, gap):
    os.makedirs(fig_dir, exist_ok=True)
    plot_distributions(df, regions, os.path.join(fig_dir, "distribution_per_combo.png"),
                       args.dpi)
    if gap is not None:
        plot_gap(gap, regions, os.path.join(fig_dir, "internal_vs_external_dice.png"),
                 args.dpi)
    mode = args.viz_mode
    if mode == "auto":
        mode = "labels" if conv["has_full"] else "error"
    if mode == "labels" and not conv["has_full"]:
        print("  [viz] no seg_full → using --viz-mode error (WT)")
        mode = "error"
    vreg = args.viz_region if args.viz_region in regions else "WT"
    pids = sorted(df.pid.unique())
    if args.viz_pids:
        chosen = [p for p in args.viz_pids if p in set(pids)]
        if len(chosen) < len(args.viz_pids):
            print(f"  [viz] not evaluated, skipped: "
                  f"{sorted(set(args.viz_pids) - set(chosen))}")
    elif args.viz_all:
        chosen = pids
    elif args.viz_n > 0:
        m = df[df.region == "WT"].groupby("pid").dice.mean().sort_values()
        pos = np.unique(np.round(np.linspace(0, len(m) - 1, min(args.viz_n, len(m))))
                        .astype(int))
        chosen = list(m.index[pos])
        print("  [viz] patients by Mean-15 WT Dice (worst → best): " +
              ", ".join(f"{p} ({100 * m[p]:.1f}%)" for p in chosen))
    else:
        chosen = []
    lut = {}
    if chosen:
        sel = df[df.pid.isin(chosen)]
        lut = {(r.pid, r.combo, r.region): {"dice": r.dice, "bahd": r.bahd,
                                            "status": r.status}
               for r in sel.itertuples(index=False)}
    nfig = 0
    for pid in chosen:
        p = os.path.join(cache_dir, f"{pid}.npz")
        if not os.path.exists(p):
            print(f"  [viz] no slice cache for {pid} (evaluated before caching existed?)")
            continue
        cache = np.load(p)
        sub = os.path.join(fig_dir, "patients")
        os.makedirs(sub, exist_ok=True)
        for pl in args.viz_planes:
            tag = "labels" if mode == "labels" else f"error{vreg}"
            plot_patient(pid, pl, cache, lut, regions, mode, vreg, args.viz_bg,
                         os.path.join(sub, f"{pid}_{pl}_{tag}.png"), args.dpi)
            nfig += 1
    print(f"  [viz] {nfig} patient figure(s) + summary figures → {fig_dir}")


def main():
    global ACC_DEVICE
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out = args.out or f"./seg_external_{args.cohort.lower()}"
    if args.selftest:
        out = out.rstrip("/") + "_selftest"       # never mixes with real results
        args.data_dir = os.path.join(out, "_synthetic")
        args.patch, args.n_boot = 32, 200
        brute_force_check()
        make_synthetic(args.data_dir)
    os.makedirs(out, exist_ok=True)
    cache_dir = os.path.join(out, "viz_cache")
    os.makedirs(cache_dir, exist_ok=True)
    pred_dir = os.path.join(out, "pred")
    if args.save_pred:
        os.makedirs(pred_dir, exist_ok=True)
    csv_path = os.path.join(out, "per_patient_metrics.csv")
    meta_path = os.path.join(out, "csv_meta.json")
    pinfo_path = os.path.join(out, "patient_info.csv")

    ids = list_ids()
    if args.limit:
        ids = ids[:args.limit]
    print(f"  {args.cohort}: {len(ids)} patients from {args.data_dir}")

    old = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if args.summary_only:
        if not os.path.exists(csv_path):
            raise SystemExit(f"  STOP: {csv_path} not found — run the evaluation first")
        conv = old.get("labels") or {"has_full": False, "tc": None, "et": None}
        ck_meta = {k: old.get(k) for k in ("ckpt", "epoch", "sha256")}
        model = None
    else:
        conv = detect_label_convention(ids)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            use_cpu = args.acc_device == "cpu" or (args.acc_device == "auto" and gb < 12)
            ACC_DEVICE = torch.device("cpu") if use_cpu else device
            print(f"  GPU {gb:.1f} GB → subset buffer on {ACC_DEVICE}")
        if args.selftest:
            model, epoch = MMTSeg().to(device).eval(), None
            ck_meta = {"ckpt": "random-init (selftest)", "epoch": None, "sha256": None}
        else:
            ckpt = resolve_ckpt()
            model, epoch = load_model(ckpt, device)
            ck_meta = {"ckpt": ckpt, "epoch": epoch, "sha256": sha256(ckpt)}
            print(f"  checkpoint {ckpt}\n    epoch {epoch}  sha256 "
                  f"{ck_meta['sha256'][:16]}…  mamba_ssm={MAMBA_OK}  (compare with "
                  f"run_meta.json of the BraTS 2018 evaluation)")
        if old:
            if old.get("sha256") and ck_meta.get("sha256") and old["sha256"] != ck_meta["sha256"]:
                raise SystemExit(f"  STOP: {csv_path} was made with checkpoint "
                                 f"{old['sha256'][:16]}…; use another --out")
            ol = old.get("labels") or {}
            if ol and (ol.get("tc") != conv.get("tc") or ol.get("et") != conv.get("et")):
                raise SystemExit(f"  STOP: label grouping {conv.get('tc')}/{conv.get('et')} "
                                 f"differs from the saved run {ol.get('tc')}/{ol.get('et')}; "
                                 f"use another --out")
        json.dump({**ck_meta, "labels": conv, "data_dir": args.data_dir},
                  open(meta_path, "w"), indent=1, default=str)

    regions = REGIONS_ALL if conv["has_full"] else ("WT",)
    lab = load_labels()

    # ── inference (resumable: one CSV block per patient) ──────────────────────
    done = set()
    if os.path.exists(csv_path):
        done = set(pd.read_csv(csv_path, usecols=["pid"], dtype={"pid": str}).pid)
        if not args.summary_only:
            print(f"  resuming: {len(done & set(ids))} patients already evaluated")
    pinfo = (pd.read_csv(pinfo_path, dtype={"pid": str}).set_index("pid")
             if os.path.exists(pinfo_path) else pd.DataFrame())
    todo = [] if args.summary_only else [p for p in ids if p not in done]
    if args.save_pred and not args.summary_only:
        nopred = [p for p in ids if p in done
                  and not os.path.exists(os.path.join(pred_dir, f"{p}.npz"))]
        if nopred:
            print(f"  [warn] {len(nopred)} already-evaluated patient(s) have no saved "
                  f"prediction (run before v4): {nopred[:5]} … — utsw_rescore.py cannot "
                  f"re-score them. Use a new --out for a complete set.")
    pool = ProcessPoolExecutor(args.workers) if (args.workers > 1 and todo) else None
    verified, t0 = 0, time.time()
    for i, pid in enumerate(todo):
        with np.load(case_path(pid)) as z:
            x = z["x"].astype(np.float32)
            gt_m, gt_disp, present = gt_regions(z, conv)
        assert x.shape[0] == 4 and x.shape[1:] == gt_m["WT"].shape, (pid, x.shape)
        probs = sliding_all_subsets(model, x, device, args.patch, args.overlap)

        if verified < args.verify_patients:
            worst = 0.0
            for c in ((1, 1, 1, 1), (0, 1, 0, 0), (1, 0, 0, 1)):
                lit = sliding_literal(model, x, c, device, args.patch, args.overlap)
                worst = max(worst, float(np.abs(lit - probs[ALL_COMBOS.index(c)]).max()))
            print(f"  [verify] fast vs literal masked forward on {pid}: "
                  f"max |Δp| = {worst:.2e}")
            assert worst < 1e-3, "fast path diverges from the literal path"
            verified += 1

        save_viz_cache(cache_dir, pid, x, gt_m, gt_disp, probs, regions)
        if args.save_pred:
            save_pred(pred_dir, pid, probs)
        jobs = []
        for k, key in enumerate(COMBO_KEYS):
            for ci, g in enumerate(REGIONS_ALL):
                if g in regions:
                    jobs.append((key, g, gt_m[g], probs[k, ci] >= 0.5))
        del probs
        res = list(pool.map(_metrics_job, jobs, chunksize=3)) if pool \
            else [_metrics_job(j) for j in jobs]
        rows = pd.DataFrame(res)
        rows.insert(0, "pid", pid)
        rows.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
        info = {"pid": pid, "wt_vol": int(gt_m["WT"].sum()),
                **brain_overlap(x, gt_m["WT"]),
                "et_present": bool(gt_m["ET"].any()) if "ET" in gt_m else np.nan,
                "wt_touches_border": touches_border(gt_m["WT"]),
                "labels_present": present, "shape": "x".join(map(str, x.shape[1:]))}
        append_pinfo(pinfo_path, info)
        del jobs, res, x, gt_m, gt_disp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        el = time.time() - t0
        eta = el / (i + 1) * (len(todo) - i - 1)
        print(f"  [{i + 1}/{len(todo)}] {pid}  {el / 60:.1f} min, ETA {eta / 60:.0f} min",
              flush=True)
    if pool:
        pool.shutdown()

    # ── summary ───────────────────────────────────────────────────────────────
    df = pd.read_csv(csv_path, dtype={"combo": str, "pid": str})
    df["combo"] = df.combo.str.zfill(4)
    df = df.loc[df.pid.isin(set(ids)).values].copy()
    if df.empty:
        raise SystemExit(f"  STOP: no results for the {len(ids)} listed patients in {csv_path}")
    df["bahd_pen"] = df["bahd"].fillna(BRATS_MAX_DIST)
    n = df.pid.nunique()
    if n < len(ids):
        print(f"  [warn] {n} of {len(ids)} patients evaluated so far")
    pinfo = pd.read_csv(pinfo_path, dtype={"pid": str}).drop_duplicates("pid",
                                                                          keep="last")
    pinfo = pinfo.set_index("pid").reindex(sorted(df.pid.unique()))
    pinfo = fill_missing_overlap(pinfo)
    pinfo.reset_index().rename(columns={"index": "pid"}).to_csv(pinfo_path, index=False)
    excl = read_id_list(args.exclude_ids)
    if args.exclude_misregistered:
        dp = os.path.join(args.data_dir, "diagnose_cases.csv")
        if not os.path.exists(dp):
            raise SystemExit(f"  STOP: {dp} not found — run utsw_preprocess.py --diagnose")
        dg = pd.read_csv(dp, dtype={"patient_id": str})
        mis = set(dg.loc[dg.verdict.str.startswith("misregistered"), "patient_id"])
        print(f"  [exclude] misregistered GT (diagnose_cases.csv): {sorted(mis)}")
        excl |= mis
    if args.min_inside_brain is not None:
        low = set(pinfo.index[pinfo.inside_brain_frac < args.min_inside_brain])
        print(f"  [exclude] {len(low)} patient(s) with < {args.min_inside_brain:.0%} of "
              f"the GT tumour inside the brain mask")
        excl |= low
    if excl:
        excl &= set(pinfo.index)
        print(f"  [exclude] {len(excl)} patient(s) left out of this summary")
        df = df[~df.pid.isin(excl)].copy()
        pinfo = pinfo.drop(index=sorted(excl))
        n = df.pid.nunique()
    if lab is not None and lab["grade"].notna().any():
        pinfo["grade"] = lab["grade"].reindex(pinfo.index)
        print(f"  [labels] grade from {lab.attrs.get('source')}: "
              f"{int(pinfo.grade.notna().sum())}/{len(pinfo)} patients matched")

    pc = per_combo_table(df, regions)
    print_per_combo(pc, regions, n)
    compare_reference(pc, regions, args.reference_json,
                      os.path.join(out, "reference_check.csv"))
    m15 = mean15_table(df, regions, args.n_boot)
    print_mean15(m15)

    print("\n  Cohort facts:")
    print(f"    patients {n}; volume shape(s) "
          f"{ {k: int(v) for k, v in pinfo['shape'].value_counts().items()} if 'shape' in pinfo else '?'}; "
          f"WT touching the volume border (possibly truncated): "
          f"{int(pinfo.wt_touches_border.sum())}")
    ib = pinfo.inside_brain_frac
    print(f"    GT tumour inside the brain mask: median {ib.median():.3f}, "
          f"<0.99: {int((ib < 0.99).sum())}, <0.95: {int((ib < 0.95).sum())}, "
          f"<0.80: {int((ib < 0.80).sum())}, <0.50: {int((ib < 0.50).sum())}  "
          f"(voxels outside are zero in every input)")
    if "labels_present" in pinfo and pinfo.labels_present.notna().any():
        vc = pinfo.labels_present.fillna("").astype(str).value_counts()
        print("    label sets in the GT: " + ", ".join(
            f"{{{k}}}: {v}" for k, v in vc.items()))
    if "ET" in regions:
        print(f"    ET-negative patients (no enhancing tumour in GT): "
              f"{int((~pinfo.et_present.astype(bool)).sum())} of {n}  "
              f"— ET 'FP' failures can only occur in these")
    if "grade" in pinfo:
        print(f"    grade: HGG {int((pinfo.grade == 0).sum())}, "
              f"LGG {int((pinfo.grade == 1).sum())}, unknown {int(pinfo.grade.isna().sum())}")

    sg = subgroup_tables(df, pinfo, regions, args.n_boot)
    print("\n  Subgroups (Mean-15: Dice % / bAHD mean mm / bAHD median mm / fail %):")
    for lbl, e in sg.groupby("subset", sort=False):
        print(f"    {lbl:<36} n={int(e.n_patients.iloc[0]):<4}" + "   ".join(
            f"{r.region} {r.dice:6.2f} / {r.bahd:8.2f} / {r.bahd_med15:5.2f} / "
            f"{r.fail_pct:4.1f}" for r in e.itertuples()))
    bahd_robustness(df, regions, os.path.join(out, "bahd_robustness.csv"))
    label_set_table(df, pinfo, regions, os.path.join(out, "dice_by_label_set.csv"))

    internal = load_internal(args.internal_summary, regions)
    gap = None
    if internal is not None:
        gap = generalisation_gap(pc, m15, internal, regions)
        gap.to_csv(os.path.join(out, "generalisation_gap.csv"), index=False)
    elif not args.selftest:
        print(f"\n  [gap] {args.internal_summary} not found — headline only "
              f"(BraTS 2018 test, Mean-15 Dice WT/TC/ET "
              f"{'/'.join(map(str, INTERNAL_FALLBACK['dice']))}); pass "
              f"--internal-summary <mmtseg_eval_v3/summary_test.csv> for per-combo gaps")

    mrow = {"combo": "MEAN15", "mods": ""}
    for _, r in m15.iterrows():
        for m in ("dice", "hd95", "bahd", "bahd_pen", "ahd_surface"):
            mrow[f"{r.region}_{m}"] = r[m]
            mrow[f"{r.region}_{m}_lo"] = r[f"{m}_lo"]
            mrow[f"{r.region}_{m}_hi"] = r[f"{m}_hi"]
        mrow[f"{r.region}_fail_pct"] = r.fail_pct
    pd.concat([pc, pd.DataFrame([mrow])], ignore_index=True).to_csv(
        os.path.join(out, "summary_per_combo.csv"), index=False)
    m15.to_csv(os.path.join(out, "summary_mean15.csv"), index=False)
    sg.to_csv(os.path.join(out, "summary_subgroups.csv"), index=False)
    meta = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "cohort": args.cohort,
            **ck_meta, "data_dir": args.data_dir, "n_patients": n,
            "labels": conv, "regions": list(regions), "patch": args.patch,
            "overlap": args.overlap, "threshold": 0.5, "n_boot": args.n_boot,
            "et_postprocessing": "none", "mamba_ssm": MAMBA_OK,
            "pred_dir": pred_dir if args.save_pred else None,
            "pred_format": "bits = packbits(prob >= 0.5) of (15 combos [COMBO_KEYS], "
                           "3 regions [WT,TC,ET], X, Y, Z)",
            "bahd_definition": "MMTSeg Eq.16: (GtoS/|G| + StoG/|G|)/2, voxel sets",
            "hd95_definition": "95th pct of symmetric surface distances "
                               f"(6-connected); {BRATS_MAX_DIST} mm if one mask empty",
            "empty_conventions": "both empty: Dice 1, HD95 0, bAHD 0; one empty: "
                                 "Dice 0, HD95 373.13, bAHD undefined (fail; "
                                 "bahd_pen = 373.13)"}
    with open(os.path.join(out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)

    make_figures(df, regions, conv, cache_dir, os.path.join(out, "figures"), gap)
    if args.selftest and args.save_pred:
        p0 = sorted(df.pid.unique())[0]
        pr = load_pred(os.path.join(pred_dir, f"{p0}.npz"))
        with np.load(case_path(p0)) as z:
            gm, _, _ = gt_regions(z, conv)
        k = COMBO_KEYS.index("1111")
        for ci, g in enumerate(REGIONS_ALL):
            if g not in regions:
                continue
            r = pair_metrics(gm[g], pr[k, ci])
            row = df[(df.pid == p0) & (df.combo == "1111") & (df.region == g)].iloc[0]
            assert abs(r["dice"] - row.dice) < 1e-9 and r["pred_vol"] == row.pred_vol, (g, r, row)
        print(f"  [selftest] saved predictions reproduce the stored metrics ({p0}, ALL4) — OK")
    print(f"\n  → {out}/  (per_patient_metrics.csv, summary_*.csv, run_meta.json, figures/)")


if __name__ == "__main__":
    main()
