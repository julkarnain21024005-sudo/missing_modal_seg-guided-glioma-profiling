# ══════════════════════════════════════════════════════════════════════════════
# MMTSeg - Unseen Evaluation on UPENN-GBM  (bAHD = MMTSeg paper Eq. 16)
# ══════════════════════════════════════════════════════════════════════════════
"""
ONLY CHANGE vs the previous version: the bAHD calculator.
The previous _avg_hausdorff_single() computed the mean symmetric SURFACE
distance ½[mean d(∂S→∂G) + mean d(∂G→∂S)] — a valid metric, but not the one
the MMTSeg paper reports. It now computes the paper's Eq. 16 (balanced
average Hausdorff distance) on the full voxel sets G (ground truth) and S
(prediction):

    bAHD = ( GtoS/|G| + StoG/|G| ) / 2
    GtoS = sum over g in G of min_s d(g, s)
    StoG = sum over s in S of min_g d(s, g)

identical to mmtseg_eval_v3.pair_metrics() (BraTS 2018) and utsw_eval.py.
Empty-mask handling, failure counting, labels, inference, Dice and the
aggregation are unchanged. Results go to eval_results_upenn_eq16.json so the
surface-distance results are not overwritten.

VOXEL SPACING — the one assumption this does NOT verify
─────────────────────────────────────────────────────────
sampling=(1.0, 1.0, 1.0) makes the reported distances true millimetres ONLY
if the preprocessed 128^3 volumes are genuinely 1mm isotropic for every
cohort. BraTS is released at 1mm^3 by the challenge organisers, and
UPenn-GBM's structural series are likewise distributed pre-registered to a
1mm^3 atlas (Bakas et al., Scientific Data 2022) -- so this is very likely
correct for both. It is NOT independently verified here for whatever your
own preprocessing pipeline produced when it resampled to 128^3, since a
naive resize-to-128 (rather than resample-to-1mm-then-crop) would silently
break this assumption without changing anything else about the output. If
you have the original NIfTI headers, confirm with
`nibabel.load(path).header.get_zooms()` before trusting the mm units in
print; if the true spacing isn't 1mm isotropic, pass it via VOXEL_SPACING
below and the same fix propagates automatically since sampling is threaded
through every call site.
"""

import os, gc, json, warnings, itertools, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import (distance_transform_edt, binary_erosion,
                           generate_binary_structure)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ── 1. Configuration ─────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"GPU : {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

DATA_DIR    = os.environ.get('UPENN_PRE', 'UPENN_Preprocessed_v2')
RESUME_CKPT     = os.environ.get('BACKBONE_CKPT', 'latest.pt')   # release: the reported backbone (the collected cell pointed to the no-MFD ablation checkpoint)
VIS_DIR     = os.path.join(os.environ.get('SEG_EVAL_OUT', '.'), 'upenn_visualizationsCorrected')
os.makedirs(VIS_DIR, exist_ok=True)

# See the module docstring -- verify this against your actual preprocessing
# pipeline's output spacing before trusting the mm units in the printed table.
VOXEL_SPACING = (1.0, 1.0, 1.0)

MODALITY_NAMES = ['FLAIR', 'T1ce', 'T1', 'T2']
N_MOD, N_CLS = 4, 3
CH = (32, 64, 128, 256, 256)
BOTTLENECK_DIM, ATTN_HEADS, MLP_RATIO = CH[4], 4, 2

ALL_COMBOS = []
for r in range(1, N_MOD + 1):
    for idxs in itertools.combinations(range(N_MOD), r):
        mask = [0] * N_MOD
        for i in idxs: mask[i] = 1
        ALL_COMBOS.append(tuple(mask))

# ── 2. Full Model Architecture (unchanged from your working version) ────────
class _PurePyTorchMamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = 16
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(in_channels=self.d_inner, out_channels=self.d_inner,
                                kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        residual = x
        x = self.in_proj(x)
        x = x.transpose(1, 2)
        x, z = x.chunk(2, dim=1)
        x = self.conv1d(x)[:, :, :x.shape[-1]]
        x = F.silu(x)
        x_dbl = self.x_proj(x.transpose(1, 2))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        h = x.new_zeros(x.shape[0], self.d_inner, self.d_state)
        ys = []
        for i in range(x.shape[2]):
            dt_i = dt[:, i].unsqueeze(-1)
            dA = torch.exp(dt_i * A)
            dB = dt_i * B[:, i].unsqueeze(1)
            h = dA * h + dB * x[:, :, i].unsqueeze(-1)
            y_i = (h * C[:, i].unsqueeze(1)).sum(-1)
            ys.append(y_i)
        y = torch.stack(ys, dim=1)
        y = y + x.transpose(1, 2) * self.D.unsqueeze(0).unsqueeze(0)
        y = y * F.silu(z.transpose(1, 2))
        out = self.out_proj(y)
        return residual + out


def make_mamba(d_model, d_state=16, d_conv=4, expand=2):
    try:
        from mamba_ssm import Mamba as _MambaSSM
        return _MambaSSM(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    except ImportError:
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
        self.enc = nn.ModuleList([_conv_block(in_ch if i==0 else chs[i-1], chs[i]) for i in range(5)])
        self.pool = nn.MaxPool3d(2)
    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.enc):
            x = layer(x)
            if i < 4:
                skips.append(x); x = self.pool(x)
        bottleneck = self.pool(x); skips.append(x)
        return skips, bottleneck


class _UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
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
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False), _conv_block(chs[0], chs[0]))
        self.head = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())
    def forward(self, bottleneck, skips):
        x = self.up5(bottleneck, skips[4])
        x = self.up4(x, skips[3])
        x = self.up3(x, skips[2])
        x = self.up2(x, skips[1])
        x = self.up1(x)
        return self.head(x)


class SegDecoder(nn.Module):
    def __init__(self, chs=CH, n_cls=N_CLS):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False), _conv_block(chs[0], chs[0]))
        self.head_final = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())
        self.ds_heads = nn.ModuleList([
            nn.Sequential(nn.Conv3d(chs[3-i], n_cls, 1), nn.Sigmoid())
            for i in range(4)
        ])
        self.upsample_to_full = nn.Upsample(size=(128, 128, 128), mode='trilinear', align_corners=False)
    def forward(self, bottleneck, avg_skips):
        x5 = self.up5(bottleneck, avg_skips[4])
        x4 = self.up4(x5, avg_skips[3])
        x3 = self.up3(x4, avg_skips[2])
        x2 = self.up2(x3, avg_skips[1])
        x1 = self.up1(x2)
        final = self.head_final(x1)
        deep_outs = [
            self.upsample_to_full(self.ds_heads[0](x5)),
            self.upsample_to_full(self.ds_heads[1](x4)),
            self.upsample_to_full(self.ds_heads[2](x3)),
            self.upsample_to_full(self.ds_heads[3](x2)),
        ]
        return final, deep_outs


class UFE(nn.Module):
    def __init__(self, d_model=BOTTLENECK_DIM, n_heads=ATTN_HEADS, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model); self.norm2 = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * mlp_ratio), nn.GELU(), nn.Linear(d_model * mlp_ratio, d_model))
    def forward(self, feat):
        B, C, H, W, D = feat.shape; N = H * W * D
        x = feat.reshape(B, C, N).transpose(1, 2)
        x_ln = self.norm1(x)
        attn_out, _ = self.mhsa(x_ln, x_ln, x_ln)
        mba_out = self.mamba(x_ln)
        x = x + attn_out + mba_out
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
        B, C, H, W, D = features[0].shape; N = H * W * D
        seqs = []
        for m, feat in enumerate(features):
            s = feat.reshape(B, C, N).transpose(1, 2)
            seqs.append(s * deltas[:, m].view(B, 1, 1))
        x = torch.cat(seqs, dim=1); x_ln = self.norm(x)
        F_trans, _ = self.mhsa(x_ln, x_ln, x_ln)
        F_conv = self.mamba(x_ln)
        fused = (F_trans + F_conv).reshape(B, self.n_mod, N, C).mean(dim=1)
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
        n_levels = len(all_skips_m[0]); avg = []
        for l in range(n_levels):
            acc = all_skips_m[0][l].new_zeros(all_skips_m[0][l].shape)
            denom = delta.sum(1).clamp(min=1.0)
            for m in range(self.n_mod):
                dm = delta[:, m].view(-1, *([1] * (acc.ndim - 1)))
                acc = acc + all_skips_m[m][l] * dm
            avg.append(acc / denom.view(-1, *([1] * (acc.ndim - 1))))
        return avg
    @torch.no_grad()
    def forward_inference(self, xm_list, delta):
        all_skips_m, all_bots_m = [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            all_skips_m.append(sk); all_bots_m.append(bt)
        enh = [self.ufe[m](all_bots_m[m]) for m in range(self.n_mod)]
        f_fusion = self.cmf(enh, delta)
        avg_sk = self._avg_skips(all_skips_m, delta)
        seg, _ = self.seg_dec(f_fusion, avg_sk)
        return seg


# ── 3. Dataset & Sliding Window ──────────────────────────────────────────────
class BraTS2018Dataset(Dataset):
    def __init__(self, ids, data_dir):
        self.ids = ids
        self.cases_dir = os.path.join(data_dir, 'cases')
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        pid = self.ids[idx]
        data = np.load(os.path.join(self.cases_dir, f'{pid}.npz'))
        x = data['x'].astype(np.float32)
        seg = data['seg'].astype(np.int64)
        return {
            'xm_list': [torch.from_numpy(x[m:m+1]) for m in range(4)],
            'seg': torch.from_numpy(seg),
            'pid': pid
        }


def collate_fn(batch):
    xm_list = [torch.stack([b['xm_list'][m] for b in batch]) for m in range(N_MOD)]
    return {'xm_list': xm_list, 'seg': torch.stack([b['seg'] for b in batch]), 'pid': [b['pid'] for b in batch]}


def sliding_window_inference(model, xm_list, delta, patch_size=128, overlap=0.5):
    B, C, H, W, D = xm_list[0].shape
    pad_h = max(0, patch_size - H); pad_w = max(0, patch_size - W); pad_d = max(0, patch_size - D)
    if pad_h > 0 or pad_w > 0 or pad_d > 0:
        xm_list = [F.pad(xm, (0, pad_d, 0, pad_w, 0, pad_h), mode='constant', value=0) for xm in xm_list]
        B, C, H, W, D = xm_list[0].shape

    stride = int(patch_size * (1 - overlap))
    def get_starts(dim_size):
        if dim_size <= patch_size: return [0]
        starts = list(range(0, dim_size - patch_size + 1, stride))
        if starts[-1] + patch_size < dim_size:
            starts.append(dim_size - patch_size)
        return starts

    starts_h, starts_w, starts_d = get_starts(H), get_starts(W), get_starts(D)
    out_shape = (B, N_CLS, H, W, D)
    output_sum = torch.zeros(out_shape, device=xm_list[0].device, dtype=torch.float32)
    count_map = torch.zeros(out_shape, device=xm_list[0].device, dtype=torch.float32)

    for sh in starts_h:
        for sw in starts_w:
            for sd in starts_d:
                patch_list = [xm[:, :, sh:sh+patch_size, sw:sw+patch_size, sd:sd+patch_size] for xm in xm_list]
                pred_patch = model.forward_inference(patch_list, delta)
                output_sum[:, :, sh:sh+patch_size, sw:sw+patch_size, sd:sd+patch_size] += pred_patch.float()
                count_map[:, :, sh:sh+patch_size, sw:sw+patch_size, sd:sd+patch_size] += 1.0

    output = output_sum / count_map.clamp(min=1.0)
    output = output[:, :, :H-pad_h, :W-pad_w, :D-pad_d]
    return output


# ── 4. Metrics  ───────────────────────────────────────────────────────────────
@torch.no_grad()
def dice_scores(pred, target_raw, smooth=1e-6):
    p = (pred >= 0.5).float()
    wt_t = (target_raw > 0).float()
    tc_t = torch.isin(target_raw, torch.tensor([1, 4], device=target_raw.device)).float()
    et_t = (target_raw == 4).float()
    def _d(pp, tt):
        B = pp.shape[0]; pp = pp.reshape(B,-1); tt = tt.reshape(B,-1)
        return ((2*(pp*tt).sum(1)+smooth) / (pp.sum(1)+tt.sum(1)+smooth)).mean().item()
    return {'WT': _d(p[:,0], wt_t), 'TC': _d(p[:,1], tc_t), 'ET': _d(p[:,2], et_t)}


# bAHD = MMTSeg paper Eq. 16 (balanced average Hausdorff distance) on voxel
# sets — the same implementation as mmtseg_eval_v3.pair_metrics() (BraTS 2018).
def _crop_to_union(a, b, pad=2):
    """Restrict both masks to the bounding box of their union (+pad). Exact:
    every nearest G or S voxel lies inside that box; it only saves time."""
    idx = np.nonzero(a | b)
    sl = tuple(slice(max(0, int(i.min()) - pad), int(i.max()) + pad + 1) for i in idx)
    return a[sl], b[sl]


def _avg_hausdorff_single(pred_bin, gt_bin, voxel_spacing=VOXEL_SPACING):
    """bAHD (Eq. 16) = (GtoS/|G| + StoG/|G|) / 2 over all voxels of G and S.
    Returns 0.0 when both masks are empty and None when exactly one is empty
    (tracked as a failure, as before)."""
    pred_bin = pred_bin.astype(bool)
    gt_bin = gt_bin.astype(bool)

    if not pred_bin.any() and not gt_bin.any():
        return 0.0
    if not pred_bin.any() or not gt_bin.any():
        return None

    s, g = _crop_to_union(pred_bin, gt_bin)
    n_g = float(g.sum())
    dist_to_g = distance_transform_edt(~g, sampling=voxel_spacing)   # to nearest G voxel
    dist_to_s = distance_transform_edt(~s, sampling=voxel_spacing)   # to nearest S voxel
    g_to_s = float(dist_to_s[g].sum())      # GtoS
    s_to_g = float(dist_to_g[s].sum())      # StoG
    return (g_to_s / n_g + s_to_g / n_g) / 2.0


@torch.no_grad()
def bahd_scores(pred, target_raw):
    """Per-class bAHD (Eq. 16) over well-defined cases, plus fail_rate = the
    fraction of patients where exactly one side was empty -- added here to
    match the BraTS-2018 script, which already tracks this and the original
    UPenn version did not."""
    p = (pred >= 0.5).float().cpu().numpy()
    tgt = target_raw.cpu().numpy()
    wt_t = (tgt > 0).astype(np.float32)
    tc_t = np.isin(tgt, np.array([1, 4])).astype(np.float32)
    et_t = (tgt == 4).astype(np.float32)
    B = p.shape[0]

    out = {}
    for name, pred_c, gt_c in [('WT', p[:, 0], wt_t), ('TC', p[:, 1], tc_t), ('ET', p[:, 2], et_t)]:
        vals, fails = [], 0
        for b in range(B):
            v = _avg_hausdorff_single(pred_c[b], gt_c[b])
            if v is None:
                fails += 1
            else:
                vals.append(v)
        out[name] = float(np.mean(vals)) if vals else float('nan')
        out[f'{name}_fail_rate'] = fails / B
    return out


# ── 5. Visualization ──────────────────────────────────────────────────────────
def get_colored_mask(seg):
    rgb = np.zeros((*seg.shape, 3), dtype=np.float32)
    rgb[seg == 2] = [0.0, 1.0, 0.0]
    rgb[seg == 1] = [1.0, 0.0, 0.0]
    rgb[seg == 4] = [1.0, 1.0, 0.0]
    return rgb


def plot_comparison(xm_orig, seg_gt, seg_pred, combo_key, pid, save_dir):
    z = int(np.argmax(np.sum(seg_gt > 0, axis=(0, 1))))
    fig, axes = plt.subplots(1, 6, figsize=(24, 5))
    fig.suptitle(f"Unseen Eval (UPENN) | Patient {pid} | Input: {combo_key}", fontsize=16, fontweight='bold')
    titles = ['FLAIR', 'T1ce', 'T1', 'T2', 'Ground Truth', 'Prediction']
    for i, ax in enumerate(axes):
        if i < 4:
            ax.imshow(xm_orig[i, :, :, z], cmap='gray')
            if combo_key[i] == '0': ax.text(0.5, 0.5, 'MISSING', color='red', fontsize=14, ha='center', va='center', transform=ax.transAxes, fontweight='bold')
        elif i == 4:
            bg_idx = 1 if combo_key[1] == '1' else 0
            ax.imshow(xm_orig[bg_idx, :, :, z], cmap='gray')
            ax.imshow(get_colored_mask(seg_gt[:, :, z]), alpha=0.6)
        elif i == 5:
            bg_idx = 1 if combo_key[1] == '1' else 0
            ax.imshow(xm_orig[bg_idx, :, :, z], cmap='gray')
            ax.imshow(get_colored_mask(seg_pred[:, :, z]), alpha=0.6)
        ax.set_title(titles[i], fontsize=14); ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'vis_{combo_key}_{pid}.png'), dpi=120, bbox_inches='tight')
    plt.close()


# ── 6. Main Evaluation ────────────────────────────────────────────────────────
def main():
    print(f"\n{'═'*78}\n  MMTSeg  ─  Unseen Evaluation on UPENN-GBM  (bAHD = Eq. 16)\n{'═'*78}")
    with open(os.path.join(DATA_DIR, 'split_lists.json')) as f:
        test_ids = json.load(f)['test']
    print(f"  Test Set Size: {len(test_ids)} patients")
    print(f"  Voxel spacing assumed for bAHD: {VOXEL_SPACING} -- verify against")
    print(f"  your preprocessing pipeline's actual output spacing (see docstring).")

    test_ds = BraTS2018Dataset(test_ids, DATA_DIR)
    test_ld = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = MMTSeg().to(device)
    print(f"  Loading checkpoint: {RESUME_CKPT}")
    ck = torch.load(RESUME_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    model.eval()
    print(f"  Loaded weights from epoch {ck.get('epoch', 'N/A')}")

    results = {}
    for combo in ALL_COMBOS:
        key = ''.join(str(c) for c in combo)
        wt_s, tc_s, et_s = [], [], []
        wt_h, tc_h, et_h = [], [], []
        wt_fail, tc_fail, et_fail = [], [], []
        plotted_for_combo = False

        for batch in test_ld:
            xm = [v.to(device) for v in batch['xm_list']]
            seg = batch['seg'].to(device)
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)

            xm_masked = [xm[m] * dlt[:, m].view(1, 1, 1, 1, 1) for m in range(N_MOD)]
            pred = sliding_window_inference(model, xm_masked, dlt, patch_size=128, overlap=0.5)

            d = dice_scores(pred.float(), seg)
            h = bahd_scores(pred.float(), seg)
            wt_s.append(d['WT']); tc_s.append(d['TC']); et_s.append(d['ET'])
            wt_h.append(h['WT']); tc_h.append(h['TC']); et_h.append(h['ET'])
            wt_fail.append(h['WT_fail_rate']); tc_fail.append(h['TC_fail_rate']); et_fail.append(h['ET_fail_rate'])

            if not plotted_for_combo:
                xm_plot = np.stack([x[0, 0].cpu().numpy() for x in xm_masked])
                seg_gt_np = seg[0].cpu().numpy()
                p_np = pred[0].cpu().numpy()

                seg_pred_np = np.zeros_like(seg_gt_np)
                seg_pred_np[p_np[0] >= 0.5] = 2
                seg_pred_np[p_np[1] >= 0.5] = 1
                seg_pred_np[p_np[2] >= 0.5] = 4

                plot_comparison(xm_plot, seg_gt_np, seg_pred_np, key, batch['pid'][0], VIS_DIR)
                plotted_for_combo = True

            del pred, xm, seg, dlt, xm_masked
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        results[key] = {
            'mods': [MODALITY_NAMES[m] for m in range(4) if combo[m]],
            'WT': float(np.mean(wt_s)), 'TC': float(np.mean(tc_s)), 'ET': float(np.mean(et_s)),
            'WT_bAHD': float(np.nanmean(wt_h)), 'TC_bAHD': float(np.nanmean(tc_h)), 'ET_bAHD': float(np.nanmean(et_h)),
            'WT_fail': float(np.mean(wt_fail)), 'TC_fail': float(np.mean(tc_fail)), 'ET_fail': float(np.mean(et_fail)),
        }
        print(f"  Combo {key} ({'+'.join(results[key]['mods'])}) -> "
              f"WT:{results[key]['WT']*100:.2f}% TC:{results[key]['TC']*100:.2f}% ET:{results[key]['ET']*100:.2f}%")

    results['mean15'] = {
        'WT': float(np.mean([v['WT'] for v in results.values()])),
        'TC': float(np.mean([v['TC'] for v in results.values()])),
        'ET': float(np.mean([v['ET'] for v in results.values()])),
        'WT_bAHD': float(np.nanmean([v['WT_bAHD'] for v in results.values()])),
        'TC_bAHD': float(np.nanmean([v['TC_bAHD'] for v in results.values()])),
        'ET_bAHD': float(np.nanmean([v['ET_bAHD'] for v in results.values()])),
        'WT_fail': float(np.mean([v['WT_fail'] for v in results.values()])),
        'TC_fail': float(np.mean([v['TC_fail'] for v in results.values()])),
        'ET_fail': float(np.mean([v['ET_fail'] for v in results.values()])),
    }

    W = 130
    print(f"\n{'═' * W}")
    print(f"  {'Combo':<8}  {'Modalities':<25}  {'WT':>7}  {'TC':>7}  {'ET':>7}  "
          f"{'WT_bAHD':>9}  {'TC_bAHD':>9}  {'ET_bAHD':>9}  "
          f"{'WT_fail':>8}  {'TC_fail':>8}  {'ET_fail':>8}")
    print(f"  {'─' * W}")
    for key, v in results.items():
        if key == 'mean15': continue
        print(f"  {key:<8}  {'+'.join(v['mods']):<25}  {v['WT']*100:>6.2f}%  {v['TC']*100:>6.2f}%  {v['ET']*100:>6.2f}%  "
              f"{v['WT_bAHD']:>9.3f}  {v['TC_bAHD']:>9.3f}  {v['ET_bAHD']:>9.3f}  "
              f"{v['WT_fail']*100:>7.1f}%  {v['TC_fail']*100:>7.1f}%  {v['ET_fail']*100:>7.1f}%")
    m = results['mean15']
    print(f"  {'─' * W}")
    print(f"  {'MEAN 15':<8}  {'':25}  {m['WT']*100:>6.2f}%  {m['TC']*100:>6.2f}%  {m['ET']*100:>6.2f}%  "
          f"{m['WT_bAHD']:>9.3f}  {m['TC_bAHD']:>9.3f}  {m['ET_bAHD']:>9.3f}  "
          f"{m['WT_fail']*100:>7.1f}%  {m['TC_fail']*100:>7.1f}%  {m['ET_fail']*100:>7.1f}%")
    print(f"{'═' * W}")

    with open(os.path.join(VIS_DIR, 'eval_results_upenn_eq16.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✅ 15 comparative visualizations saved to: {VIS_DIR}")
    print(f"  ✅ Results saved to: {os.path.join(VIS_DIR, 'eval_results_upenn_eq16.json')}")


if __name__ == '__main__':
    main()
