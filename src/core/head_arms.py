"""
═══════════════════════════════════════════════════════════════════════════════
head_arms.py — candidate classification heads and training recipes for the
frozen MMTSeg feature cache (used by head_arms_study.py)
═══════════════════════════════════════════════════════════════════════════════
Every head takes the three cached tensors of run_pooled_locked_full.py
    f_en     (B, CH[4], 4, 4, 4)   CMF output
    seg_feat (B, CH[4], 8, 8, 8)   segmentation decoder, up5 output
    seg_pred (B, 3, 8, 8, 8)       segmentation masks: sigmoid WT / TC / ET
                                   probabilities, average-pooled to 8^3, i.e.
                                   the tumour occupancy of every 16^3 block
plus delta (B, 4), and returns (logits per task, prelim logits per task),
exactly like RadiomicsHead, so one training loop serves every arm.

HEADS
  radiomics  RadiomicsHead(use_mcfl=False), imported unchanged: the current
             model. The segmentation stream joins AFTER the SSM refinement:
                 h = fuse([SSM(f_cls), f_seg])
  early      EarlySegFusionHead (requested arm). The frozen segmentation
             masks and decoder features are fused with the extracted
             classification features BEFORE the SSM refinement, so the
             state-space scan runs over a tumour-aware map:
                 a   = sigmoid(conv3(seg_pred))          mask attention
                 f0  = fuse([f_cls * (1 + a), f_seg])    early fusion
                 h   = f0 + SSM(f0)                      residual refinement
                 z   = [avg(h), max(h), WT-weighted avg(h), delta-embedding]
             Same modules and parameter count as RadiomicsHead (+82 weights
             for the attention); prelim heads and the per-task blend with the
             classification-only path are kept. kernel=1 / smaller d_model
             gives the low-capacity variant.
  probe      PooledProbeHead: no convolution and no SSM over the grid. Each
             stream is summarised by global average, global max and the
             WT-weighted average, then one hidden layer (hidden=64) or none
             (hidden=0: a linear probe of the frozen features).

RECIPES
  orig    train_deep() of run_pooled_locked_full.py (AdamW lr 3e-4, wd 1e-4,
          logit-adjusted CE, aux x 0.25, grad-clip 1, cosine, no extras)
  reg     + channel dropout 0.2 on the frozen maps, label smoothing 0.1, EMA
          of the weights (0.99/step; the EMA weights are evaluated), AdamW
          wd 0.05, head dropout 0.5 (set in the arm)
  reg_kd  reg + distillation from the full-sequence view: the EMA head on
          the ALL4 features of the same patient is the teacher of the head on
          the random subset (KL, T = 2, weight 0.5, ramped over 5 epochs).
          Applies to every patient, also those without a 1p/19q label.

TUMOUR-ATTENTION ARMS (v1.4, all = early_reg_kd + one change; run with _e150)
  early_reg_kd_segatt   the (1 + a) attention also multiplies the segmentation stream
  early_reg_kd_zatt     z_pre (auxiliary heads, task-gate baseline) pools f_cls * (1 + a)
  early_reg_kd_segzatt  both of the above
  early_reg_kd_gate     a = learned gate in [0.1, 1] that starts as the WT map, on both
                        streams and z_pre: unlike 1 + a (>= 1) it can SUPPRESS background
  early_reg_kd_tumour   fixed map = WT occupancy dilated by one 16 mm block, on both
                        streams, z_pre and the read-out (h * m, pooled over the tumour
                        region only): the head can only read the tumour region
  Note: f_en is the CMF output of the frozen backbone, whose attention already mixed
  the whole volume into every cell; a head cannot undo that. These arms restrict
  where the HEAD reads, not what the backbone looked at.

FOUR-CATEGORY STUDY (v1.5; reference R0 = early_reg_kd, run as early_reg_kd_e150)
  Every arm is R0 + ONE change (a tag of MODS); new modules start as the identity / a
  zero residual where that is possible, and are created after the v1.4 modules, so the
  shared weights start from R0's random draw. R0 itself is unchanged (same hash).
    c1_*  modules of glioma / missing-sequence models: hier (WHO hierarchy for 1p/19q),
          impute (IDH-wildtype = non-codeleted in training), film (subset-conditioned
          FiLM), views (+ uniaux: singleton-view late fusion with per-task attention),
          kdviews / kdbest (other distillation teachers), mono (monotonicity hinge),
          uw (uncertainty task weights), full30 (subset sampling toward full protocols)
    c2_*  frozen-feature transfer: frofa, mixstyle, mixup, isda, sam, bss
    c3_*  Gaussian noise: gn10 / gn25 / gn50 (inputs), gdrop, zn (pooled vector), dsu,
          vib, noisy (noisy student), fkd (feature distillation), noisyfkd, elr
    c4_*  dilations / holes / regions: region, aspp, stochdil, dcls, dropblock, regdrop,
          adl, mfr
  Combinations: x_<tag>+<tag>+... (e.g. x_views+gn25_e150) = R0 + those tags in order.

COMPONENT ABLATION (v1.6; tags of category 5, used on the proposed model
x_impute+dcls_e150 as x_impute+dcls+<tag>_e150; each removes ONE part)
  nomaskatt  no mask attention: the classification stream enters the fusion as f_cls
  noseg      no segmentation stream: zeros instead of f_seg in the fusion
  nowtpool   no tumour-weighted average in the pooling (avg + max + delta only)
  noseggd    no segmentation guidance at all (nomaskatt + noseg + nowtpool): the head
             reads only the frozen encoder features f_en
  nossm      no SSM refinement: h = f0
  nogate     no task gate: every task head reads z (no blend with the z_pre path)
  nodelta    no subset code in the pooled vector (zeros instead of the delta embedding)
  noaux      no auxiliary heads (no z_pre loss; the task gate is kept)
  nokd       no ALL4 distillation (recipe reg instead of reg_kd)
  noss       no random subset sampling: trained on ALL4 only (evaluated on all 15)
  Every switch defaults to the v1.5 behaviour: existing arms keep their hashes and runs.

Edit ARMS to add a variant; the study script takes any key of ARMS.
LONGER SCHEDULES: append _e<N> to any arm name (e.g. early_reg_kd_e150) to
train that arm on an N-epoch cosine schedule; arms without the suffix keep the
study's --epochs (40), so their saved results stay valid.
═══════════════════════════════════════════════════════════════════════════════
"""
import copy
import hashlib
import json
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

import ab_config as C
from mmtseg_multitask_heads import CH, DeltaEmbed
from rsmtmamba_radiomics import (RadiomicsHead, SSMBranch, masked_la_ce,
                                 D_MODEL, CACHE_RES, DROPOUT)

WT = 0            # seg_pred channel = whole tumour (the channel ab_finetune.val_dice scores)
TC, ET = 1, 2     # seg_pred channels tumour core / enhancing tumour (BraTS-trained decoder)
MASK_EPS = 1e-3   # background weight per 16^3 block: an empty WT map falls back to plain averaging
GATE_K = 8.0      # gate_init="wt": a = sigmoid(8 occ - 4) -> 0.02 outside, 0.98 in a full tumour block


def _wt_weights(seg_pred):
    """(B, 1, r, r, r) pooling weights = frozen WT occupancy (+ eps)."""
    return seg_pred[:, WT:WT + 1].clamp(0.0, 1.0) + MASK_EPS


def _wavg(x, w):
    return (x * w).sum((2, 3, 4)) / w.sum((2, 3, 4))


# ═════════════════════════════════════════════════════════════════════════════
# HEADS
# ═════════════════════════════════════════════════════════════════════════════
class DCLS3d(nn.Module):
    """Dilated convolution with learnable spacings (DCLS; Khalfaoui-Hassani, Pellegrini &
    Masquelier, ICLR 2023), 3-D, for the small head grid:
        y(p) = sum_k W_k x(p + o_k)
    K = kernel^3 taps, one weight matrix W_k (C_out x C_in) per tap and one CONTINUOUS
    offset o_k (in voxels, shared by all channels) per tap; x(p + o) is a trilinear sample
    of the input, zero outside the grid (= zero padding). With o_k on the integer grid
    {-1, 0, 1}^3 x d the layer is exactly a dilated convolution (dilation d, padding d);
    training moves the taps, so the holes of the dilated kernel move with the optimisation.
    Built from a Conv3d whose (random) initial weights it copies."""

    def __init__(self, conv, dil=2.0):
        super().__init__()
        w = conv.weight.detach().clone()                        # (Co, Ci, k, k, k)
        co, ci, k = w.shape[0], w.shape[1], w.shape[2]
        r = torch.arange(k, dtype=torch.float32) - k // 2
        offs = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        self.pos = nn.Parameter(offs * float(dil))              # (K, 3) in (d, h, w) voxels
        self.weight = nn.Parameter(w.reshape(co, ci, -1).permute(2, 0, 1).contiguous())  # (K, Co, Ci)

    def forward(self, x):
        B, C, D, H, W = x.shape
        K = self.pos.shape[0]
        dev = x.device
        zz, yy, xx = torch.meshgrid(torch.arange(D, device=dev), torch.arange(H, device=dev),
                                    torch.arange(W, device=dev), indexing="ij")
        base = torch.stack([xx, yy, zz], -1).to(x.dtype)        # grid_sample order (x=w, y=h, z=d)
        p = self.pos[:, [2, 1, 0]].to(x.dtype)
        g = base[None] + p[:, None, None, None, :]               # (K, D, H, W, 3)
        scale = torch.tensor([2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1), 2.0 / max(D - 1, 1)],
                             device=dev, dtype=x.dtype)
        g = g * scale - 1.0
        wt = self.weight.to(x.dtype)
        y = None
        for k in range(K):                       # one tap at a time: small peak memory
            xs = F.grid_sample(x, g[k:k + 1].expand(B, -1, -1, -1, -1), mode="bilinear",
                               padding_mode="zeros", align_corners=True)
            yk = torch.einsum("bcdhw,oc->bodhw", xs, wt[k])
            y = yk if y is None else y + yk
        return y


def _dropblock_mask(B, r, p, block, device):
    """DropBlock (Ghiasi et al., NeurIPS 2018) in 3-D: (B, 1, r, r, r) keep-mask whose
    expected dropped fraction is p, in cubes of block^3 cells."""
    gamma = p * r ** 3 / (block ** 3 * max(r - block + 1, 1) ** 3)
    seed = (torch.rand(B, 1, r, r, r, device=device) < gamma).float()
    return 1.0 - F.max_pool3d(seed, block, 1, block // 2)


class EarlySegFusionHead(nn.Module):
    """Segmentation features fused with the extracted features BEFORE the SSM
    refinement (RadiomicsHead fuses them after it). See the module docstring.

    Tumour-attention options (v1.4; the defaults reproduce the v1.3 head exactly,
    same modules, same initialisation order, same forward arithmetic):
      att_form       "residual"  m = 1 + sigmoid(conv(seg_pred))   in [1, 2]: can only
                                 EMPHASISE cells, never suppress (v1.3)
                     "gate"      m = floor + (1 - floor) sigmoid(conv(seg_pred)) in
                                 [floor, 1]: learned, CAN suppress the background
                     "prior"     m = floor + (1 - floor) dilate(WT occupancy): fixed
                                 tumour map + one-cell (16 mm) margin, no weights
      gate_init      "zero" (a = 0.5 everywhere at the start) or "wt" (the gate starts
                     as the WT map: a = sigmoid(8 occ - 4), then learns)
      seg_attention  also multiply the segmentation stream f_seg by m
      zpre_attended  the classification-only path (z_pre, auxiliary heads, task gate
                     baseline) pools f_cls * m instead of f_cls
      readout        "all": pool the whole grid (v1.3); "tumour": h * m, then pool
                     only the read-out region (m-weighted average, max over the
                     cells with m >= half its maximum, WT-weighted average). Needs a
                     suppressive m ("gate" or "prior").

    v1.5 options (four-category study; every default reproduces the v1.4 head bit for
    bit; the new modules are created AFTER the v1.4 ones, so the shared weights start
    from the same random draw as the reference arm; residual branches start at zero):
      film           FiLM (Perez et al., AAAI 2018) of both streams on the subset code
                     delta: f <- f (1 + gamma(delta)) + beta(delta), zero init
      fuse_mode      "conv" (v1.4) | "aspp" (+ depthwise-separable 3^3 branches at
                     dilations 2 and 3 and an image-pooling branch, zero-init, summed
                     with the 3^3 conv; DeepLabv3) | "stochdil" (the fusion conv applied
                     with a dilation drawn from fuse_dils at every training step; eval =
                     mean over the dilations) | "dcls" (DCLS3d, taps start on the
                     dilation-dcls_dil grid and move during training)
      region_pool    + averages of the final map over the frozen TC, ET, oedema
                     (WT - TC) and peritumoral ring (WT dilated 16 mm - WT) maps, as a
                     zero-init residual logit (RFNet-style region awareness)
      dropblock      training only: DropBlock3D on both streams (drop rate, db_block)
      region_drop    training only: with this probability per patient, ONE of tumour
                     core / oedema / background is zeroed in both streams
      adl            training only: attention-based dropout (Choe & Shim, CVPR 2019):
                     with this probability per patient the cells of the fused map whose
                     channel mean is >= adl_thr x its maximum are zeroed
      z_noise        training only: Gaussian noise sigma x batch std on the pooled vectors
      vib            variational information bottleneck (Alemi et al., ICLR 2017) on the
                     layer-normalised pooled vectors, KL weight vib (training: sampled)
      mfr            training only: mfr_ratio of the cells are zeroed in both streams and
                     a 1x1 decoder reconstructs the (layer-normalised) frozen CMF features
                     there from the refined map (masked feature modelling), weight mfr
      hier_codel     WHO 2021 hierarchy: P(codel) = P(IDH-mut) x P(codel | IDH-mut); the
                     codel head is the conditional, the IDH factor is not trained by the
                     1p/19q loss (detached in training); idh_mut = mutant class index
      views          singleton-view late fusion: f_en carries 5 x C channels, [fused
                     view, FLAIR-only, T1ce-only, T1-only, T2-only] (absent sequences
                     zero; built by head_arms_study.gather). Each present sequence's view is
                     pooled, projected (view_dim) and attention-pooled per TASK (gated
                     attention, Ilse et al. ICML 2018), masked to the present sequences ->
                     zero-init residual logit. uni_aux: + one unimodal classifier per task
                     on every sequence's descriptor (loss weight in the arm's x["uni_aux"])
      uw             learnable task weights (homoscedastic uncertainty, Kendall et al.
                     CVPR 2018, as in GMMAS), used by the training loop"""

    def __init__(self, tasks_cfg, d_model=D_MODEL, res=CACHE_RES, dropout=DROPOUT,
                 kernel=3, mask_attention=True, mask_pool=True, ssm_residual=True,
                 att_form="residual", gate_floor=0.1, gate_init="zero",
                 seg_attention=False, zpre_attended=False, readout="all",
                 film=False, fuse_mode="conv", fuse_dils=(1, 2, 3), dcls_dil=2.0,
                 region_pool=False, dropblock=0.0, db_block=3, region_drop=0.0,
                 adl=0.0, adl_thr=0.8, z_noise=0.0, vib=0.0, mfr=0.0, mfr_ratio=0.4,
                 hier_codel=False, idh_mut=1, views=False, view_dim=64, uni_aux=False,
                 uw=False, seg_stream=True, use_ssm=True, task_gate=True, use_delta=True,
                 aux_heads=True):
        super().__init__()
        if att_form not in ("residual", "gate", "prior"):
            raise ValueError(f"att_form {att_form!r}")
        if readout not in ("all", "tumour"):
            raise ValueError(f"readout {readout!r}")
        if (seg_attention or zpre_attended or readout == "tumour") and not mask_attention:
            raise ValueError("seg_attention / zpre_attended / readout='tumour' need mask_attention")
        if readout == "tumour" and att_form == "residual":
            raise ValueError("readout='tumour' needs a map that can suppress cells "
                             "(att_form 'gate' or 'prior'); 1 + a is >= 1 everywhere")
        if fuse_mode not in ("conv", "aspp", "stochdil", "dcls"):
            raise ValueError(f"fuse_mode {fuse_mode!r}")
        if fuse_mode != "conv" and kernel != 3:
            raise ValueError("fuse_mode aspp / stochdil / dcls need kernel=3")
        if hier_codel and not {"idh", "codel"} <= set(tasks_cfg):
            raise ValueError("hier_codel needs the idh and codel tasks")
        if seg_attention and not seg_stream:
            raise ValueError("seg_attention needs the segmentation stream")
        self.res, self.tasks = res, list(tasks_cfg)
        self.mask_attention, self.mask_pool = mask_attention, mask_pool
        self.ssm_residual = ssm_residual
        # v1.6 ablation switches (all True = the v1.5 head, operation for operation)
        self.seg_stream, self.use_ssm, self.task_gate = bool(seg_stream), bool(use_ssm), bool(task_gate)
        self.use_delta, self.aux_heads = bool(use_delta), bool(aux_heads)
        self.att_form, self.gate_floor = att_form, float(gate_floor)
        self.seg_attention, self.zpre_attended, self.readout = seg_attention, zpre_attended, readout
        pad = kernel // 2
        self.seg_proj = nn.Sequential(
            nn.Conv3d(CH[4] + 3, d_model, 1, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.cls_prelim = nn.Sequential(
            nn.Conv3d(CH[4], d_model, kernel, padding=pad, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.delta_emb = DeltaEmbed(32)
        zdim = d_model * (3 if mask_pool else 2) + 32
        self.prelim_heads = nn.ModuleDict({
            t: nn.Linear(zdim, c["n"]) for t, c in tasks_cfg.items()})
        if mask_attention and att_form != "prior":
            # residual attention (Wang et al., CVPR 2017): f * (1 + a). Zero init
            # -> a = 0.5 everywhere at the start, i.e. a uniform rescaling.
            self.mask_att = nn.Conv3d(3, 1, 3, padding=1)
            nn.init.zeros_(self.mask_att.weight)
            nn.init.zeros_(self.mask_att.bias)
            if gate_init == "wt":
                # start as the WT map: a = sigmoid(GATE_K * occ - GATE_K / 2), centre tap only
                with torch.no_grad():
                    self.mask_att.weight[0, WT, 1, 1, 1] = GATE_K
                    self.mask_att.bias.fill_(-GATE_K / 2)
            elif gate_init != "zero":
                raise ValueError(f"gate_init {gate_init!r}")
        self.fuse = nn.Sequential(
            nn.Conv3d(d_model * 2, d_model, kernel, padding=pad, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.refine_ssm = SSMBranch(d_model)
        self.heads = nn.ModuleDict({
            t: nn.Sequential(nn.Dropout(dropout), nn.Linear(zdim, c["n"]))
            for t, c in tasks_cfg.items()})
        self.task_mix_logit = nn.ParameterDict({
            t: nn.Parameter(torch.zeros(())) for t in tasks_cfg})
        # no-op marker of the last spatial map (h), the layer the XAI of
        # make_deep_figures.py explains; holds no weights, so checkpoints saved
        # before it existed load unchanged
        self.explain = nn.Identity()

        # ── v1.5 (all off by default; created after every v1.4 module) ─────────────
        self.film_on, self.fuse_mode = bool(film), fuse_mode
        self.fuse_dils = tuple(int(d) for d in fuse_dils)
        self.region_pool = bool(region_pool)
        self.dropblock, self.db_block = float(dropblock), int(db_block)
        self.region_drop, self.adl, self.adl_thr = float(region_drop), float(adl), float(adl_thr)
        self.z_noise, self.vib, self.mfr, self.mfr_ratio = (float(z_noise), float(vib),
                                                           float(mfr), float(mfr_ratio))
        self.hier_codel, self.views, self.uni_aux = bool(hier_codel), bool(views), bool(uni_aux)
        if self.hier_codel:          # buffer only here: v1.4 checkpoints keep their keys
            self.register_buffer("idh_mut", torch.tensor(int(idh_mut)))
        self.extra_loss = None           # training-only auxiliary losses (already weighted)
        self.last_z = None               # pooled main-path vector of the last forward
        self.last_zt = {}                # per-task input of the last linear read-out
        self.uni_out = None              # views + uni_aux: {task: (B, 4, n)} unimodal logits
        self._mix = None                 # manifold mixup: (perm, lam) set by the training loop
        if self.film_on:
            self.film = nn.Linear(4, 4 * d_model)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        if fuse_mode == "aspp":
            c2 = 2 * d_model
            self.aspp = nn.ModuleList()
            for dl in (2, 3):
                pw = nn.Conv3d(c2, d_model, 1, bias=False)
                nn.init.zeros_(pw.weight)
                self.aspp.append(nn.Sequential(
                    nn.Conv3d(c2, c2, 3, padding=dl, dilation=dl, groups=c2, bias=False), pw))
            self.aspp_pool = nn.Conv3d(c2, d_model, 1, bias=False)
            nn.init.zeros_(self.aspp_pool.weight)
        elif fuse_mode == "dcls":
            self.dcls = DCLS3d(self.fuse[0], dil=dcls_dil)
            self.fuse[0] = nn.Identity()           # its weights now live in self.dcls
        if self.region_pool:
            self.region_prelim = nn.ModuleDict({t: nn.Linear(4 * d_model, c["n"])
                                                for t, c in tasks_cfg.items()})
            self.region_heads = nn.ModuleDict({
                t: nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * d_model, c["n"]))
                for t, c in tasks_cfg.items()})
            for t in tasks_cfg:
                for lin in (self.region_prelim[t], self.region_heads[t][1]):
                    nn.init.zeros_(lin.weight)
                    nn.init.zeros_(lin.bias)
        if self.vib > 0:
            self.vib_lv = nn.Linear(zdim, zdim)
            self.vib_lv_pre = nn.Linear(zdim, zdim)
            for lin in (self.vib_lv, self.vib_lv_pre):
                nn.init.zeros_(lin.weight)
                nn.init.constant_(lin.bias, math.log(0.1 ** 2))     # sigma 0.1 at the start
        if self.mfr > 0:
            self.mfr_dec = nn.Conv3d(d_model, CH[4], 1)
        if self.views:
            dv = int(view_dim)
            self.view_desc = nn.Sequential(nn.LayerNorm(3 * CH[4]), nn.Linear(3 * CH[4], dv),
                                           nn.GELU())
            self.view_mod_emb = nn.Parameter(torch.zeros(4, dv))
            self.view_att_V = nn.Linear(dv, max(dv // 2, 8))
            self.view_att_U = nn.Linear(dv, max(dv // 2, 8))
            self.view_att_w = nn.ModuleDict({t: nn.Linear(max(dv // 2, 8), 1) for t in tasks_cfg})
            self.view_heads = nn.ModuleDict({
                t: nn.Sequential(nn.Dropout(dropout), nn.Linear(dv, c["n"]))
                for t, c in tasks_cfg.items()})
            for t in tasks_cfg:
                nn.init.zeros_(self.view_heads[t][1].weight)
                nn.init.zeros_(self.view_heads[t][1].bias)
            if self.uni_aux:
                self.uni_heads = nn.ModuleDict({t: nn.Linear(dv, c["n"])
                                                for t, c in tasks_cfg.items()})
        if uw:
            self.uw_logvar = nn.ParameterDict({t: nn.Parameter(torch.zeros(())) for t in tasks_cfg})

    def task_mix_summary(self):
        return {t: float(torch.sigmoid(p).item()) for t, p in self.task_mix_logit.items()}

    def _pool(self, x, delta, w, region=None):
        """[avg, max, (WT-weighted avg), delta-embedding]; with region (a (B,1,r,r,r)
        map >= 0) avg and max are taken over the read-out region only."""
        if region is None:
            parts = [F.adaptive_avg_pool3d(x, 1).flatten(1),
                     F.adaptive_max_pool3d(x, 1).flatten(1)]
        else:
            # cells with at least half the region's maximum weight (never empty)
            sel = region >= 0.5 * region.amax((2, 3, 4), keepdim=True)
            parts = [_wavg(x, region),
                     x.masked_fill(~sel, float("-inf")).amax((2, 3, 4))]
        if self.mask_pool:
            parts.append(_wavg(x, w))
        e = self.delta_emb(delta)
        parts.append(e if self.use_delta else torch.zeros_like(e))   # v1.6 nodelta: no subset code
        return torch.cat(parts, 1)

    def attention_map(self, seg_pred):
        """(B, 1, r, r, r) multiplicative map of the feature streams, None without attention."""
        if not self.mask_attention:
            return None
        if self.att_form == "prior":
            occ = F.max_pool3d(seg_pred[:, WT:WT + 1].clamp(0.0, 1.0), 3, 1, 1)
            fl = max(self.gate_floor, MASK_EPS)
            return fl + (1.0 - fl) * occ
        a = torch.sigmoid(self.mask_att(seg_pred))
        if self.att_form == "residual":
            return 1.0 + a
        return self.gate_floor + (1.0 - self.gate_floor) * a

    # ── v1.5 helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def region_maps(seg_pred):
        """(B, 4, r, r, r): tumour core, enhancing tumour, oedema (WT - TC) and the 16 mm
        peritumoral ring (dilated WT - WT), from the frozen occupancies."""
        sp = seg_pred.clamp(0.0, 1.0)
        wt, tc, et = sp[:, WT:WT + 1], sp[:, TC:TC + 1], sp[:, ET:ET + 1]
        ring = (F.max_pool3d(wt, 3, 1, 1) - wt).clamp_min(0.0)
        return torch.cat([tc, et, (wt - tc).clamp_min(0.0), ring], 1)

    def _add_loss(self, v):
        self.extra_loss = v if self.extra_loss is None else self.extra_loss + v

    def _fuse(self, x):
        if self.fuse_mode == "conv":
            return self.fuse(x)
        conv, gn, act = self.fuse[0], self.fuse[1], self.fuse[2]
        if self.fuse_mode == "aspp":
            y = conv(x)
            for b in self.aspp:
                y = y + b(x)
            y = y + self.aspp_pool(F.adaptive_avg_pool3d(x, 1))      # broadcast over the grid
            return act(gn(y))
        if self.fuse_mode == "dcls":
            return act(gn(self.dcls(x)))
        # stochdil: one shared kernel, the dilation (= where the holes fall) changes per step
        if self.training:
            d = self.fuse_dils[int(torch.randint(len(self.fuse_dils), (1,)))]
            return act(gn(F.conv3d(x, conv.weight, padding=d, dilation=d)))
        return torch.stack([act(gn(F.conv3d(x, conv.weight, padding=d, dilation=d)))
                            for d in self.fuse_dils], 0).mean(0)

    def _vib(self, z, lv_layer):
        mu = F.layer_norm(z, z.shape[1:])
        lv = lv_layer(mu).clamp(-12.0, 4.0)
        if self.training:
            kl = 0.5 * (mu.pow(2) + lv.exp() - lv - 1.0).mean()
            self._add_loss(self.vib * kl)
            return mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return mu

    def _compose_codel(self, lo_idh, lo_codel):
        p_mut = torch.softmax(lo_idh, 1)[:, int(self.idh_mut)]
        if self.training:
            p_mut = p_mut.detach()
        q = torch.softmax(lo_codel, 1)[:, 1]
        p = (p_mut * q).clamp(1e-6, 1.0 - 1e-6)
        return torch.stack([torch.log1p(-p), torch.log(p)], 1)

    def _view_branch(self, sv, seg_pred, delta):
        """sv (B, 4, C, r4, r4, r4) singleton views (absent = 0) -> per-task pooled view
        vector {t: (B, dv)} and the per-sequence descriptors (B, 4, dv)."""
        B = sv.shape[0]
        w4 = F.adaptive_avg_pool3d(seg_pred[:, WT:WT + 1].clamp(0.0, 1.0), sv.shape[3:]) + MASK_EPS
        w4 = w4[:, None]                                         # (B, 1, 1, r, r, r)
        desc = torch.cat([sv.mean((3, 4, 5)), sv.amax((3, 4, 5)),
                          (sv * w4).sum((3, 4, 5)) / w4.sum((3, 4, 5))], 2)   # (B, 4, 3C)
        v = self.view_desc(desc) + self.view_mod_emb[None]       # (B, 4, dv)
        avail = delta[:, :4] > 0.5
        a_h = torch.tanh(self.view_att_V(v)) * torch.sigmoid(self.view_att_U(v))
        zv = {}
        for t in self.tasks:
            lg = self.view_att_w[t](a_h).squeeze(-1).masked_fill(~avail, float("-inf"))
            att = torch.softmax(lg, 1)
            zv[t] = (att.unsqueeze(-1) * v).sum(1)
        return zv, v

    def forward(self, f_en, seg_feat, seg_pred, delta):
        self.extra_loss = None
        sv = None
        if self.views:                                          # [fused | F | Tc | T1 | T2]
            c4 = f_en.shape[1] // 5
            sv = f_en[:, c4:].reshape(f_en.shape[0], 4, c4, *f_en.shape[2:])
            f_en = f_en[:, :c4]
        r = self.res
        f_en_r = F.interpolate(f_en, size=(r,) * 3, mode="trilinear", align_corners=False)
        f_seg = self.seg_proj(torch.cat([seg_feat, seg_pred], 1))
        f_cls = self.cls_prelim(f_en_r)
        w = _wt_weights(seg_pred)
        if self.film_on:
            gb = self.film(delta[:, :4]).view(delta.shape[0], 4, -1, 1, 1, 1)
            f_cls = f_cls * (1.0 + gb[:, 0]) + gb[:, 1]
            f_seg = f_seg * (1.0 + gb[:, 2]) + gb[:, 3]
        mfr_mask = None
        if self.training and (self.dropblock > 0 or self.region_drop > 0 or self.mfr > 0):
            B = f_cls.shape[0]
            keep = torch.ones(B, 1, r, r, r, device=f_cls.device)
            if self.dropblock > 0:
                keep = keep * _dropblock_mask(B, r, self.dropblock, self.db_block, f_cls.device)
            if self.region_drop > 0:
                sp = seg_pred.clamp(0.0, 1.0)
                regs = torch.stack([(sp[:, TC:TC + 1] >= 0.5),
                                    ((sp[:, WT:WT + 1] - sp[:, TC:TC + 1]) >= 0.5),
                                    (F.max_pool3d(sp[:, WT:WT + 1], 3, 1, 1) < 0.05)], 1).float()
                pick = torch.randint(3, (B,), device=f_cls.device)
                on = (torch.rand(B, device=f_cls.device) < self.region_drop).float()
                drop = regs[torch.arange(B, device=f_cls.device), pick] * on.view(B, 1, 1, 1, 1)
                keep = keep * (1.0 - drop)
            if self.mfr > 0:
                mfr_mask = (torch.rand(B, 1, r, r, r, device=f_cls.device) < self.mfr_ratio).float()
                keep = keep * (1.0 - mfr_mask)
            if self.dropblock > 0:                               # DropBlock rescaling
                keep = keep * (keep.numel() / keep.sum().clamp_min(1.0))
            f_cls, f_seg = f_cls * keep, f_seg * keep

        # (the v1.3 order of operations is kept when zpre_attended is off, so the
        #  default head is bit-identical, gradients included)
        if self.zpre_attended:
            m = self.attention_map(seg_pred)
            g = f_cls * m
            z_pre = self._pool(g, delta, w)                 # classification-only path, attended
        else:
            z_pre = self._pool(f_cls, delta, w)             # classification-only path
        if self.vib > 0:
            z_pre = self._vib(z_pre, self.vib_lv_pre)
        if self.training and self.z_noise > 0 and z_pre.shape[0] > 1:
            z_pre = z_pre + self.z_noise * z_pre.detach().std(0, keepdim=True) * torch.randn_like(z_pre)
        if self._mix is not None and self.training:
            perm, lam = self._mix
            z_pre = lam * z_pre + (1.0 - lam) * z_pre[perm]
        prelim = ({t: h(z_pre) for t, h in self.prelim_heads.items()}
                  if self.aux_heads else {})          # v1.6 noaux: no auxiliary loss
        if not self.zpre_attended:
            m = self.attention_map(seg_pred)
            g = f_cls * m if m is not None else f_cls       # imaging stream
        s = f_seg * m if self.seg_attention else f_seg      # segmentation stream
        if not self.seg_stream:                             # v1.6 noseg: no segmentation stream
            s = torch.zeros_like(s)

        f0 = self._fuse(torch.cat([g, s], 1))               # EARLY fusion: before the SSM
        if self.training and self.adl > 0:
            imp = f0.detach().mean(1, keepdim=True)
            hot = (imp >= self.adl_thr * imp.amax((2, 3, 4), keepdim=True)).float()
            on = (torch.rand(f0.shape[0], device=f0.device) < self.adl).float().view(-1, 1, 1, 1, 1)
            f0 = f0 * (1.0 - hot * on)
        if self.use_ssm:
            h = self.refine_ssm(f0)
            if self.ssm_residual:
                h = h + f0
        else:                                               # v1.6 nossm: no SSM refinement
            h = f0
        if mfr_mask is not None:                             # masked feature modelling
            tgt = F.layer_norm(f_en_r.detach().permute(0, 2, 3, 4, 1), (f_en_r.shape[1],))
            rec = self.mfr_dec(h).permute(0, 2, 3, 4, 1)
            err = (rec - tgt).pow(2).mean(-1, keepdim=True).permute(0, 4, 1, 2, 3)
            self._add_loss(self.mfr * (err * mfr_mask).sum() / mfr_mask.sum().clamp_min(1.0))
        if self.readout == "tumour":
            h = h * m                                       # the map XAI explains is the read-out
        h = self.explain(h)
        z = self._pool(h, delta, w, region=m if self.readout == "tumour" else None)
        if self.vib > 0:
            z = self._vib(z, self.vib_lv)
        if self.training and self.z_noise > 0 and z.shape[0] > 1:
            z = z + self.z_noise * z.detach().std(0, keepdim=True) * torch.randn_like(z)
        z_reg = z_reg_pre = None
        if self.region_pool:
            R = self.region_maps(seg_pred) + MASK_EPS
            z_reg = torch.cat([_wavg(h, R[:, i:i + 1]) for i in range(4)], 1)
            z_reg_pre = torch.cat([_wavg(f_cls, R[:, i:i + 1]) for i in range(4)], 1)
        zv = vdesc = None
        if self.views:
            zv, vdesc = self._view_branch(sv, seg_pred, delta)
        if self._mix is not None and self.training:
            perm, lam = self._mix
            z = lam * z + (1.0 - lam) * z[perm]
            if z_reg is not None:
                z_reg = lam * z_reg + (1.0 - lam) * z_reg[perm]
                z_reg_pre = lam * z_reg_pre + (1.0 - lam) * z_reg_pre[perm]
            if zv is not None:
                zv = {t: lam * v_ + (1.0 - lam) * v_[perm] for t, v_ in zv.items()}
        self.last_z = z

        out = {}
        self.last_zt = {}
        for t, hd in self.heads.items():
            if self.task_gate:
                mix = torch.sigmoid(self.task_mix_logit[t])
                zt = z_pre + mix * (z - z_pre)
            else:                                           # v1.6 nogate: the refined path only
                zt = z
            self.last_zt[t] = zt
            out[t] = hd(zt)
            if z_reg is not None:
                out[t] = out[t] + self.region_heads[t](z_reg)
            if zv is not None:
                out[t] = out[t] + self.view_heads[t](zv[t])
        if z_reg_pre is not None and prelim:
            prelim = {t: p_ + self.region_prelim[t](z_reg_pre) for t, p_ in prelim.items()}
        self.uni_out = ({t: self.uni_heads[t](vdesc) for t in self.tasks}
                        if (self.views and self.uni_aux and self.training) else None)
        if self.hier_codel:
            out["codel"] = self._compose_codel(out["idh"], out["codel"])
            if prelim:
                prelim["codel"] = self._compose_codel(prelim["idh"], prelim["codel"])
        return out, prelim


class PooledProbeHead(nn.Module):
    """Probe of the frozen features: pooled descriptors -> (one hidden layer) ->
    per-task linear read-out. hidden=0 is a linear probe."""

    def __init__(self, tasks_cfg, res=CACHE_RES, hidden=64, dropout=0.5, in_dropout=0.2):
        super().__init__()
        self.res = res
        self.delta_emb = DeltaEmbed(32)
        # per-stream LayerNorm keeps the two 256-channel streams on one scale;
        # the seg_pred descriptors (occupancies in [0, 1]) stay raw
        self.norm_en = nn.LayerNorm(3 * CH[4])
        self.norm_sf = nn.LayerNorm(3 * CH[4])
        zdim = 6 * CH[4] + 9 + 32
        self.drop_in = nn.Dropout(in_dropout)
        if hidden:
            self.body = nn.Sequential(nn.Linear(zdim, hidden), nn.GELU(), nn.Dropout(dropout))
            d_out = hidden
        else:
            self.body = nn.Identity()
            d_out = zdim
        self.heads = nn.ModuleDict({t: nn.Linear(d_out, c["n"]) for t, c in tasks_cfg.items()})

    @staticmethod
    def _pool3(x, w):
        return torch.cat([F.adaptive_avg_pool3d(x, 1).flatten(1),
                          F.adaptive_max_pool3d(x, 1).flatten(1), _wavg(x, w)], 1)

    def forward(self, f_en, seg_feat, seg_pred, delta):
        r = self.res
        f_en_r = F.interpolate(f_en, size=(r,) * 3, mode="trilinear", align_corners=False)
        w = _wt_weights(seg_pred)
        v = torch.cat([self.norm_en(self._pool3(f_en_r, w)),
                       self.norm_sf(self._pool3(seg_feat, w)),
                       self._pool3(seg_pred, w),
                       self.delta_emb(delta)], 1)
        h = self.body(self.drop_in(v))
        return {t: hd(h) for t, hd in self.heads.items()}, {}


# ═════════════════════════════════════════════════════════════════════════════
# RECIPES AND ARMS
# ═════════════════════════════════════════════════════════════════════════════
RECIPES = {
    "orig":   dict(lr=C.LR, wd=C.WD, in_drop=0.0, ls=0.0, ema=0.0, kd=0.0),
    "reg":    dict(lr=C.LR, wd=0.05, in_drop=0.2, ls=0.1, ema=0.99, kd=0.0),
    "reg_kd": dict(lr=C.LR, wd=0.05, in_drop=0.2, ls=0.1, ema=0.99, kd=0.5,
                   kd_T=2.0, kd_ramp=5),
}

ARMS = {
    "base": dict(
        head="radiomics", kw={}, recipe="orig",
        desc="RadiomicsHead, segmentation fused after the SSM (current model)"),
    "base_reg": dict(
        head="radiomics", kw={"dropout": 0.5}, recipe="reg",
        desc="RadiomicsHead + regularised recipe"),
    "early": dict(
        head="early", kw={}, recipe="orig",
        desc="Early segmentation fusion (before the SSM), original recipe"),
    "early_reg": dict(
        head="early", kw={"dropout": 0.5}, recipe="reg",
        desc="Early segmentation fusion + regularised recipe"),
    "early_lite_reg": dict(
        head="early", kw={"dropout": 0.5, "d_model": max(16, D_MODEL // 2), "kernel": 1},
        recipe="reg",
        desc="Early segmentation fusion, half width, 1x1 convs + regularised recipe"),
    "early_reg_kd": dict(
        head="early", kw={"dropout": 0.5}, recipe="reg_kd",
        desc="Early segmentation fusion + regularised recipe + ALL4-view distillation"),
    # ── tumour-attention study (v1.4); same recipe as early_reg_kd, one change each ──
    "early_reg_kd_segatt": dict(
        head="early", kw={"dropout": 0.5, "seg_attention": True}, recipe="reg_kd",
        desc="early_reg_kd + the mask attention (1 + a) also on the segmentation stream"),
    "early_reg_kd_zatt": dict(
        head="early", kw={"dropout": 0.5, "zpre_attended": True}, recipe="reg_kd",
        desc="early_reg_kd + classification-only path (z_pre, aux heads) after the attention"),
    "early_reg_kd_segzatt": dict(
        head="early", kw={"dropout": 0.5, "seg_attention": True, "zpre_attended": True},
        recipe="reg_kd", desc="early_reg_kd + attention on both streams + attended z_pre"),
    "early_reg_kd_gate": dict(
        head="early", kw={"dropout": 0.5, "att_form": "gate", "gate_floor": 0.1,
                          "gate_init": "wt", "seg_attention": True, "zpre_attended": True},
        recipe="reg_kd",
        desc="early_reg_kd + learned suppressive gate (floor 0.1, starts as the WT map) on "
             "both streams and z_pre"),
    "early_reg_kd_tumour": dict(
        head="early", kw={"dropout": 0.5, "att_form": "prior", "gate_floor": 0.0,
                          "seg_attention": True, "zpre_attended": True, "readout": "tumour"},
        recipe="reg_kd",
        desc="early_reg_kd + fixed tumour map (WT + 16 mm) on both streams, z_pre and the "
             "read-out: the head only reads the tumour region"),
    "mlp_reg": dict(
        head="probe", kw={"hidden": 64}, recipe="reg",
        desc="Pooled MLP probe (avg / max / tumour-weighted) + regularised recipe"),
    "linear_reg": dict(
        head="probe", kw={"hidden": 0}, recipe="reg",
        desc="Pooled linear probe + regularised recipe"),
}
# default --arms of the study = the v1.3 set (unchanged); the tumour-attention arms are
# requested explicitly (ATT_ARMS)
DEFAULT_ARMS = ["base", "base_reg", "early", "early_reg", "early_lite_reg", "early_reg_kd",
                "mlp_reg", "linear_reg"]
ATT_ARMS = ["early_reg_kd", "early_reg_kd_segatt", "early_reg_kd_zatt", "early_reg_kd_segzatt",
            "early_reg_kd_gate", "early_reg_kd_tumour"]


# ═════════════════════════════════════════════════════════════════════════════
# v1.5 — FOUR-CATEGORY STUDY: one change at a time on the reference arm R0
# ═════════════════════════════════════════════════════════════════════════════
# R0 = early_reg_kd (run as early_reg_kd_e150, stopped by nested early stopping). Each tag
# below is ONE change to R0: head options (kw, EarlySegFusionHead) and/or training options
# (x, read by head_arms_study.train_arm). Arm names:
#   c<cat>_<tag>           R0 + that tag                (screening; e.g. c3_gn25_e150)
#   x_<tag1>+<tag2>+...    R0 + several tags, in order  (combinations; e.g. x_views+gn25_e150)
# R0's own definition (ARMS["early_reg_kd"]) is not touched, so its saved runs stay valid.
R0_ARM = "early_reg_kd"

MODS = {
    # ── Category 1: modules of glioma / missing-sequence models, on our head ────────────
    "hier": dict(cat=1, kw={"hier_codel": True}, x={},
                 desc="WHO 2021 hierarchy P(codel) = P(IDH-mut) P(codel | IDH-mut)"),
    "impute": dict(cat=1, kw={}, x={"codel_impute": True},
                   desc="training labels: IDH-wildtype without a 1p/19q label = non-codeleted"),
    "film": dict(cat=1, kw={"film": True}, x={},
                 desc="FiLM of both streams on the subset code (missing-aware conditioning)"),
    "views": dict(cat=1, kw={"views": True}, x={},
                  desc="singleton-view late fusion, per-task attention over the present sequences"),
    "uniaux": dict(cat=1, kw={"views": True, "uni_aux": True}, x={"uni_aux": 0.25},
                   desc="singleton views + unimodal auxiliary classifiers (UMT/UME)"),
    "kdviews": dict(cat=1, kw={}, x={"kd_teacher": "views", "kd_refresh": 3},
                    desc="distillation teacher = mean of the EMA head over all 15 views"),
    "kdbest": dict(cat=1, kw={}, x={"kd_teacher": "best", "kd_refresh": 3},
                   desc="distillation teacher = per-task elected best single view (LCKD-like)"),
    "mono": dict(cat=1, kw={}, x={"mono": 0.5},
                 desc="monotonicity hinge: a superset view may not have a higher loss"),
    "uw": dict(cat=1, kw={"uw": True}, x={},
               desc="uncertainty-weighted task losses (Kendall 2018, as GMMAS)"),
    "full30": dict(cat=1, kw={}, x={"sub_w": "full30"},
                   desc="subset sampling: 30 % all four sequences, rest uniform"),
    # ── Category 2: transfer-learning techniques for frozen features ──────────────────
    "frofa": dict(cat=2, kw={}, x={"frofa": 0.25},
                  desc="frozen-feature augmentation (FroFA): channel brightness / contrast"),
    "mixstyle": dict(cat=2, kw={}, x={"mixstyle": 0.5},
                     desc="MixStyle: mixing of channel statistics between patients"),
    "mixup": dict(cat=2, kw={}, x={"mixup": 0.4},
                  desc="manifold mixup of the pooled representation"),
    "isda": dict(cat=2, kw={}, x={"isda": 0.5},
                 desc="ISDA: class-conditional Gaussian feature augmentation (closed form)"),
    "sam": dict(cat=2, kw={}, x={"sam": 0.05},
                desc="sharpness-aware minimisation (rho 0.05)"),
    "bss": dict(cat=2, kw={}, x={"bss": 1e-3},
                desc="batch spectral shrinkage of the pooled features"),
    # ── Category 3: Gaussian noise against memorisation (+ distillation) ──────────────
    "gn10": dict(cat=3, kw={}, x={"noise_in": 0.10},
                 desc="additive Gaussian noise on the frozen maps, 0.10 x channel std"),
    "gn25": dict(cat=3, kw={}, x={"noise_in": 0.25},
                 desc="additive Gaussian noise on the frozen maps, 0.25 x channel std"),
    "gn50": dict(cat=3, kw={}, x={"noise_in": 0.50},
                 desc="additive Gaussian noise on the frozen maps, 0.50 x channel std"),
    "gdrop": dict(cat=3, kw={}, x={"gdrop": 0.5},
                  desc="multiplicative Gaussian channel noise (Gaussian dropout) for Bernoulli"),
    "zn": dict(cat=3, kw={"z_noise": 0.5}, x={},
               desc="Gaussian noise on the pooled vectors, 0.5 x batch std"),
    "dsu": dict(cat=3, kw={}, x={"dsu": 0.5},
                desc="DSU: Gaussian noise on the feature statistics"),
    "vib": dict(cat=3, kw={"vib": 1e-3}, x={},
                desc="variational information bottleneck on the pooled vectors (beta 1e-3)"),
    "noisy": dict(cat=3, kw={}, x={"noise_in": 0.25, "noisy_kd": 0.5},
                  desc="noisy student: gn25 + consistency to the clean EMA teacher, same view"),
    "fkd": dict(cat=3, kw={}, x={"fkd": 0.5},
                desc="feature distillation: pooled vector -> EMA teacher's ALL4 vector"),
    "noisyfkd": dict(cat=3, kw={}, x={"noise_in": 0.25, "noisy_kd": 0.5, "fkd": 0.5},
                     desc="noisy student + feature distillation"),
    "elr": dict(cat=3, kw={}, x={"elr": [3.0, 0.7]},
                desc="early-learning regularisation (targets = temporal ensemble)"),
    # ── Category 4: dilated convolutions, holes and regions on the frozen maps ────────
    "region": dict(cat=4, kw={"region_pool": True}, x={},
                   desc="region-aware pooling: core / enhancing / oedema / peritumoral ring"),
    "aspp": dict(cat=4, kw={"fuse_mode": "aspp"}, x={},
                 desc="ASPP fusion: + separable dilation-2 / 3 branches + image pooling"),
    "stochdil": dict(cat=4, kw={"fuse_mode": "stochdil"}, x={},
                     desc="stochastic dilation of the fusion conv (1/2/3), eval = mean"),
    "dcls": dict(cat=4, kw={"fuse_mode": "dcls", "dcls_dil": 2.0}, x={},
                 desc="DCLS: dilated fusion conv whose taps (holes) are learned"),
    "dropblock": dict(cat=4, kw={"dropblock": 0.15, "db_block": 3}, x={},
                      desc="DropBlock3D on both streams (15 %, 3^3 blocks)"),
    "regdrop": dict(cat=4, kw={"region_drop": 0.3}, x={},
                    desc="semantic holes: core / oedema / background zeroed (p 0.3)"),
    "adl": dict(cat=4, kw={"adl": 0.25, "adl_thr": 0.8}, x={},
                desc="attention-based dropout of the most-attended cells (p 0.25)"),
    "mfr": dict(cat=4, kw={"mfr": 0.5, "mfr_ratio": 0.4}, x={},
                desc="masked feature modelling: 40 % holes, reconstruct the frozen features"),
    # ── Category 5 (v1.6): component ablation, each tag REMOVES one part ───────────────
    "nomaskatt": dict(cat=5, kw={"mask_attention": False}, x={},
                      desc="w/o mask attention"),
    "noseg": dict(cat=5, kw={"seg_stream": False}, x={},
                  desc="w/o segmentation stream in the fusion"),
    "nowtpool": dict(cat=5, kw={"mask_pool": False}, x={},
                     desc="w/o tumour-weighted pooling"),
    "noseggd": dict(cat=5, kw={"mask_attention": False, "seg_stream": False, "mask_pool": False},
                    x={}, desc="w/o any segmentation guidance (head reads f_en only)"),
    "nossm": dict(cat=5, kw={"use_ssm": False}, x={}, desc="w/o SSM refinement"),
    "nogate": dict(cat=5, kw={"task_gate": False}, x={}, desc="w/o task gate (z only)"),
    "nodelta": dict(cat=5, kw={"use_delta": False}, x={}, desc="w/o subset code in the head"),
    "noaux": dict(cat=5, kw={"aux_heads": False}, x={}, desc="w/o auxiliary heads"),
    "nokd": dict(cat=5, kw={}, x={}, recipe="reg", desc="w/o ALL4 distillation"),
    "noss": dict(cat=5, kw={}, x={"sub_w": "all4"},
                 desc="w/o random subset sampling (trained on ALL4 only)"),
}
CAT_NAMES = {1: "modules from related glioma / missing-sequence models",
             2: "transfer-learning techniques for frozen features",
             3: "Gaussian noise against memorisation (+ distillation)",
             4: "dilated convolutions, holes and regions",
             5: "component ablation (remove one part)"}
# screening order inside each category = priority (most informative first)
CAT_ARMS = {c: [f"c{c}_{t}" for t, m in MODS.items() if m["cat"] == c] for c in CAT_NAMES}
X_KEYS = {"codel_impute", "kd_teacher", "kd_refresh", "mono", "sub_w", "frofa", "mixstyle",
          "mixup", "isda", "sam", "bss", "noise_in", "gdrop", "dsu", "noisy_kd", "fkd", "elr",
          "uni_aux"}
for _t, _m in MODS.items():
    assert set(_m["x"]) <= X_KEYS, (_t, set(_m["x"]) - X_KEYS)


def compose_arm(tags):
    """R0 + the tags, in order. An option set by two tags to different values is an error."""
    base = ARMS[R0_ARM]
    kw, x, descs, cats, set_by = dict(base["kw"]), {}, [], [], {}
    rec, rec_by = base["recipe"], None                  # v1.6: a tag may replace the recipe
    for t in tags:
        if t not in MODS:
            raise KeyError(f"unknown tag {t!r}; known: {', '.join(MODS)}")
        m = MODS[t]
        for src, dst, sp in ((m["kw"], kw, "kw"), (m["x"], x, "x")):
            for k, v in src.items():
                if (sp, k) in set_by and dst[k] != v:
                    raise ValueError(f"tags {set_by[(sp, k)]!r} and {t!r} set {k!r} to "
                                     f"{dst[k]!r} and {v!r}")
                dst[k] = v
                set_by[(sp, k)] = t
        if "recipe" in m:
            if rec_by is not None and rec != m["recipe"]:
                raise ValueError(f"tags {rec_by!r} and {t!r} set different recipes")
            rec, rec_by = m["recipe"], t
        descs.append(m["desc"])
        cats.append(m["cat"])
    if x.get("isda") and kw.get("hier_codel"):
        raise ValueError("isda is not defined on the composed hierarchical 1p/19q output")
    return dict(head=base["head"], kw=kw, recipe=rec, x=x, tags=list(tags),
                cats=sorted(set(cats)), desc="R0 + " + "; ".join(descs))


for _c, _names in CAT_ARMS.items():
    for _n in _names:
        ARMS[_n] = compose_arm([_n.split("_", 1)[1]])


_SCHEDULE = re.compile(r"^(?P<base>.+)_e(?P<ep>[0-9]+)$")


def get_arm(name):
    """ARMS[name], or for '<arm>_e<N>' a copy of ARMS[<arm>] with an N-epoch schedule;
    '<arm>' may also be a v1.5 combination 'x_<tag>+<tag>...' (R0 + those tags)."""
    if name in ARMS:
        return ARMS[name]
    m = _SCHEDULE.match(name)
    if m and (m["base"] in ARMS or m["base"].startswith("x_")):
        b = ARMS[m["base"]] if m["base"] in ARMS else compose_arm(m["base"][2:].split("+"))
        a = dict(b)
        a["epochs"] = int(m["ep"])
        a["desc"] = f"{a['desc']}, {a['epochs']}-epoch schedule"
        return a
    if name.startswith("x_") and len(name) > 2:
        return compose_arm(name[2:].split("+"))
    raise KeyError(f"unknown arm {name!r}; known: {', '.join(ARMS)} or x_<tag>+<tag> with tags "
                   f"{', '.join(MODS)} (optionally + _e<epochs>)")


def arm_x(name):
    """Training options of a v1.5 arm (read by head_arms_study.train_arm); {} otherwise."""
    return dict(get_arm(name).get("x", {}))


def is_arm(name):
    try:
        get_arm(name)
        return True
    except (KeyError, ValueError):
        return False


def arm_epochs(name, default):
    """Schedule length of an arm: its _e<N> suffix, else the study default."""
    return int(get_arm(name).get("epochs") or default)


def build_head(name, tasks_cfg, **override):
    """override: data-dependent head settings that are not part of the arm (v1.5: idh_mut,
    the IDH class index of the mutant tumours, for hier_codel)."""
    a = get_arm(name)
    if a["head"] == "radiomics":
        return RadiomicsHead(tasks_cfg, use_mcfl=False, **a["kw"])
    if a["head"] == "early":
        kw = dict(a["kw"])
        if kw.get("hier_codel") and "idh_mut" in override:
            kw["idh_mut"] = override["idh_mut"]
        return EarlySegFusionHead(tasks_cfg, **kw)
    if a["head"] == "probe":
        return PooledProbeHead(tasks_cfg, **a["kw"])
    raise ValueError(f"unknown head type {a['head']!r}")


def recipe(name):
    return RECIPES[get_arm(name)["recipe"]]


def arm_hash(name, epochs):
    """Changes whenever the arm, its recipe or the schedule changes -> stale
    per-fold results are never mixed into a new run."""
    blob = json.dumps({"arm": get_arm(name), "recipe": recipe(name), "epochs": epochs,
                       "bs": C.BS, "w_aux": C.W_AUX}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def count_params(m):
    """All parameters (an EMA copy has requires_grad off, so do not filter on it)."""
    return int(sum(p.numel() for p in m.parameters()))


# ═════════════════════════════════════════════════════════════════════════════
# LOSSES AND WEIGHT AVERAGING
# ═════════════════════════════════════════════════════════════════════════════
def la_ce(logits, target, adj, smoothing=0.0):
    """Logit-adjusted CE over labelled samples; None if the batch has none.
    smoothing = 0 is literally masked_la_ce (the code path of train_deep)."""
    if smoothing <= 0:
        return masked_la_ce(logits, target, adj)
    m = target >= 0
    if m.sum() == 0:
        return None
    return F.cross_entropy(logits[m] + adj.view(1, -1), target[m], label_smoothing=smoothing)


def kd_loss(student_logits, teacher_logits, T):
    """Hinton distillation term, T^2-scaled, mean over the batch."""
    return F.kl_div(F.log_softmax(student_logits / T, 1),
                    F.softmax(teacher_logits / T, 1), reduction="batchmean") * (T * T)


class ModelEMA:
    """Exponential moving average of the weights (Polyak averaging, the
    mean-teacher form of Tarvainen & Valpola 2017). The averaged copy is the
    model that is evaluated and deployed. decay is ramped as
    min(decay, (1 + n) / (10 + n)) so early averages are not dominated by the
    random initialisation."""

    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = float(decay), 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(src[k])
