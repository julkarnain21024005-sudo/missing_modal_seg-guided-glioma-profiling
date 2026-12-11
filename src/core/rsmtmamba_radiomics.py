"""
═══════════════════════════════════════════════════════════════════════════════
RSMTMamba-RADIOMICS — classification-only, cross-task, 5-fold CV
═══════════════════════════════════════════════════════════════════════════════

Separates concerns: MMTSeg owns segmentation (already validated externally
at 78.63% MEAN15 Dice, bAHD 4.1mm); this model owns molecular
classification and consumes MMTSeg's segmentation features as FROZEN
cross-task evidence through MCFL.

WHY THIS SPLIT, AND WHAT IT PRESERVES
─────────────────────────────────────
Re-optimising segmentation inside RSMTMamba duplicated validated work and
added a loss term competing for capacity. Removing it entirely, however,
would leave MCFL with nothing to fuse -- it would degenerate into a plain
classifier with extra parameters, discarding the architectural
contribution. So segmentation features are kept as frozen input: the
cross-task pathway survives, the redundant optimisation does not.

The practical consequence is large. With the whole feature path frozen
(encoders, UFE, CMF, seg decoder), features cache once and every subsequent
experiment trains on cached tensors -- seconds per epoch rather than hours,
which is what makes 5-fold cross-validation over all 374 patients feasible
instead of one 94-patient split.

DIAGNOSIS THIS ADDRESSES: WHY SENSITIVITY LOOKED "HURT"
────────────────────────────────────────────────────────
It was not broadly hurt. From the operating-point run (Youden, MEAN15):
    idh    bAcc 85.2%  sens 80.6%  spec 89.9%   <- already balanced
    grade  bAcc 88.8%  sens 84.8%  spec 92.9%   <- already balanced
    codel  bAcc 56.1%  sens 20.6%  spec 91.6%   <- degenerate
The severe asymmetry is codel alone, and codel has been confirmed at chance
four independent ways (lesion-masking retention, shape/location baseline,
IDH-mutant subgroup restriction at 0.496, split-fixed hierarchical stage 2
at 0.517). A chance-level ranking ALWAYS produces a degenerate operating
point -- the model has nothing to rank by, so it predicts the majority
class. No architecture repairs that; only signal would.

The second, milder pattern is real and IS fixed here: within idh and grade,
sensitivity degrades faster than specificity on single-modality subsets,
because as confidence falls under class imbalance more mass lands on the
majority class. That is what logit adjustment targets directly.

THREE CHANGES THAT STABILISE THE METRICS
────────────────────────────────────────
 1. 5-FOLD CV over all 374 patients, pooled out-of-fold, instead of a
    single ~85-per-task draw. Per-subset numbers bounced largely because of
    that sample size; this is the single largest improvement available and
    it costs nothing once features are cached.

 2. LOGIT ADJUSTMENT (Menon et al., ICLR 2021) in place of heuristic
    inverse-frequency weighting. Subtracting tau*log(prior) from the logits
    during training makes the argmax decision Bayes-optimal for BALANCED
    error, so sensitivity and specificity come out balanced by
    construction rather than needing post-hoc threshold rescue. This is the
    principled version of what threshold tuning was doing by hand.

 3. PER-SUBSET THRESHOLDS fitted on an inner validation split of each
    training fold, as a second-order correction on top of (2). Never fitted
    on the evaluation fold -- a threshold chosen on the data it is scored
    on is a fitted parameter and biases the result.

WHAT THIS CANNOT AND DOES NOT CLAIM TO FIX
──────────────────────────────────────────
codel is included in training (its gradient may still shape shared
features) and reported in full, but its metrics will remain poor because
the task carries no signal in this cohort. It is kept visible rather than
dropped: silently omitting it would be indistinguishable from hiding it.
Report it as the controlled negative it is, alongside the four confirming
controls, not as a performance row.

Also note: the 0110 (T1ce+T1) grade subset has previously saturated at
AUC 1.000, which remains an open small-sample / confound question rather
than a result. Cross-validation here gives the first real chance to see
whether that survives a 374-patient pooled estimate.

RUNTIME
───────
Cache build ~65 min (one pass, ~1.5 GB). After that each 5-fold CV run is
minutes, so ablations become cheap.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, brier_score_loss
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

from mmtseg_multitask_heads import (
    load_backbone, EGDVolumes, vol_collate, load_labels, usable_tasks,
    make_mamba, DeltaEmbed, _percentile_ci,
    ALL_COMBOS, N_MOD, CH, MODALITY_NAMES, N_BOOTSTRAP, SEED, device,
)

# ═══════════════════════════════════════════════════════════════════════════
OUT_DIR = os.environ.get("RSM_OUT", "rsmtmamba_radiomics")
CACHE_DIR = os.path.join(OUT_DIR, "feat_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

CACHE_RES = 8            # MCFL / seg-feature resolution
D_MODEL = 128
N_FOLDS = 5
EPOCHS = 120
LR = 3e-4
WD = 1e-4
BS = 16
DROPOUT = 0.3
TAU = 1.0                # logit-adjustment strength; 1.0 = Bayes-balanced
W_AUX = 0.25
INNER_VAL = 0.2          # of each training fold, for threshold fitting
USE_MCFL = False          # ablation switch
MCFL_LR_MULT = 3.0        # MCFL's own parameters start at near-zero
                          # contribution (see RadiomicsHead.mcfl_gate below)
                          # and so need a head start to catch up within the
                          # shared 120-epoch schedule -- see
                          # build_param_groups().

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ═══════════════════════════════════════════════════════════════════════════
# A. FROZEN FEATURE CACHE
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def build_cache(model, ids):
    """Everything upstream of the classification head is frozen, so it is
    computed exactly once. This is what makes 5-fold CV affordable."""
    meta_p = os.path.join(CACHE_DIR, "meta.json")
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            meta = json.load(f)
        if meta["ids"] == list(ids) and meta["res"] == CACHE_RES:
            print("  Reusing cached features.")
            return
        print("  [warn] cache mismatch -- rebuilding")

    N, K, r = len(ids), len(ALL_COMBOS), CACHE_RES
    gb = N * K * (CH[4] * 4 ** 3 + CH[4] * r ** 3 + 3 * r ** 3) * 2 / 1e9
    print(f"  Cache footprint ~{gb:.2f} GB")

    mm_en = np.lib.format.open_memmap(
        os.path.join(CACHE_DIR, "f_en.npy"), mode="w+", dtype=np.float16,
        shape=(N, K, CH[4], 4, 4, 4))
    mm_sf = np.lib.format.open_memmap(
        os.path.join(CACHE_DIR, "seg_feat.npy"), mode="w+", dtype=np.float16,
        shape=(N, K, CH[4], r, r, r))
    mm_sp = np.lib.format.open_memmap(
        os.path.join(CACHE_DIR, "seg_pred.npy"), mode="w+", dtype=np.float16,
        shape=(N, K, 3, r, r, r))

    ld = DataLoader(EGDVolumes(ids), batch_size=1, shuffle=False,
                    num_workers=0, collate_fn=vol_collate)
    t0 = time.time()
    for i, batch in enumerate(ld):
        x = batch["x"].to(device)
        for k, combo in enumerate(ALL_COMBOS):
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)
            xm = [x[:, m:m + 1] * dlt[:, m].view(1, 1, 1, 1, 1)
                  for m in range(N_MOD)]
            skips, bots = [], []
            for m in range(N_MOD):
                sk, bt = model.enc_m[m](xm[m])
                skips.append(sk); bots.append(bt)
            enh = [model.ufe[m](bots[m]) for m in range(N_MOD)]
            f_en = model.cmf(enh, dlt)
            avg_sk = model._avg_skips(skips, dlt)

            sd = model.seg_dec
            x5 = sd.up5(f_en, avg_sk[4])
            x4 = sd.up4(x5, avg_sk[3])
            x3 = sd.up3(x4, avg_sk[2])
            x2 = sd.up2(x3, avg_sk[1])
            x1 = sd.up1(x2)
            pred = sd.head_final(x1)

            mm_en[i, k] = f_en[0].cpu().numpy()
            mm_sf[i, k] = F.adaptive_avg_pool3d(x5, r)[0].cpu().numpy()
            mm_sp[i, k] = F.adaptive_avg_pool3d(pred, r)[0].cpu().numpy()
            del skips, bots, enh, f_en, avg_sk, x5, x4, x3, x2, x1, pred
        del x
        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"    [{i+1}/{N}] {el/60:.1f}m  "
                  f"ETA {el/(i+1)*(N-i-1)/60:.1f}m", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mm_en.flush(); mm_sf.flush(); mm_sp.flush()
    with open(meta_p, "w") as f:
        json.dump({"ids": list(ids), "res": r}, f)
    print(f"  Cache built in {(time.time()-t0)/60:.1f} min")


def load_cache():
    return {k: np.load(os.path.join(CACHE_DIR, f"{k}.npy"), mmap_mode="r")
            for k in ("f_en", "seg_feat", "seg_pred")}


# ═══════════════════════════════════════════════════════════════════════════
# B. MCFL  (Eqs. 9-15, Shen et al. TGRS 2025)
# ═══════════════════════════════════════════════════════════════════════════
class SSMBranch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln_in = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)
        self.dwconv = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.ssm = make_mamba(dim)
        self.ln_out = nn.LayerNorm(dim)

    def forward(self, x):
        B, C = x.shape[:2]
        sp = x.shape[2:]
        h = self.linear(self.ln_in(x.flatten(2).transpose(1, 2)))
        h = self.dwconv(h.transpose(1, 2).reshape(B, C, *sp))
        h = self.ln_out(self.ssm(h.flatten(2).transpose(1, 2)))
        return h.transpose(1, 2).reshape(B, C, *sp)


class MCFL(nn.Module):
    def __init__(self, in_dims, d_model):
        super().__init__()
        self.agg = nn.Sequential(
            nn.Conv3d(sum(in_dims), d_model, 1, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.enc_proj = nn.Sequential(
            nn.Conv3d(CH[4], d_model, 1, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.ssm_c = SSMBranch(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, max(d_model // 8, 8)), nn.ReLU(True),
            nn.Linear(max(d_model // 8, 8), d_model))
        self.ssm_s = SSMBranch(d_model)
        self.conv_s = nn.Conv3d(2, 1, 7, padding=3)

    def forward(self, feats, f_en):
        f_s = self.agg(torch.cat(feats, 1)) + self.enc_proj(f_en)
        # channelwise, Eqs. (10)-(12)
        h = self.ssm_c(f_s)
        a = F.adaptive_avg_pool3d(f_s, 1).flatten(1)
        m = F.adaptive_max_pool3d(f_s, 1).flatten(1)
        g = torch.sigmoid(self.mlp(a)) + torch.sigmoid(self.mlp(m))
        h = h * g.view(*g.shape, 1, 1, 1)
        # spatialwise, Eqs. (13)-(14)
        h2 = self.ssm_s(h)
        sa = h.mean(1, keepdim=True)
        sm = h.max(1, keepdim=True).values
        h2 = h2 * torch.sigmoid(self.conv_s(torch.cat([sa, sm], 1)))
        return h2 + f_s                      # Eq. (15)


# ═══════════════════════════════════════════════════════════════════════════
# C. MODEL
# ═══════════════════════════════════════════════════════════════════════════
class RadiomicsHead(nn.Module):
    def __init__(self, tasks_cfg, d_model=D_MODEL, res=CACHE_RES,
                 use_mcfl=USE_MCFL, dropout=DROPOUT):
        super().__init__()
        self.res, self.use_mcfl = res, use_mcfl
        self.tasks = list(tasks_cfg.keys())

        self.seg_proj = nn.Sequential(
            nn.Conv3d(CH[4] + 3, d_model, 1, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.cls_prelim = nn.Sequential(
            nn.Conv3d(CH[4], d_model, 3, padding=1, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.delta_emb = DeltaEmbed(32)
        self.prelim_heads = nn.ModuleDict({
            t: nn.Linear(d_model * 2 + 32, c["n"])
            for t, c in tasks_cfg.items()})

        n_logit = sum(c["n"] for c in tasks_cfg.values())
        if use_mcfl:
            self.mcfl = MCFL([d_model, d_model + n_logit], d_model)
            # LayerScale-style gate (Touvron et al., "Going Deeper with
            # Image Transformers", CaiT 2021): MCFL's contribution to f_cls
            # is scaled by a learnable per-channel gate that starts near
            # zero. Without this, an untrained MCFL block injects unscaled
            # noise into f_cls from step 0 of every fold -- on a 120-epoch,
            # ~226-patient schedule that is plenty of opportunity for a
            # genuinely useful module to never recover from a bad start,
            # which would be indistinguishable from "MCFL doesn't help"
            # without ever actually testing that claim.
            #
            # NOT initialised to an exact 0.0: the contribution added to
            # f_cls is `gate * f_x`, so d(loss)/d(mcfl's own weights) is
            # itself proportional to `gate`. An exact-zero gate would leave
            # every parameter inside self.mcfl gradient-starved indefinitely
            # -- only the gate itself would receive a (nonzero) gradient,
            # via d(loss)/d(gate) = d(loss)/d(contribution) * f_x, since f_x
            # is still computed even though it isn't yet added anywhere. A
            # small nonzero init (1e-3) keeps the initial contribution
            # negligible while letting the gate and MCFL's own weights
            # co-adapt from the first step, as in the LayerScale recipe.
            self.mcfl_gate = nn.Parameter(torch.full((d_model,), 1e-3))
        self.refine_ssm = SSMBranch(d_model)
        self.fuse = nn.Sequential(
            nn.Conv3d(d_model * 2, d_model, 3, padding=1, bias=False),
            nn.GroupNorm(8, d_model), nn.ReLU(True))
        self.heads = nn.ModuleDict({
            t: nn.Sequential(nn.Dropout(dropout),
                             nn.Linear(d_model * 2 + 32, c["n"]))
            for t, c in tasks_cfg.items()})

        # Per-task blend between z_pre (classification-only, no segmentation
        # evidence at all) and z (the fully fused representation -- this
        # always includes f_seg via `fuse` regardless of use_mcfl, plus the
        # gated MCFL refinement when use_mcfl=True). Every task previously
        # had NO choice but to consume z; this lets each task's own head
        # learn how much cross-task fusion actually helps IT, rather than
        # forcing idh to inherit whatever mixture works best on average
        # across idh/codel/grade combined. Init at logit=0 -> sigmoid=0.5,
        # a neutral blend that doesn't presuppose which tasks benefit --
        # unlike mcfl_gate, decaying this logit toward 0 under weight decay
        # pulls the MIX toward neutral (0.5), not toward "unused", so no
        # special no-decay carve-out is needed for it in build_param_groups.
        self.task_mix_logit = nn.ParameterDict({
            t: nn.Parameter(torch.zeros(())) for t in tasks_cfg})

    def _pool(self, x, delta):
        return torch.cat([F.adaptive_avg_pool3d(x, 1).flatten(1),
                          F.adaptive_max_pool3d(x, 1).flatten(1),
                          self.delta_emb(delta)], 1)

    def forward(self, f_en, seg_feat, seg_pred, delta):
        r = self.res
        f_en_r = F.interpolate(f_en, size=(r,) * 3, mode="trilinear",
                               align_corners=False)
        f_seg = self.seg_proj(torch.cat([seg_feat, seg_pred], 1))
        f_cls = self.cls_prelim(f_en_r)

        z_pre = self._pool(f_cls, delta)
        prelim = {t: h(z_pre) for t, h in self.prelim_heads.items()}
        lm = torch.cat([prelim[t] for t in self.tasks], 1)
        lm = lm.view(*lm.shape, 1, 1, 1).expand(-1, -1, r, r, r)
        f_cls_p = torch.cat([f_cls, lm], 1)

        if self.use_mcfl:
            f_x = self.mcfl([f_seg, f_cls_p], f_en_r)
            f_x = f_x * self.mcfl_gate.view(1, -1, 1, 1, 1)
        else:
            f_x = torch.zeros_like(f_cls)
        h = self.fuse(torch.cat([self.refine_ssm(f_cls + f_x), f_seg], 1))
        z = self._pool(h, delta)

        out = {}
        for t, hd in self.heads.items():
            mix = torch.sigmoid(self.task_mix_logit[t])
            z_t = z_pre + mix * (z - z_pre)
            out[t] = hd(z_t)
        return out, prelim

    def mcfl_gate_summary(self):
        """Mean/max |gate| and the fraction of channels the optimiser has
        actually opened (|gate| > 0.01), read after training. This is the
        direct, numerical answer to "did MCFL get used, or did the
        optimiser route around it?" -- a much stronger diagnostic than
        inferring from AUC deltas alone. A gate that stays near its 1e-3
        init means the data itself did not reward using MCFL; a gate that
        opens but AUC still doesn't improve means MCFL moved the
        representation without moving the decision."""
        if not self.use_mcfl:
            return None
        g = self.mcfl_gate.detach().abs()
        return {"mean_abs_gate": float(g.mean()),
                "max_abs_gate": float(g.max()),
                "frac_open": float((g > 0.01).float().mean())}

    def task_mix_summary(self):
        """Learned per-task blend toward the fused representation. 0.5 is
        the untrained init (neutral); a task settling well above it is
        choosing to lean on cross-task fusion, a task settling well below
        it is better served by the classification-only pathway. Meaningful
        regardless of use_mcfl, since z differs from z_pre either way
        (z always carries segmentation evidence via f_seg)."""
        return {t: float(torch.sigmoid(p).item())
                for t, p in self.task_mix_logit.items()}


def build_param_groups(model, base_lr, weight_decay, mcfl_lr_mult=1.0):
    """AdamW param groups that give MCFL's own parameters a head start.

    MCFL's contribution starts at ~1e-3 * f_x (see the gate's docstring
    above), so at the shared base_lr it would need far longer than 120
    epochs to catch up to modules that get strong gradient from step one
    (cls_prelim, the prelim heads). mcfl_lr_mult compensates. The gate
    itself is excluded from weight decay -- it is a 1D scale parameter, and
    decaying it toward zero fights against letting it grow when the data
    supports using MCFL, exactly the effect this whole change exists to
    remove. Every other parameter is unchanged from a single flat AdamW
    group, so USE_MCFL=False runs are bit-for-bit unaffected (self.mcfl and
    self.mcfl_gate do not exist on that model, so both extra groups end up
    empty and are omitted).
    """
    mcfl_params, mcfl_gate_params, base_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "mcfl_gate":
            mcfl_gate_params.append(p)
        elif name.startswith("mcfl."):
            mcfl_params.append(p)
        else:
            base_params.append(p)

    groups = [{"params": base_params, "lr": base_lr,
              "weight_decay": weight_decay}]
    if mcfl_params:
        groups.append({"params": mcfl_params, "lr": base_lr * mcfl_lr_mult,
                       "weight_decay": weight_decay})
    if mcfl_gate_params:
        groups.append({"params": mcfl_gate_params,
                       "lr": base_lr * mcfl_lr_mult, "weight_decay": 0.0})
    return groups


# ═══════════════════════════════════════════════════════════════════════════
# D. LOGIT-ADJUSTED LOSS
# ═══════════════════════════════════════════════════════════════════════════
def logit_adjustment(y, n_cls, tau=TAU):
    """log-prior offsets. Menon et al. ICLR 2021: adding tau*log(prior) to
    the logits INSIDE the loss makes the plain argmax at inference
    Bayes-optimal for balanced error. Unlike inverse-frequency weighting it
    does not inflate the minority gradient magnitude (which destabilises
    training on ~40-positive tasks); it shifts the decision boundary
    analytically instead."""
    counts = np.array([(y == c).sum() for c in range(n_cls)], dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    prior = counts / counts.sum()
    return torch.tensor(tau * np.log(prior), dtype=torch.float32,
                        device=device)


def masked_la_ce(logits, target, adj):
    m = target >= 0
    if m.sum() == 0:
        return None
    return F.cross_entropy(logits[m] + adj.view(1, -1), target[m])


# ═══════════════════════════════════════════════════════════════════════════
# E. METRICS
# ═══════════════════════════════════════════════════════════════════════════
def full_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = (2 * ppv * sens / (ppv + sens)
          if (ppv + sens) and ppv == ppv and sens == sens else np.nan)
    return dict(auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
                acc=(tp + tn) / max(len(y), 1),
                bacc=float(np.nanmean([sens, spec])),
                sens=sens, spec=spec, ppv=ppv, npv=npv, f1=f1,
                brier=brier_score_loss(y, p), thr=thr)


def fit_thr(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def boot_ci(fn, y, p, n_boot=N_BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        k = rng.integers(0, len(y), len(y))
        if len(np.unique(y[k])) > 1:
            r = fn(y[k], p[k])
            if r == r:
                v.append(r)
    return _percentile_ci(v)


# ═══════════════════════════════════════════════════════════════════════════
# F. TRAIN / EVAL
# ═══════════════════════════════════════════════════════════════════════════
def gather(arr, idx, ck):
    return torch.from_numpy(
        np.stack([arr[i, k] for i, k in zip(idx, ck)], 0).astype(np.float32)
    ).to(device)


def run_cv(cache, labels, tasks_cfg, ids):
    y = {t: labels[c["col"]].values.astype(np.int64)
         for t, c in tasks_cfg.items()}
    ids_arr = np.array(ids)
    strat = labels["grade_bin_brats"].values.copy()
    strat[strat < 0] = 2
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    oof = []
    for fold, (tr_all, va) in enumerate(
            skf.split(np.zeros(len(ids)), strat), 1):
        print(f"\n  ── fold {fold}/{N_FOLDS} ──")
        # inner split of the TRAINING fold, for threshold fitting only
        inner_s = strat[tr_all]
        tr, inner_val = train_test_split(
            tr_all, test_size=INNER_VAL, stratify=inner_s,
            random_state=SEED + fold)

        rng = np.random.default_rng(SEED + fold)
        torch.manual_seed(SEED + fold)
        model = RadiomicsHead(tasks_cfg).to(device)
        opt = torch.optim.AdamW(
            build_param_groups(model, LR, WD, mcfl_lr_mult=MCFL_LR_MULT),
            lr=LR)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        adj = {t: logit_adjustment(y[t][tr][y[t][tr] >= 0], c["n"])
               for t, c in tasks_cfg.items()}

        for ep in range(EPOCHS):
            model.train()
            perm = rng.permutation(len(tr))
            for b0 in range(0, len(perm), BS):
                sel = tr[perm[b0:b0 + BS]]
                ck = rng.integers(0, len(ALL_COMBOS), size=len(sel))
                delta = torch.tensor([ALL_COMBOS[k] for k in ck],
                                     dtype=torch.float32, device=device)
                out, pre = model(gather(cache["f_en"], sel, ck),
                                 gather(cache["seg_feat"], sel, ck),
                                 gather(cache["seg_pred"], sel, ck), delta)
                loss = torch.zeros((), device=device)
                n = 0
                for t in tasks_cfg:
                    tgt = torch.tensor(y[t][sel], dtype=torch.long,
                                       device=device)
                    lm = masked_la_ce(out[t], tgt, adj[t])
                    la = masked_la_ce(pre[t], tgt, adj[t])
                    if lm is not None:
                        loss = loss + lm; n += 1
                    if la is not None:
                        loss = loss + W_AUX * la
                if n == 0:
                    continue
                loss = loss / n
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        if model.use_mcfl:
            gs = model.mcfl_gate_summary()
            print(f"    fold {fold} MCFL gate: mean|g|={gs['mean_abs_gate']:.4f}  "
                  f"max|g|={gs['max_abs_gate']:.4f}  "
                  f"frac_open(>0.01)={gs['frac_open']:.2f}")

        # ── collect inner-val (threshold fitting) and outer-val (report) ──
        model.eval()
        with torch.no_grad():
            for split_name, idx in (("inner", inner_val), ("outer", va)):
                for k, combo in enumerate(ALL_COMBOS):
                    key = "".join(str(c) for c in combo)
                    delta = torch.tensor([combo] * len(idx),
                                         dtype=torch.float32, device=device)
                    ckv = np.full(len(idx), k)
                    out, _ = model(gather(cache["f_en"], idx, ckv),
                                   gather(cache["seg_feat"], idx, ckv),
                                   gather(cache["seg_pred"], idx, ckv), delta)
                    for t in tasks_cfg:
                        pr = F.softmax(out[t], 1)[:, 1].cpu().numpy()
                        for j, pi in enumerate(idx):
                            oof.append({"fold": fold, "split": split_name,
                                        "pid": ids_arr[pi], "combo": key,
                                        "has_t1ce": bool(combo[1]),
                                        "n_mods": int(sum(combo)),
                                        "task": t, "true": int(y[t][pi]),
                                        "prob": float(pr[j])})
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pd.DataFrame(oof)


def report(df, tasks_cfg):
    for task in tasks_cfg:
        print("\n" + "=" * 78)
        print(f"  {task.upper()} — pooled out-of-fold, {N_FOLDS}-fold CV")
        print("=" * 78)
        print(f"  {'Combo':<7}{'Mods':<18}{'n':>5}{'AUC':>7}{'95% CI':>15}"
              f"{'bAcc':>7}{'Sens':>7}{'Spec':>7}{'PPV':>7}{'NPV':>7}"
              f"{'F1':>7}")
        print(f"  {'-'*7}{'-'*18}{'-'*5}{'-'*7}{'-'*15}{'-'*7}{'-'*7}"
              f"{'-'*7}{'-'*7}{'-'*7}{'-'*7}")
        rows = []
        for combo in ALL_COMBOS:
            key = "".join(str(c) for c in combo)
            mods = "+".join(MODALITY_NAMES[m] for m in range(4) if combo[m])
            inner = df[(df.task == task) & (df.combo == key) &
                       (df.split == "inner") & (df.true >= 0)]
            outer = df[(df.task == task) & (df.combo == key) &
                       (df.split == "outer") & (df.true >= 0)]
            if outer.empty or outer.true.nunique() < 2:
                continue
            thr = (fit_thr(inner.true.values, inner.prob.values)
                   if not inner.empty and inner.true.nunique() > 1 else 0.5)
            yv, pv = outer.true.values.astype(int), outer.prob.values
            m = full_metrics(yv, pv, thr)
            lo, hi = boot_ci(lambda u, v: roc_auc_score(u, v), yv, pv)
            rows.append({"task": task, "combo": key, "mods": mods,
                         "has_t1ce": bool(combo[1]), "n": len(yv),
                         "auc_lo": lo, "auc_hi": hi, **m})
            print(f"  {key:<7}{mods:<18}{len(yv):>5}{m['auc']:>7.3f}"
                  f"{f'[{lo:.2f},{hi:.2f}]':>15}{m['bacc']*100:>6.1f}%"
                  f"{m['sens']*100:>6.1f}%{m['spec']*100:>6.1f}%"
                  f"{m['ppv']*100:>6.1f}%{m['npv']*100:>6.1f}%"
                  f"{m['f1']*100:>6.1f}%")
        d = pd.DataFrame(rows)
        if d.empty:
            continue
        print(f"  {'-'*7}{'-'*18}{'-'*5}{'-'*7}{'-'*15}{'-'*7}{'-'*7}"
              f"{'-'*7}{'-'*7}{'-'*7}{'-'*7}")
        print(f"  {'MEAN15':<7}{'':18}{'':5}{d.auc.mean():>7.3f}{'':15}"
              f"{d.bacc.mean()*100:>6.1f}%{d.sens.mean()*100:>6.1f}%"
              f"{d.spec.mean()*100:>6.1f}%{d.ppv.mean()*100:>6.1f}%"
              f"{d.npv.mean()*100:>6.1f}%{d.f1.mean()*100:>6.1f}%")
        wt, nt = d[d.has_t1ce], d[~d.has_t1ce]
        print(f"  {'':7}{'with T1ce (8)':<18}{'':5}{wt.auc.mean():>7.3f}"
              f"{'':15}{wt.bacc.mean()*100:>6.1f}%{wt.sens.mean()*100:>6.1f}%"
              f"{wt.spec.mean()*100:>6.1f}%")
        print(f"  {'':7}{'without T1ce (7)':<18}{'':5}{nt.auc.mean():>7.3f}"
              f"{'':15}{nt.bacc.mean()*100:>6.1f}%{nt.sens.mean()*100:>6.1f}%"
              f"{nt.spec.mean()*100:>6.1f}%")
        gap = abs(d.sens.mean() - d.spec.mean()) * 100
        print(f"\n  |sens - spec| = {gap:.1f} pts. Logit adjustment targets")
        print(f"  balanced error directly, so a small gap here means the")
        print(f"  operating point needs no post-hoc rescue. A large gap on")
        print(f"  a task with near-chance AUC is expected and not fixable:")
        print(f"  there is no ranking to threshold.")
        d.to_csv(os.path.join(OUT_DIR, f"metrics_{task}.csv"), index=False)


def main():
    print("=" * 78)
    print(f"  RSMTMamba-RADIOMICS  —  USE_MCFL={USE_MCFL}, "
          f"{N_FOLDS}-fold CV, logit adjustment (tau={TAU})")
    print("=" * 78)

    labels = load_labels()
    ids = labels["patient_id"].tolist()
    tasks_cfg = usable_tasks(labels)
    if not tasks_cfg:
        return
    print(f"  {len(ids)} patients, tasks: {list(tasks_cfg.keys())}")
    print("  Segmentation is NOT trained here -- MMTSeg's frozen features")
    print("  enter MCFL as cross-task evidence. Segmentation results remain")
    print("  those already validated externally (78.63% MEAN15, 4.1mm bAHD).")

    model = load_backbone()
    build_cache(model, ids)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cache = load_cache()

    df = run_cv(cache, labels, tasks_cfg, ids)
    df.to_csv(os.path.join(OUT_DIR, "oof_predictions.csv"), index=False)
    report(df, tasks_cfg)

    print("\n" + "=" * 78)
    print("  READING THIS")
    print("=" * 78)
    print("  Every number is pooled out-of-fold over all 374 patients, so")
    print("  the per-subset bouncing seen with a single ~85-patient draw")
    print("  should largely disappear. Intervals are the honest check --")
    print("  if they are still wide, the sample, not the method, is the")
    print("  limit.")
    print("  codel remains reported in full and will remain poor. Present")
    print("  it as the controlled negative it is, with the four confirming")
    print("  controls, not as a performance row.")
    print("  Rerun with USE_MCFL=False for the cross-task ablation; it now")
    print("  costs minutes rather than hours.")
    print(f"\n  Outputs -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
