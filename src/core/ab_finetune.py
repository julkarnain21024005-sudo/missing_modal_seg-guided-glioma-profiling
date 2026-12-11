"""
═══════════════════════════════════════════════════════════════════════════════
ab_finetune.py — MMTSeg backbone adaptation on EGD at 10 / 30 / 50 / 100 %
═══════════════════════════════════════════════════════════════════════════════

Only whole-tumour segmentation is supervised (EGD masks are binary WT, and
channels 1-2 have no ground truth here). No molecular label ever reaches the
backbone. What the fractions change is how much EGD imagery the frozen feature
extractor has seen before rsmtmamba_radiomics consumes it.

FOUR THINGS THIS DOES THAT A NAIVE FINE-TUNE LOOP DOES NOT
──────────────────────────────────────────────────────────
1. Refuses FT_MODE settings that cannot move f_en. With USE_MCFL=False the
   classification head is dominated by f_en (the CMF output). FT_MODE="decoder"
   leaves f_en bit-identical to zero-shot, so the ablation would compare a
   backbone against itself. set_trainable() asserts against that.

2. Equal optimiser budget across fractions (FT_BUDGET_MODE="steps"). Fixed
   epochs would give the 100% run 10x the gradient steps of the 10% run and the
   result would confound data quantity with optimisation.

3. Model selection on a fine-tuning validation slice that is disjoint from
   every support set. At 10% (~8 patients) an unselected checkpoint is mostly
   a measurement of when you happened to stop.

4. Present-modality-only forward. For an absent modality delta_m = 0 zeroes its
   contribution in both _avg_skips and CMF, so its encoder receives exactly
   zero gradient. Skipping it is identical arithmetic and up to 4x cheaper.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint

from mmtseg_multitask_heads import (
    load_backbone, EGDVolumes, vol_collate, wt_loss,
    ALL_COMBOS, N_MOD, MODALITY_NAMES, device,
)

import ab_config as C
from ab_common import free, log, COMBO_KEYS


# ═════════════════════════════════════════════════════════════════════════════
# A. WHAT IS TRAINABLE
# ═════════════════════════════════════════════════════════════════════════════
_F_EN_TOKENS = {"norm", "cmf", "ufe", "encoder", "full"}


def set_trainable(model, mode):
    """Freeze everything, then unfreeze the modules named in `mode`.

    Returns (n_trainable_params, flags) where flags records which stages need
    autograd so forward_seg_ft can keep the rest under no_grad.
    """
    tokens = set(t for t in mode.replace("+", " ").split() if t)
    unknown = tokens - (_F_EN_TOKENS | {"decoder"})
    if unknown:
        raise ValueError(f"unknown FT_MODE token(s): {sorted(unknown)}")

    assert tokens & _F_EN_TOKENS, (
        f"FT_MODE={mode!r} touches nothing upstream of f_en (the CMF output). "
        f"With USE_MCFL=False the radiomics head is dominated by f_en, so this "
        f"backbone would produce bit-identical classification features to the "
        f"zero-shot one and the fraction ablation would be vacuous. Add at "
        f"least one of {sorted(_F_EN_TOKENS)}.")

    for p in model.parameters():
        p.requires_grad_(False)

    if "full" in tokens:
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        if "norm" in tokens:
            # InstanceNorm3d affine params live inside enc_m AND seg_dec, so
            # this single token moves both the classification and the
            # segmentation stream for a few tens of thousands of parameters.
            for mod in model.modules():
                if isinstance(mod, nn.InstanceNorm3d) and mod.affine:
                    for p in mod.parameters():
                        p.requires_grad_(True)
        for tok, module in (("decoder", model.seg_dec), ("cmf", model.cmf),
                            ("ufe", model.ufe), ("encoder", model.enc_m)):
            if tok in tokens:
                for p in module.parameters():
                    p.requires_grad_(True)

    def _any(module):
        return any(p.requires_grad for p in module.parameters())

    flags = {"enc": _any(model.enc_m), "ufe": _any(model.ufe),
             "cmf": _any(model.cmf), "dec": _any(model.seg_dec)}
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n, flags


def trainable_state(model):
    """Only the tensors that were actually adapted — keeps checkpoints small
    (tens of MB rather than hundreds) and makes 'what changed' auditable."""
    named = {k: p for k, p in model.named_parameters() if p.requires_grad}
    return {k: p.detach().cpu().clone() for k, p in named.items()}


def apply_ft_state(model, ckpt_path):
    """Rebuild a fine-tuned backbone: base checkpoint + the adapted tensors.

    Guarded rather than trusting: an adapted key that does not exist in the
    model means the checkpoint came from a different FT_MODE or a different
    architecture revision, and silently ignoring it would produce a backbone
    that is neither zero-shot nor fine-tuned.
    """
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = model.state_dict()
    unknown = [k for k in blob["state"] if k not in sd]
    assert not unknown, f"fine-tuned keys absent from model: {unknown[:5]}"
    merged = dict(sd)
    for k, v in blob["state"].items():
        merged[k] = v.to(sd[k].device, dtype=sd[k].dtype)
    model.load_state_dict(merged, strict=True)
    return blob.get("meta", {})


# ═════════════════════════════════════════════════════════════════════════════
# B. FORWARD
# ═════════════════════════════════════════════════════════════════════════════
def _enc_forward(enc3d, x, use_ckpt):
    """Encoder3D.forward with optional per-block gradient checkpointing.
    Required on 8GB when FT_MODE touches encoder parameters."""
    skips = []
    for i, layer in enumerate(enc3d.enc):
        x = (checkpoint(layer, x, use_reentrant=False)
             if (use_ckpt and torch.is_grad_enabled()) else layer(x))
        if i < 4:
            skips.append(x)
            x = enc3d.pool(x)
    bottleneck = enc3d.pool(x)
    skips.append(x)
    return skips, bottleneck


def forward_seg_ft(model, x, delta, flags, use_ckpt=False):
    """Segmentation forward for fine-tuning.

    x     : (1, 4, 128, 128, 128) raw volume (masking happens here)
    delta : (1, 4) modality-availability vector
    flags : from set_trainable(); decides which stages need autograd
    """
    present = [m for m in range(N_MOD) if float(delta[0, m]) > 0]
    assert present, "empty modality subset — ALL_COMBOS should exclude it"
    denom = delta.sum(1).clamp(min=1.0)

    g_enc = flags["enc"]
    g_mid = g_enc or flags["ufe"] or flags["cmf"]

    skips_p, bots_p = {}, {}
    with torch.set_grad_enabled(g_enc):
        for m in present:
            sk, bt = _enc_forward(model.enc_m[m], x[:, m:m + 1], use_ckpt)
            skips_p[m], bots_p[m] = sk, bt
        # delta-weighted skip average over PRESENT modalities only; absent
        # modalities are multiplied by 0 in MMTSeg._avg_skips, so omitting
        # them is identical arithmetic and receives identical (zero) gradient
        avg_sk = []
        for l in range(5):
            acc = None
            for m in present:
                acc = skips_p[m][l] if acc is None else acc + skips_p[m][l]
            avg_sk.append(acc / denom.view(-1, *([1] * (acc.ndim - 1))))

    with torch.set_grad_enabled(g_mid):
        ref = bots_p[present[0]]
        enh = []
        for m in range(N_MOD):
            if m in present:
                enh.append(model.ufe[m](bots_p[m]))
            else:
                # CMF multiplies each modality sequence by delta_m, so an
                # absent modality's values are annihilated before use
                enh.append(torch.zeros_like(ref))
        f_en = model.cmf(enh, delta)

    seg, _ = model.seg_dec(f_en, avg_sk)
    return seg


# ═════════════════════════════════════════════════════════════════════════════
# C. VALIDATION
# ═════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def val_dice(model, ids, flags, combos=None):
    """Mean WT Dice on the fine-tuning validation slice over a few subsets.
    Cheap on purpose — this drives model selection, not the reported result."""
    if not ids:
        return float("nan"), {}
    combos = combos or C.FT_EVAL_COMBOS
    keys = [tuple(int(c) for c in k) for k in combos]
    # forward_seg_ft re-enables grad for the stages listed in `flags`, and
    # torch.set_grad_enabled(True) overrides an enclosing no_grad. Zero the
    # flags so validation never builds a graph.
    flags = {k: False for k in flags}
    was_training = model.training
    model.eval()
    per = {k: [] for k in combos}
    ld = DataLoader(EGDVolumes(ids, data_dir=C.DATA_DIR), batch_size=1,
                    shuffle=False, num_workers=0, collate_fn=vol_collate)
    for batch in ld:
        x = batch["x"].to(device)
        gt = (batch["seg"].to(device) > 0).float()
        for key, combo in zip(combos, keys):
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)
            seg = forward_seg_ft(model, x, dlt, flags, use_ckpt=False)
            p = (seg[:, 0] >= 0.5).float()
            inter = (p * gt).sum()
            per[key].append(float((2 * inter + 1e-6) /
                                  (p.sum() + gt.sum() + 1e-6)))
            del seg
        del x, gt
    free()
    if was_training:
        model.train()
    means = {k: float(np.mean(v)) for k, v in per.items()}
    return float(np.mean(list(means.values()))), means


# ═════════════════════════════════════════════════════════════════════════════
# D. FINE-TUNING DRIVER
# ═════════════════════════════════════════════════════════════════════════════
def _lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def finetune(support_ids, val_ids, out_ckpt, ft_mode=None, seed=C.SEED,
             log_path=None):
    """Adapt a fresh copy of the base backbone on `support_ids`.

    Writes {out_ckpt} containing only the adapted tensors plus a meta block
    with the training curve, so the run is resumable and auditable.
    """
    ft_mode = ft_mode or C.FT_MODE
    if os.path.exists(out_ckpt):
        blob = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        log(f"  Reusing fine-tuned checkpoint: {os.path.basename(out_ckpt)} "
            f"(best val Dice {blob['meta'].get('best_val_dice', float('nan')):.4f})",
            log_path)
        return blob["meta"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = load_backbone(C.BASE_CKPT)          # loads frozen + eval
    n_train, flags = set_trainable(model, ft_mode)
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"  FT_MODE={ft_mode}  trainable={n_train:,} params  "
        f"grad stages={ {k: v for k, v in flags.items()} }", log_path)

    use_ckpt = C.FT_GRAD_CKPT and flags["enc"]
    if use_ckpt:
        log("  gradient checkpointing ON for encoders (encoder params are "
            "trainable in this mode)", log_path)

    opt = torch.optim.AdamW(params, lr=C.FT_LR, weight_decay=C.FT_WD)
    scaler = torch.cuda.amp.GradScaler(
        enabled=C.FT_AMP and torch.cuda.is_available())

    if C.FT_BUDGET_MODE == "steps":
        total_steps = C.FT_STEPS
    else:
        total_steps = max(1, (C.FT_EPOCHS * len(support_ids)) // C.FT_ACCUM)
    log(f"  support={len(support_ids)}  ft-val={len(val_ids)}  "
        f"budget={total_steps} optimiser steps "
        f"(accum={C.FT_ACCUM}, effective batch {C.FT_ACCUM})", log_path)

    ds = EGDVolumes(support_ids, data_dir=C.DATA_DIR)
    ld = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0,
                    collate_fn=vol_collate, drop_last=False)

    model.train()
    best = {"dice": -1.0, "state": None, "step": -1}
    history = []
    step, micro, t0 = 0, 0, time.time()
    opt.zero_grad(set_to_none=True)

    # Baseline: where does the backbone start on this validation slice?
    d0, per0 = val_dice(model, val_ids, flags)
    history.append({"step": 0, "val_dice": d0, "per_combo": per0})
    log(f"    step {0:>5}  val Dice {d0*100:.2f}%  (pre-adaptation)", log_path)
    best = {"dice": d0, "state": trainable_state(model), "step": 0}

    running, nb = 0.0, 0
    while step < total_steps:
        for batch in ld:
            if step >= total_steps:
                break
            x = batch["x"].to(device)
            gt = (batch["seg"].to(device) > 0)
            # one random modality subset per sample, mirroring MMTSeg's own
            # training regime — this is what makes the adaptation
            # missing-modality aware rather than full-modality only
            combo = ALL_COMBOS[int(rng.integers(len(ALL_COMBOS)))]
            dlt = torch.tensor([combo], dtype=torch.float32, device=device)

            with torch.cuda.amp.autocast(
                    enabled=C.FT_AMP and torch.cuda.is_available()):
                seg = forward_seg_ft(model, x, dlt, flags, use_ckpt=use_ckpt)
                loss = wt_loss(seg, gt) / C.FT_ACCUM

            scaler.scale(loss).backward()
            running += float(loss) * C.FT_ACCUM
            nb += 1
            micro += 1
            del x, gt, seg

            if micro % C.FT_ACCUM == 0:
                for g in opt.param_groups:
                    g["lr"] = _lr_at(step, total_steps, C.FT_LR, C.FT_WARMUP)
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, C.FT_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1

                if step % C.FT_EVAL_EVERY == 0 or step == total_steps:
                    d, per = val_dice(model, val_ids, flags)
                    history.append({"step": step, "val_dice": d,
                                    "per_combo": per,
                                    "train_loss": running / max(nb, 1)})
                    log(f"    step {step:>5}  loss {running/max(nb,1):.4f}  "
                        f"val Dice {d*100:.2f}%  "
                        f"[{(time.time()-t0)/60:.1f}m]", log_path)
                    running, nb = 0.0, 0
                    if d > best["dice"]:
                        best = {"dice": d, "state": trainable_state(model),
                                "step": step}
                    model.train()
            if micro % 16 == 0:
                free()

    meta = {"ft_mode": ft_mode, "n_support": len(support_ids),
            "n_val": len(val_ids), "support_ids": list(support_ids),
            "val_ids": list(val_ids), "total_steps": total_steps,
            "n_trainable": int(n_train), "best_step": best["step"],
            "best_val_dice": best["dice"], "pre_val_dice": d0,
            "history": history, "seed": seed,
            "minutes": (time.time() - t0) / 60.0}

    torch.save({"state": best["state"], "meta": meta}, out_ckpt)
    log(f"  best val Dice {best['dice']*100:.2f}% at step {best['step']} "
        f"(pre-adaptation {d0*100:.2f}%) → {os.path.basename(out_ckpt)}",
        log_path)
    if best["step"] == 0:
        log("  [!] Model selection kept the PRE-adaptation weights: this "
            "fraction did not improve validation Dice at all. That is a "
            "legitimate result, but the corresponding classification features "
            "will be identical to zero-shot — expect a null row.", log_path)

    del model, opt, params
    free()
    return meta


def load_finetuned(ckpt_path):
    """Base backbone with the adapted tensors applied, frozen and in eval."""
    model = load_backbone(C.BASE_CKPT)
    meta = apply_ft_state(model, ckpt_path)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, meta
