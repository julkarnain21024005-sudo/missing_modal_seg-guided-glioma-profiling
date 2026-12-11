"""UTSW per-subset handcrafted radiomics — 15 sequences, same protocol as
the EGD version. Self-contained (no string-replacement hacks).

    python handcrafted_15_utsw.py         # ~35 min GPU

Produces: ./ft_ablation_utsw_ext/results/utsw_stats_15.csv
(one row per patient per modality subset; absent modalities' stats are NaN)

Protocol identical to EGD handcrafted_15.py: features from the model's
own predicted WT mask (recomputed per subset), absent modalities' stats
blinded to NaN, fair LR with inner-split C selection on the frozen
UTSW folds."""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import ab_config as C
import p2_config as P2
from ab_common import build_split, load_labels, free, fast_auc, COMBO_KEYS
from mmtseg_multitask_heads import (load_backbone, EGDVolumes, vol_collate,
                                    usable_tasks, ALL_COMBOS, N_MOD,
                                    MODALITY_NAMES, device)

ap = argparse.ArgumentParser()
args = ap.parse_args()

# ── UTSW paths (hardcoded, no config indirection) ────────────────────────
UTSW_DIR = os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed")
UTSW_SPLIT = os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json")
OUT_P = os.environ.get("UTSW_STATS", "ft_ablation_utsw_ext/results/utsw_stats_15.csv")
os.makedirs(os.path.dirname(OUT_P), exist_ok=True)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def region_stats(xv, wt, et, present):
    """Same as EGD version: fair per-subset stats with absent modalities
    blinded to NaN."""
    core = wt & ~et
    core = core if core.any() else wt
    row, means = {}, {}
    for m in range(N_MOD):
        v_wt = xv[m][wt] if wt.any() else np.zeros(1)
        v_et = xv[m][et] if et.any() else np.zeros(1)
        v_co = xv[m][core] if core.any() else np.zeros(1)
        if m in present:
            row[f"{MODALITY_NAMES[m]}_mean"] = float(v_wt.mean())
            row[f"{MODALITY_NAMES[m]}_std"] = float(v_wt.std())
            row[f"{MODALITY_NAMES[m]}_p50"] = float(np.median(v_wt))
            row[f"{MODALITY_NAMES[m]}_etmean"] = float(v_et.mean()) if et.any() else 0.0
            row[f"{MODALITY_NAMES[m]}_comean"] = float(v_co.mean())
            row[f"{MODALITY_NAMES[m]}_etdiff"] = (
                float(v_et.mean() - v_co.mean()) if et.any() else 0.0)
            means[m] = float(v_wt.mean())
        else:
            for k in ("mean", "std", "p50", "etmean", "comean", "etdiff"):
                row[f"{MODALITY_NAMES[m]}_{k}"] = np.nan
            means[m] = np.nan
    for a, b in ((1, 0), (1, 2), (1, 3), (0, 3)):
        va, vb = means.get(a), means.get(b)
        row[f"ratio_{MODALITY_NAMES[a]}_{MODALITY_NAMES[b]}"] = (
            va / (abs(vb) + 1e-6) if va == va and vb == vb else np.nan)
    row["et_frac"] = float(et.sum()) / max(float(wt.sum()), 1.0)
    row["et_present"] = int(et.any())
    row["mask_vox"] = int(wt.sum())
    return row


# ── Phase 1: build per-subset stats ──────────────────────────────────────────
with open(UTSW_SPLIT) as f:
    utsw_split = json.load(f)
ids = utsw_split["cls_ids"]

if os.path.exists(OUT_P):
    feats = pd.read_csv(OUT_P, dtype={"pid": str, "combo": str})
    feats["combo"] = feats["combo"].astype(str).str.zfill(4)
    print(f"  reusing per-subset stats: {OUT_P}")
else:
    model = load_backbone(C.BASE_CKPT)
    rows = []
    ld = DataLoader(EGDVolumes(ids, data_dir=UTSW_DIR), batch_size=1,
                    shuffle=False, num_workers=0, collate_fn=vol_collate)
    with torch.no_grad():
        for i, batch in enumerate(ld):
            xv = batch["x"][0].numpy()
            x = batch["x"].to(device)
            for cb in ALL_COMBOS:
                key = "".join(str(c) for c in cb)
                dlt = torch.tensor([cb], dtype=torch.float32, device=device)
                xm = [x[:, m:m + 1] * dlt[:, m].view(1, 1, 1, 1, 1)
                      for m in range(N_MOD)]
                out = model.extract_taps(xm, dlt, want_seg=True)
                mask = out["seg"][0, 0].cpu().numpy() >= 0.5
                et = out["seg"][0, 2].cpu().numpy() >= 0.5
                r = {"pid": batch["pid"][0], "combo": key}
                r.update(region_stats(xv, mask, et,
                                   {m for m in range(N_MOD) if cb[m]}))
                rows.append(r)
                del out, xm
            del x, xv
            if (i + 1) % 25 == 0:
                pd.DataFrame(rows).to_csv(OUT_P + ".partial.csv", index=False)   # release: never mistaken for the full file
                print(f"    [{i+1}/{len(ids)}]", flush=True)
            free()
    del model
    free()
    feats = pd.DataFrame(rows)
    feats.to_csv(OUT_P, index=False)

# ── Phase 2: LR on the frozen UTSW folds ─────────────────────────────────
labels = pd.read_csv(os.path.join(UTSW_DIR, "labels.csv"),
                     dtype={"patient_id": str})
labels_cls = (labels[labels.patient_id.isin(ids)]
            .set_index("patient_id").loc[ids].reset_index())
tasks = usable_tasks(labels_cls)
lab = labels_cls.set_index("patient_id")
pos = {p: i for i, p in enumerate(ids)}

# build strata (same as UTSW pipeline)
from ab_common import make_strata
strata = make_strata(labels_cls, tasks)


def lr_fit_eval(Xtr, ytr, Xte, yte):
    mu = np.nanmean(Xtr, 0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.nanstd(Xtr, 0)
    sd = np.where(np.isnan(sd) | (sd < 1e-9), 1.0, sd)
    Z = lambda M: (np.where(np.isnan(M), mu, M) - mu) / sd
    li = np.where(ytr >= 0)[0]
    if len(li) < 20:
        return float("nan"), None
    best_c, best_a = 1.0, -1.0
    if len(li) > 40:
        itr, iva = train_test_split(li, test_size=0.2,
                                    stratify=ytr[li], random_state=0)
        for c in (0.01, 0.1, 1.0, 10.0):
            try:
                clf = LogisticRegression(C=c, max_iter=2000,
                                       class_weight="balanced")
                clf.fit(Z(Xtr)[itr], ytr[itr])
                a = fast_auc(ytr[iva],
                            clf.predict_proba(Z(Xtr)[iva])[:, 1])
                if a == a and a > best_a:
                    best_a, best_c = a, c
            except Exception:
                continue
    clf = LogisticRegression(C=best_c, max_iter=2000,
                           class_weight="balanced")
    clf.fit(Z(Xtr)[li], ytr[li])
    te = yte >= 0
    if te.sum() < 10 or len(np.unique(yte[te])) < 2:
        return float("nan"), None
    pr = clf.predict_proba(Z(Xte)[te])[:, 1]
    return fast_auc(yte[te], pr), (pr, yte[te])


print("\n  UTSW HANDCRAFTED MEAN15 per subset (fair, frozen folds)")
for key in sorted(feats.combo.unique()):
    sub = feats[feats.combo == key].set_index("pid").drop(
        columns=["combo"])
    # blind absent modalities' columns to NaN (already NaN from region_stats)
    avail = [c for c in sub.columns if c not in
             ("mask_vox", "et_frac", "et_present")]
    X = sub.loc[ids, avail].values.astype(float)
    # append availability vector
    d = np.tile(np.array([1.0 if key[m] == "1" else 0.0
                        for m in range(N_MOD)]
               + [key.count("1") / 4.0]), (len(ids), 1))
    X = np.column_stack([X, d])
    line = []
    for t in tasks:
        yt = lab[tasks[t]["col"]].values.astype(int)
        aucs = []
        for f in utsw_split["folds"]:
            tr = np.array([pos[p] for p in f["train"]])
            va = np.array([pos[p] for p in f["val"]])
            a, _ = lr_fit_eval(X[tr], yt[tr], X[va], yt[va])
            aucs.append(a)
        line.append(f"{t}={np.nanmean(aucs):.3f}")
    print(f"  {key}: " + "  ".join(line), flush=True)

print(f"\n  → {OUT_P}")
