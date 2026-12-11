"""UCSF-PDGM per-subset handcrafted statistics for the external test of the stacked
(es+hc) head - the SAME extractor as handcrafted_15_utsw.py and the EGD
handcrafted_15.py: features of each present sequence inside the model's own
predicted mask, recomputed for every sequence subset (absent sequences -> NaN).
region_stats() is copied verbatim from handcrafted_15_utsw.py. Nothing is fitted
here (the UTSW script's phase 2, a logistic regression on UTSW folds, is left out).

    python handcrafted_15_ucsf.py \
        --ucsf-dir /kaggle/working/UCSF_MMTSeg_Preprocessed \
        --ids /kaggle/working/ft_ablation_ucsf/ids.json \
        --out /kaggle/working/ft_ablation_ucsf/ucsf_stats_15.csv \
        --utsw-dir <UTSW_MMTSeg_Preprocessed> --utsw-stats <handcrafteds/utsw_stats_15.csv> \
        [--egd-stats <handcrafteds/handcrafted_pred_15.csv>]

VERIFY (default): the first --n-verify UTSW patients of --utsw-stats are recomputed
with this code and the same checkpoint and compared with their stored rows. If they
do not match (column set, or any statistic off by more than --tol x its spread), the
script stops: UCSF stats made now would not be comparable with the ones the stacker
was trained on.
Resumable: patients already complete (15 rows) in --out are kept; writes every 10.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import ab_config as C
from ab_common import free
from mmtseg_multitask_heads import (load_backbone, EGDVolumes, vol_collate,
                                    ALL_COMBOS, N_MOD, MODALITY_NAMES, device)

VERSION = "handcrafted_15_ucsf 1.0"
ap = argparse.ArgumentParser()
ap.add_argument("--ucsf-dir", default=os.environ.get("UCSF_PRE", "UCSF_MMTSeg_Preprocessed"))
ap.add_argument("--ids", default=os.path.join(os.environ.get("UCSF_WORK", "ft_ablation_ucsf"), "ids.json"),
                help="patient order (written by ucsf_build_cache.py)")
ap.add_argument("--out", default=os.environ.get("UCSF_STATS", "ucsf_stats_15.csv"))
ap.add_argument("--ckpt", default=None, help="default: ab_config.BASE_CKPT (as for EGD/UTSW)")
ap.add_argument("--utsw-dir", default="")
ap.add_argument("--utsw-stats", default="")
ap.add_argument("--egd-stats", default="",
                help="only read to compare its column set with UTSW/UCSF")
ap.add_argument("--n-verify", type=int, default=3)
ap.add_argument("--tol", type=float, default=0.05,
                help="largest accepted difference in the UTSW check, in units of each "
                     "statistic's spread over the stored UTSW rows")
ap.add_argument("--skip-verify", action="store_true")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--limit", type=int, default=0, help="trial run on the first N patients")
args = ap.parse_args()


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


def patient_rows(model, batch):
    """15 rows of one patient, exactly as in handcrafted_15_utsw.py."""
    xv = batch["x"][0].numpy()
    x = batch["x"].to(device)
    rows = []
    for cb in ALL_COMBOS:
        key = "".join(str(c) for c in cb)
        dlt = torch.tensor([cb], dtype=torch.float32, device=device)
        xm = [x[:, m:m + 1] * dlt[:, m].view(1, 1, 1, 1, 1) for m in range(N_MOD)]
        out = model.extract_taps(xm, dlt, want_seg=True)
        mask = out["seg"][0, 0].cpu().numpy() >= 0.5
        et = out["seg"][0, 2].cpu().numpy() >= 0.5
        r = {"pid": batch["pid"][0], "combo": key}
        r.update(region_stats(xv, mask, et, {m for m in range(N_MOD) if cb[m]}))
        rows.append(r)
        del out, xm
    del x
    return rows


def run(model, ids, data_dir, on_patient):
    ld = DataLoader(EGDVolumes(ids, data_dir=data_dir), batch_size=1, shuffle=False,
                    num_workers=args.workers, collate_fn=vol_collate)
    with torch.no_grad():
        for i, batch in enumerate(ld):
            assert batch["pid"][0] == ids[i], f"order drift at {i}: {batch['pid'][0]} != {ids[i]}"
            on_patient(i, patient_rows(model, batch))
            if (i + 1) % 25 == 0:
                free()


def read_stats(p):
    d = pd.read_csv(p, dtype={"pid": str, "combo": str})
    d["combo"] = d["combo"].astype(str).str.zfill(4)
    return d


def stat_cols(d):
    return [c for c in d.columns if c not in ("pid", "combo")]


def write_atomic(df, p):
    tmp = p + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


# ---------------------------------------------------------------- setup
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
ids = [str(p) for p in json.load(open(args.ids))]
if args.limit:
    ids = ids[:args.limit]
ckpt = args.ckpt or C.BASE_CKPT
print(f"{VERSION}: {len(ids)} UCSF patients; backbone {ckpt}; device {device}")
ref_u = read_stats(args.utsw_stats) if os.path.exists(args.utsw_stats) else None
if ref_u is not None:
    cols_u = stat_cols(ref_u)
    print(f"  UTSW stats {os.path.basename(args.utsw_stats)}: {len(cols_u)} columns")
    if os.path.exists(args.egd_stats or ""):
        cols_e = stat_cols(read_stats(args.egd_stats))
        only_e, only_u = [c for c in cols_e if c not in cols_u], [c for c in cols_u if c not in cols_e]
        print(f"  EGD stats  {os.path.basename(args.egd_stats)}: {len(cols_e)} columns"
              + (f"; only in EGD: {only_e}" if only_e else "") + (f"; only in UTSW: {only_u}" if only_u else ""))
        if only_e or only_u:
            print("  [!] the two training files differ in their columns. head_arms_study treats a column "
                  "missing for one site as NaN for that site; check that none of them is a label or "
                  "clinical variable.")
else:
    print(f"  [!] {args.utsw_stats} not found: no column / value check against the training stats")

model = load_backbone(ckpt)

# ---------------------------------------------------------------- 1. verify on UTSW
if not args.skip_verify:
    if ref_u is None:
        raise SystemExit("STOP: --utsw-stats is needed for the check (or --skip-verify)")
    have = {f[:-4] for f in os.listdir(os.path.join(args.utsw_dir, "cases")) if f.endswith(".npz")}
    vids = [p for p in dict.fromkeys(ref_u.pid) if p in have][:args.n_verify]
    if len(vids) < args.n_verify:
        raise SystemExit(f"STOP: only {len(vids)} UTSW patients of {args.utsw_stats} found in "
                         f"{args.utsw_dir}/cases")
    new = []
    t0 = time.time()
    run(model, vids, args.utsw_dir, lambda i, r: new.extend(r))
    new = pd.DataFrame(new)
    cols_n = stat_cols(new)
    if cols_n != cols_u:
        raise SystemExit(f"STOP: this extractor writes {cols_n}\n      the UTSW file has {cols_u}")
    m = ref_u.merge(new, on=["pid", "combo"], suffixes=("_ref", "_new"))
    worst, report = 0.0, []
    for c in cols_u:
        a, b = m[f"{c}_ref"].astype(float).values, m[f"{c}_new"].astype(float).values
        nan_mis = int((np.isnan(a) != np.isnan(b)).sum())
        ok = ~np.isnan(a) & ~np.isnan(b)
        spread = float(np.nanstd(ref_u[c].astype(float).values)) or 1.0
        d = float(np.abs(a[ok] - b[ok]).max() / spread) if ok.any() else 0.0
        worst = max(worst, d + (1.0 if nan_mis else 0.0))
        report.append((c, d, nan_mis))
    report.sort(key=lambda r: -r[1])
    print(f"  [verify] {len(vids)} UTSW patients x 15 subsets recomputed in {(time.time() - t0) / 60:.1f} min; "
          f"largest differences (in units of each statistic's spread):")
    for c, d, nm in report[:6]:
        print(f"      {c:<22} {d:.2e}" + (f"   NaN pattern differs in {nm} rows" if nm else ""))
    if worst > args.tol:
        raise SystemExit(f"\n  STOP: recomputing UTSW does not reproduce utsw_stats_15.csv (worst {worst:.2e} > "
                         f"{args.tol}). Different checkpoint, different UTSW preprocessing, or a different "
                         f"model code. Fix that first.")
    print("  [verify] OK - this extractor and checkpoint reproduce the UTSW training stats")

# ---------------------------------------------------------------- 2. UCSF
rows, done = [], set()
if os.path.exists(args.out):
    old = read_stats(args.out)
    cnt = old.groupby("pid").size()
    done = set(cnt[cnt == len(ALL_COMBOS)].index)
    rows = old[old.pid.isin(done)].to_dict("records")
    print(f"  resuming: {len(done)} patients complete in {args.out}")
todo = [p for p in ids if p not in done]
print(f"  UCSF patients to process: {len(todo)}")
t0 = time.time()


def keep(i, r):
    rows.extend(r)
    if (i + 1) % 10 == 0 or i + 1 == len(todo):
        write_atomic(pd.DataFrame(rows), args.out)
        el = time.time() - t0
        print(f"    [{i + 1}/{len(todo)}] {el / 60:.1f} min, ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
              flush=True)


if todo:
    run(model, todo, args.ucsf_dir, keep)
out = pd.DataFrame(rows)
order = {p: i for i, p in enumerate(ids)}
out = out[out.pid.isin(order)]
out = out.assign(_o=out.pid.map(order)).sort_values(["_o", "combo"]).drop(columns="_o")
if ref_u is not None:
    out = out[["pid", "combo"] + cols_u]
write_atomic(out, args.out)
n_pat = out.pid.nunique()
print(f"\n  {n_pat} patients x {len(ALL_COMBOS)} subsets = {len(out)} rows -> {args.out}")
if n_pat != len(ids):
    print(f"  [!] {len(ids) - n_pat} patients missing")
if ref_u is not None:
    a4 = out[out.combo == "1111"]
    u4 = ref_u[ref_u.combo == "1111"]
    print("  ALL4 means, UCSF vs UTSW (a quick look at the shift; head_arms_study writes stats_shift.csv):")
    for c in ("mask_vox", "et_frac", "FLAIR_mean", "T1ce_mean", "T1_mean", "T2_mean", "ratio_T1ce_T2"):
        if c in a4:
            print(f"      {c:<16} UCSF {a4[c].mean():>10.3f}   UTSW {u4[c].mean():>10.3f}")
del model
free()
