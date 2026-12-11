"""
egd_region_stats.py 1.0 - EGD per-subset statistics with the SAME extractor as UTSW and UCSF-PDGM:
whole tumor (WT), enhancing tumor (ET) and the non-enhancing region (WT minus ET) of the backbone's
own predicted segmentation, 31 columns, recomputed at every one of the 15 sequence subsets.
Statistics of a sequence that is absent from the subset are NaN.

Why: the stacker reads the same 31 statistics for every cohort. They depend only on the predicted
masks, never on reference masks.

region_stats() and patient_rows() below are copied verbatim from handcrafted_15_ucsf.py (which copied
them from handcrafted_15_utsw.py). If handcrafted_15_ucsf.py is in the working folder, the script
checks that its two functions are character-for-character the same as the copies here.

Checks (each stops the script unless noted)
  * the backbone is not a no-MFD checkpoint and loads from epoch 1000 (printed)
  * --verify-utsw N (default 3): N UTSW patients are recomputed and compared with --utsw-stats, the file
    the stacker was trained on: same columns, every statistic within --tol x its spread. This proves the
    extractor and backbone are the ones behind the UTSW (and UCSF) statistics.
  * the output: one row per patient and subset for every EGD classification patient, 31 statistic
    columns equal to the UTSW file's, and no value for any absent sequence
  * --old handcrafted_pred_15.csv (optional): same patient set, and agreement of the present-sequence
    whole-tumor statistics with the old extractor (reported, not a stop)
  * --compare egd_stats_15.csv (optional): an earlier 31-column EGD file; reports the largest difference

    python egd_region_stats.py --ckpt <latest.pt> --out egd_stats_15.csv \\
        --utsw-dir <UTSW_MMTSeg_Preprocessed> --utsw-stats <utsw_stats_15.csv> \\
        [--old <handcrafted_pred_15.csv>] [--compare <earlier egd_stats_15.csv>]

EGD patients: the classification cohort of ab_common.build_split() (284), read from ab_config.DATA_DIR
(or --egd-dir). Resumable: patients complete (15 rows) in --out or <out>.partial.csv are kept; progress is written every
10 patients to <out>.partial.csv, and --out only at the end, after the checks.
About 45 min on a T4.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import ab_config as C
from ab_common import build_split, free
from mmtseg_multitask_heads import (load_backbone, EGDVolumes, vol_collate,
                                    ALL_COMBOS, N_MOD, MODALITY_NAMES, device)

VERSION = "egd_region_stats 1.0"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt", default=None, help="the reported backbone (default ab_config.BASE_CKPT)")
ap.add_argument("--egd-dir", default=None, help="EGD preprocessed folder (default ab_config.DATA_DIR)")
ap.add_argument("--ids", default=None, help="json list of EGD ids (default: build_split()['cls_ids'])")
ap.add_argument("--out", default="egd_stats_15.csv")
ap.add_argument("--utsw-dir", default="", help="UTSW preprocessed folder, for --verify-utsw")
ap.add_argument("--utsw-stats", default="", help="utsw_stats_15.csv the stacker was trained on")
ap.add_argument("--verify-utsw", type=int, default=3, help="UTSW patients recomputed first (0 = skip)")
ap.add_argument("--tol", type=float, default=0.05, help="largest allowed difference, in units of spread")
ap.add_argument("--old", default="", help="handcrafted_pred_15.csv (the 18-column EGD file), optional")
ap.add_argument("--compare", default="", help="an earlier 31-column EGD file, optional")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--limit", type=int, default=0, help="trial run on the first N patients")
args = ap.parse_args()


# ── verbatim from handcrafted_15_ucsf.py ──────────────────────────────────────────────────────────────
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
# ── end of the verbatim part ──────────────────────────────────────────────────────────────────────────


def function_text(src, name):
    m = re.search(rf"^def {name}\(.*?(?=^\S)", src, re.S | re.M)
    return m.group(0).rstrip() if m else None


def same_as_ucsf_script():
    fp = "handcrafted_15_ucsf.py"
    if not os.path.exists(fp):
        print("  [note] handcrafted_15_ucsf.py not in the working folder: the identity check of the copied "
              "functions is skipped")
        return
    theirs, mine = open(fp).read(), open(os.path.abspath(__file__)).read()
    for fn in ("region_stats", "patient_rows"):
        a, b = function_text(theirs, fn), function_text(mine, fn)
        if a is None or a != b:
            sys.exit(f"STOP: {fn}() differs from the one in handcrafted_15_ucsf.py")
    print("  region_stats() and patient_rows() are identical to handcrafted_15_ucsf.py")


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


def compare(a, b, cols, label):
    """Largest |difference| per column in units of the column's spread in a; NaN pattern mismatches."""
    m = a.merge(b, on=["pid", "combo"], suffixes=("_a", "_b"))
    rep = []
    for c in cols:
        if f"{c}_a" not in m or f"{c}_b" not in m:
            continue
        x, y = m[f"{c}_a"].astype(float).values, m[f"{c}_b"].astype(float).values
        ok = ~np.isnan(x) & ~np.isnan(y)
        col = a[c].astype(float).values
        spread = max(float(np.nanstd(col)), 1e-6 * float(np.nanmax(np.abs(col))) if np.isfinite(col).any() else 0.0,
                     1e-12)
        d = float(np.abs(x[ok] - y[ok]).max() / spread) if ok.any() else 0.0
        rep.append((c, d, int((np.isnan(x) != np.isnan(y)).sum())))
    rep.sort(key=lambda r: -r[1])
    print(f"  {label}: {len(m)} common rows; largest differences (units of spread):")
    for c, d, nm in rep[:6]:
        print(f"      {c:<20} {d:.2e}" + (f"   NaN pattern differs in {nm} rows" if nm else ""))
    return max([r[1] + (1.0 if r[2] else 0.0) for r in rep] or [0.0])


# ── setup ─────────────────────────────────────────────────────────────────────────────────────────────
ckpt = args.ckpt or C.BASE_CKPT
egd_dir = args.egd_dir or C.DATA_DIR
print(f"{VERSION}: backbone {ckpt}; EGD {egd_dir}; device {device}")
if "no_mfd" in ckpt.lower() or "nomfd" in ckpt.lower():
    sys.exit("STOP: this looks like the no-MFD ablation backbone; the reported model uses latest.pt (with L_MFD)")
same_as_ucsf_script()
ids = [str(p) for p in (json.load(open(args.ids)) if args.ids else build_split()["cls_ids"])]
if args.limit:
    ids = ids[:args.limit]
print(f"  EGD patients: {len(ids)}")
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
model = load_backbone(ckpt)

# ── 1. the extractor and backbone reproduce the UTSW statistics the stacker was trained on ────────────
cols_ref = None
if args.utsw_stats and os.path.exists(args.utsw_stats):
    ref_u = read_stats(args.utsw_stats)
    cols_ref = stat_cols(ref_u)
    if args.verify_utsw > 0:
        have = {f[:-4] for f in os.listdir(os.path.join(args.utsw_dir, "cases")) if f.endswith(".npz")}
        vids = [p for p in dict.fromkeys(ref_u.pid) if p in have][:args.verify_utsw]
        if len(vids) < args.verify_utsw:
            sys.exit(f"STOP: only {len(vids)} UTSW patients of {args.utsw_stats} in {args.utsw_dir}/cases")
        new = []
        run(model, vids, args.utsw_dir, lambda i, r: new.extend(r))
        new = pd.DataFrame(new)
        if stat_cols(new) != cols_ref:
            sys.exit(f"STOP: this extractor writes {stat_cols(new)}\n      the UTSW file has {cols_ref}")
        worst = compare(ref_u[ref_u.pid.isin(vids)], new, cols_ref, f"verify on {len(vids)} UTSW patients")
        if worst > args.tol:
            sys.exit(f"STOP: recomputing UTSW does not reproduce {args.utsw_stats} (worst {worst:.2e} > {args.tol}): "
                     f"another backbone or another preprocessing")
        print("  [verify] OK: the extractor and backbone reproduce the UTSW training statistics")
elif args.verify_utsw > 0:
    print("  [!] no --utsw-stats: the UTSW check is skipped (strongly recommended)")

# ── 2. EGD ────────────────────────────────────────────────────────────────────────────────────────────
# progress goes to <out>.partial.csv; <out> itself is written only once every patient is done and checked, so an
# interrupted run never leaves a file that looks complete
PARTIAL = args.out + ".partial.csv"
rows, done = [], set()
for fp_ in (args.out, PARTIAL):
    if os.path.exists(fp_) and not done:
        old_out = read_stats(fp_)
        cnt = old_out.groupby("pid").size()
        done = set(cnt[cnt == len(ALL_COMBOS)].index) & set(ids)
        rows = old_out[old_out.pid.isin(done)].to_dict("records")
        print(f"  resuming: {len(done)} patients complete in {fp_}")
todo = [p for p in ids if p not in done]
print(f"  EGD patients to process: {len(todo)}")
t0 = time.time()


def keep(i, r):
    rows.extend(r)
    if (i + 1) % 10 == 0 or i + 1 == len(todo):
        write_atomic(pd.DataFrame(rows), PARTIAL)        # only complete patients are ever written
        el = time.time() - t0
        print(f"    [{i + 1}/{len(todo)}] {el / 60:.1f} min, ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min",
              flush=True)


if todo:
    run(model, todo, egd_dir, keep)
out = pd.DataFrame(rows)
order = {p: i for i, p in enumerate(ids)}
out = out[out.pid.isin(order)]
out = out.assign(_o=out.pid.map(order)).sort_values(["_o", "combo"]).drop(columns="_o")
if cols_ref is not None:
    if sorted(stat_cols(out)) != sorted(cols_ref):
        sys.exit(f"STOP: EGD columns {stat_cols(out)} differ from the UTSW columns {cols_ref}")
    out = out[["pid", "combo"] + cols_ref]

# ── 3. checks of the output ───────────────────────────────────────────────────────────────────────────
n_pat = out.pid.nunique()
per = out.groupby("pid").size()
if n_pat != len(ids) or (per != len(ALL_COMBOS)).any():
    sys.exit(f"STOP: {len(ids) - n_pat} patients missing or incomplete (progress kept in {PARTIAL})")
bad = 0
for m, s in enumerate(MODALITY_NAMES):
    cols = [c for c in stat_cols(out) if c.startswith(s + "_")]
    absent = out.combo.str[m] == "0"
    bad += int(out.loc[absent, cols].notna().any(axis=1).sum())
if bad:
    sys.exit(f"STOP: {bad} rows hold values for an absent sequence")
write_atomic(out, args.out)
if os.path.exists(PARTIAL):
    os.remove(PARTIAL)
print(f"\n  {n_pat} EGD patients x {len(ALL_COMBOS)} subsets = {len(out)} rows, {len(stat_cols(out))} statistics "
      f"-> {args.out}")
print("  absent sequences: NaN in every row (leak-free, as Variant B)")
a4 = out[out.combo == "1111"]
print(f"  ALL4: enhancing tumor predicted in {100 * a4.et_present.mean():.0f}% of EGD patients; "
      f"median ET fraction {a4.et_frac.median():.3f}; median WT volume {int(a4.mask_vox.median())} voxels")

if args.old and os.path.exists(args.old):
    old = read_stats(args.old)
    s_old, s_new = set(old.pid), set(out.pid)
    print(f"  --old: {len(s_old)} patients; same set as this file: {s_old == s_new}"
          + ("" if s_old == s_new else f" (only old {len(s_old - s_new)}, only new {len(s_new - s_old)})"))
    shared = [c for c in stat_cols(old) if c in stat_cols(out)]
    # the old file holds values for absent sequences: compare present-sequence values only
    o = old.copy()
    for m, s in enumerate(MODALITY_NAMES):
        cols = [c for c in shared if c.startswith(s + "_") or
                (c.startswith("ratio_") and s in c.split("_")[1:])]
        o.loc[o.combo.str[m] == "0", cols] = np.nan
    compare(o, out, shared, "report only: present-sequence whole-tumor statistics vs the old EGD extractor")
if args.compare and os.path.exists(args.compare):
    compare(read_stats(args.compare), out, stat_cols(out), f"vs {os.path.basename(args.compare)}")
print(f"  done in {(time.time() - t0) / 60:.1f} min")
