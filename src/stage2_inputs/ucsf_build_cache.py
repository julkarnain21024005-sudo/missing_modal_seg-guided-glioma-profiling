"""Frozen-backbone feature cache for UCSF-PDGM (external test cohort).

    python ucsf_build_cache.py                    # verify on UTSW, then build
    python ucsf_build_cache.py --skip-verify      # build only

Uses YOUR build_cache() from ab_common with the zero-shot backbone
(C.BASE_CKPT) — the same path that produced the EGD and UTSW f000_r0 caches —
so the UCSF features are computed exactly like the training cohorts'.

VERIFY (default, ~1 min): before touching UCSF, the first --n-verify UTSW
patients are re-cached into a scratch folder with this same code path and
compared with your existing UTSW cache. If they don't match (relative
difference > --tol), the script stops: the UCSF cache would not be
comparable with the one the heads were trained on.

Output
  ./ft_ablation_ucsf/caches/f000_r0/{f_en,seg_feat,seg_pred}.npy + meta.json
  ./ft_ablation_ucsf/ids.json        patient order of the cache (= labels.csv
                                     order, sorted); run_external_ucsf.py
                                     reads it
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import ab_config as C
from ab_common import build_cache, load_cache, free
from mmtseg_multitask_heads import load_backbone

ap = argparse.ArgumentParser()
ap.add_argument("--ucsf-dir", default=os.environ.get("UCSF_PRE", "UCSF_MMTSeg_Preprocessed"),
                help="output folder of ucsf_pdgm_preprocess.py (cases/ + "
                     "labels.csv)")
ap.add_argument("--out", default=os.environ.get("UCSF_WORK", "ft_ablation_ucsf"))
ap.add_argument("--utsw-dir", default="")
ap.add_argument("--utsw-cache", default="")
ap.add_argument("--utsw-split", default="")
ap.add_argument("--n-verify", type=int, default=3)
ap.add_argument("--tol", type=float, default=2e-3,
                help="max relative difference accepted in the UTSW check "
                     "(caches are fp16)")
ap.add_argument("--skip-verify", action="store_true")
args = ap.parse_args()

cache_dir = os.path.join(args.out, "caches", "f000_r0")
os.makedirs(args.out, exist_ok=True)

# ── patient order ──────────────────────────────────────────────────────────
lab = pd.read_csv(os.path.join(args.ucsf_dir, "labels.csv"),
                  dtype={"patient_id": str})
have = {f[:-4] for f in os.listdir(os.path.join(args.ucsf_dir, "cases"))
        if f.endswith(".npz") and not f.startswith(".")}
ids = sorted(p for p in lab.patient_id if p in have)
missing = sorted(set(lab.patient_id) - have)
if missing:
    print(f"  [warn] {len(missing)} labels.csv rows have no npz: {missing[:5]}")
print(f"  UCSF patients to cache: {len(ids)}")
with open(os.path.join(args.out, "ids.json"), "w") as f:
    json.dump(ids, f)

model = load_backbone(C.BASE_CKPT)
data_dir_orig = C.DATA_DIR

# ── 1. reproduce a few UTSW rows of the existing cache ─────────────────────
if not args.skip_verify:
    with open(args.utsw_split) as f:
        ids_u = json.load(f)["cls_ids"]
    ref = load_cache(args.utsw_cache, ids_u)
    tmp = os.path.join(args.out, "_verify_utsw")
    shutil.rmtree(tmp, ignore_errors=True)
    C.DATA_DIR = args.utsw_dir          # build_cache reads C.DATA_DIR
    try:
        build_cache(model, ids_u[:args.n_verify], tmp, res=C.CACHE_RES)
    finally:
        C.DATA_DIR = data_dir_orig
    new = load_cache(tmp)
    worst = 0.0
    for k in ("f_en", "seg_feat", "seg_pred"):
        a = np.asarray(ref[k][:args.n_verify], dtype=np.float32)
        b = np.asarray(new[k], dtype=np.float32)
        rel = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-6))
        worst = max(worst, rel)
        print(f"  [verify] {k:<9} max relative diff vs existing UTSW cache: "
              f"{rel:.2e}")
    del new
    shutil.rmtree(tmp, ignore_errors=True)
    if worst > args.tol:
        raise SystemExit(
            f"\n  STOP: re-caching UTSW does not reproduce your UTSW cache "
            f"(worst {worst:.2e} > {args.tol:.0e}).\n  Wrong --utsw-dir "
            f"(different preprocessing version), different backbone "
            f"checkpoint, or CACHE_AMP changed since the UTSW cache was "
            f"built. Fix that first — a UCSF cache built now would not "
            f"match the features the heads were trained on.")
    print(f"  [verify] OK — this code path reproduces the UTSW cache")

# ── 2. UCSF cache ──────────────────────────────────────────────────────────
C.DATA_DIR = args.ucsf_dir
try:
    build_cache(model, ids, cache_dir, res=C.CACHE_RES)
finally:
    C.DATA_DIR = data_dir_orig
del model
free()

cc = load_cache(cache_dir, ids)
for k, v in cc.items():
    finite = bool(np.isfinite(np.asarray(v[:min(5, len(ids))],
                                         dtype=np.float32)).all())
    print(f"  {k:<9} shape={tuple(v.shape)}  finite(first 5)={finite}")
print(f"\n  cache -> {cache_dir}\n  ids   -> {args.out}/ids.json"
      f"\n  next  : python run_external_ucsf.py")
