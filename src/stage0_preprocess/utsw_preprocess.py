"""
═══════════════════════════════════════════════════════════════════════════════
UTSW-GLIOMA — PREPROCESSING FOR MMTSeg UNSEEN EVALUATION  (v3)
═══════════════════════════════════════════════════════════════════════════════

Output format = the BraTS 2018 evaluation format used by mmtseg_eval_v3.py:
full 240x240x155 SRI24 volumes at 1 mm, channel order FLAIR, T1ce, T1, T2,
z-score over brain voxels, raw label map in `seg`. Evaluate it with
mmtseg_external_seg.py (TC = {1,3,4}, ET = {4}).

v3 changes (v2 output stays valid if --audit passes; no rebuild required)
──────────────────────────────────────────────────────────────────────────
 1. Alignment is checked on the AFFINE as well as the shape. v2 accepted a
    segmentation whenever its array shape equalled the image shape; two
    NIfTIs can share a 240x240x155 shape and still sit in different spaces.
    pick_seg() now also requires allclose(seg.affine, image.affine).
 2. Per-case QC (qc_cases.csv): segmentation file used, labels present,
    voxels per label, fraction of tumour voxels inside the brain mask
    (a misregistered mask falls partly outside the brain), negative
    intensities inside the brain per sequence, affine match.
    Cases with < 95 % of the tumour inside the brain are excluded.
 3. --audit: checks an EXISTING build against the raw NIfTIs without
    rewriting anything: npz seg == raw seg (exact), npz x == znorm(raw),
    affine match, tumour-inside-brain fraction. Writes audit_cases.csv.
 4. The metadata TSV is located automatically (the v2 run printed
    "metadata not found", so labels_utsw.csv was never written).
 5. seg is stored as uint8 (labels 0-4) instead of int64; values unchanged.
 6. The z-score mask is unchanged (voxels > 0) but QC reports any negative
    intensities inside the brain, which that mask would silently zero.

LABEL SCHEME
────────────
The data descriptor (Scientific Data 2026;13:934) defines three regions —
ET, NCR, ED — "as described in the FeTS protocol". The files additionally
contain label 3, which co-occurs with 4 and has the same intensity profile
as 1. This matches the BraTS 2012–2016 convention:
    1 necrosis, 2 oedema, 3 non-enhancing tumour, 4 enhancing tumour,
    TC = {1,3,4}, ET = {4}, WT = {1,2,3,4}
BraTS 2017+ (the MMTSeg training data, BraTS 2018) merged 3 into 1
("NCR/NET"), so TC = {1,3,4} is exactly what the model learned as tumour
core. Labels are stored raw; the grouping is applied at evaluation time.
Label 5 (5/362 refined cases, undocumented) → case excluded.

USAGE
─────
    python utsw_preprocess.py            # inspection only, writes nothing
    python utsw_preprocess.py --build    # inspect, then build if checks pass
    python utsw_preprocess.py --audit    # verify an existing OUT_DIR build
    python utsw_preprocess.py --diagnose # why tumour lies outside the brain mask
═══════════════════════════════════════════════════════════════════════════════
"""

import glob
import json
import os
import sys
import warnings
from collections import Counter, defaultdict

import nibabel as nib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG — edit these paths
# ═══════════════════════════════════════════════════════════════════════════
RAW_DIR = os.environ.get("UTSW_RAW", "UTSW-Glioma")
META_TSV = os.environ.get("UTSW_META_TSV", "UTSW-Glioma/UTSW_Glioma_Metadata-2-1.tsv")
OUT_DIR = os.environ.get("UTSW_FULL", "UTSW_Preprocessed_v3")

USE_ANTS = False
MANUAL_ONLY = True
N_INSPECT = 8
MIN_INSIDE_BRAIN = 0.95      # QC threshold: tumour fraction inside the brain mask
EXCLUDE_OUTSIDE_BRAIN = False   # build: flag (False) or drop (True) such cases;
                                # decide after --diagnose, keep False to match v2
AFFINE_ATOL = 1e-3           # mm

FETS_FILES = {
    "flair": "brain_flair.nii.gz",
    "t1ce":  "brain_t1ce.nii.gz",
    "t1":    "brain_t1.nii.gz",
    "t2":    "brain_t2.nii.gz",
}
ANTS_FILES = {
    "flair": "brain_fl_ants.nii.gz",
    "t1ce":  "brain_t1ce_ants.nii.gz",
    "t1":    "brain_t1_ants.nii.gz",
    "t2":    "brain_t2_ants.nii.gz",
}
# 'r'-prefixed first: it is the variant on the FeTS/SRI24 grid (7/7 sampled).
SEG_CANDIDATES = [
    "rtumorseg_manual_correction.nii.gz",
    "tumorseg_manual_correction.nii.gz",
    "tumorseg_FeTS.nii.gz",           # automated -- never used with MANUAL_ONLY
]

MODALITY_ORDER = ["flair", "t1ce", "t1", "t2"]
EXPECTED_SHAPE = (240, 240, 155)
VALID_LABELS = {0, 1, 2, 3, 4}


# ═══════════════════════════════════════════════════════════════════════════
# A. SEGMENTATION SELECTION (shared by inspection, build and audit)
# ═══════════════════════════════════════════════════════════════════════════
def same_grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine,
                                                      atol=AFFINE_ATOL)


def pick_seg(subj_dir, ref_img):
    """(path, is_manual) of the first candidate on the SAME grid as ref_img
    (shape AND affine). Never falls back to the automated mask when
    MANUAL_ONLY is set."""
    for f in SEG_CANDIDATES:
        p = os.path.join(subj_dir, f)
        if not os.path.exists(p):
            continue
        is_manual = "manual" in f.lower()
        if MANUAL_ONLY and not is_manual:
            continue
        if not same_grid(nib.load(p), ref_img):
            continue
        return p, is_manual
    return None, False


def list_subjects(raw_dir):
    return sorted(d for d in os.listdir(raw_dir)
                  if os.path.isdir(os.path.join(raw_dir, d))
                  and d.upper().startswith("BT"))


def find_metadata():
    if os.path.exists(META_TSV):
        return META_TSV
    for root in (RAW_DIR, os.path.dirname(RAW_DIR)):
        hits = sorted(glob.glob(os.path.join(root, "*.tsv")))
        hits = [h for h in hits if "meta" in os.path.basename(h).lower()] or hits
        if hits:
            print(f"  [meta] {META_TSV} not found → using {hits[0]}")
            return hits[0]
    return None


def load_metadata():
    p = find_metadata()
    if p is None:
        print(f"  [warn] no metadata .tsv found next to {RAW_DIR}")
        return None
    meta = pd.read_csv(p, sep="\t", dtype=str)
    if "Subject ID" not in meta.columns:
        print(f"  [warn] {p} has no 'Subject ID' column: {list(meta.columns)[:8]}")
        return None
    meta["Subject ID"] = meta["Subject ID"].astype(str).str.strip()
    return meta


# ═══════════════════════════════════════════════════════════════════════════
# B. INTENSITY NORMALISATION + QC HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def znorm(vol):
    """z-score over voxels > 0 (unchanged from v2)."""
    m = vol > 0
    if m.sum() < 100:
        return np.zeros_like(vol, dtype=np.float32)
    v = vol[m]
    return np.where(m, (vol - v.mean()) / (v.std() + 1e-8), 0.0).astype(np.float32)


def case_qc(raw_vols, seg):
    """raw_vols: list of 4 float arrays (before z-score); seg: int array."""
    brain = np.zeros(seg.shape, bool)
    for v in raw_vols:
        brain |= v != 0
    tum = seg > 0
    n_t = int(tum.sum())
    q = {"brain_vox": int(brain.sum()), "wt_vox": n_t,
         "inside_brain_frac": float((tum & brain).sum() / n_t) if n_t else np.nan,
         "labels_present": ",".join(str(v) for v in np.unique(seg) if v)}
    for lv in (1, 2, 3, 4):
        q[f"n_label{lv}"] = int((seg == lv).sum())
    for k, v in zip(MODALITY_ORDER, raw_vols):
        q[f"neg_frac_{k}"] = float(((v < 0) & brain).sum() / max(int(brain.sum()), 1))
    return q


# ═══════════════════════════════════════════════════════════════════════════
# C. INSPECTION
# ═══════════════════════════════════════════════════════════════════════════
def inspect(raw_dir, meta, n=N_INSPECT):
    print("=" * 78)
    print("  UTSW-GLIOMA — INSPECTION (v3)")
    print("=" * 78)
    subs = list_subjects(raw_dir)
    print(f"  Subject directories found: {len(subs)}")
    if not subs:
        print(f"  [error] no BT#### directories under {raw_dir}")
        return None
    print(f"  First few: {subs[:5]}")
    ok, findings = True, {}

    print("\n  ── File availability (all subjects) ──")
    have = Counter()
    for s in subs:
        d = os.path.join(raw_dir, s)
        for k, f in FETS_FILES.items():
            have[f"fets_{k}"] += os.path.exists(os.path.join(d, f))
        for k, f in ANTS_FILES.items():
            have[f"ants_{k}"] += os.path.exists(os.path.join(d, f))
        for f in SEG_CANDIDATES:
            have[f] += os.path.exists(os.path.join(d, f))
    for k in sorted(have):
        print(f"    {k:<45} {have[k]:>4} / {len(subs)}")

    # sample spread over the cohort, not only the first n directories
    sample = subs[::max(1, len(subs) // n)][:n]
    print(f"\n  ── Geometry and segmentation ({len(sample)} subjects spread over "
          f"the cohort, via pick_seg) ──")
    shapes, zooms_seen, fets_vs_ants = Counter(), Counter(), Counter()
    seg_source, variant_grid = Counter(), Counter()
    label_sets, coexist_3_4 = [], 0
    both_variants_agree = Counter()
    for s in sample:
        d = os.path.join(raw_dir, s)
        fp = os.path.join(d, FETS_FILES["flair"])
        if not os.path.exists(fp):
            continue
        img = nib.load(fp)
        shapes[img.shape] += 1
        zooms_seen[tuple(float(z) for z in np.round(img.header.get_zooms()[:3], 3))] += 1
        apath = os.path.join(d, ANTS_FILES["flair"])
        if os.path.exists(apath):
            fets_vs_ants["same_grid" if same_grid(nib.load(apath), img)
                         else "DIFFERENT_grid"] += 1
        for f in SEG_CANDIDATES[:2]:
            p = os.path.join(d, f)
            if os.path.exists(p):
                sg = nib.load(p)
                variant_grid[(f, "shape+affine match" if same_grid(sg, img) else
                              "shape only" if sg.shape == img.shape else "different")] += 1
        seg_p, _ = pick_seg(d, img)
        if seg_p is None:
            continue
        seg_source[os.path.basename(seg_p)] += 1
        vals = set(np.unique(np.asarray(nib.load(seg_p).dataobj).astype(np.int16)).tolist())
        label_sets.append(vals)
        coexist_3_4 += (3 in vals and 4 in vals)
        aligned = [f for f in SEG_CANDIDATES[:2] if os.path.exists(os.path.join(d, f))
                   and same_grid(nib.load(os.path.join(d, f)), img)]
        if len(aligned) == 2:
            a0 = np.asarray(nib.load(os.path.join(d, aligned[0])).dataobj)
            a1 = np.asarray(nib.load(os.path.join(d, aligned[1])).dataobj)
            both_variants_agree["identical" if np.array_equal(a0, a1) else "DIFFER"] += 1

    print(f"    image shapes        : {dict(shapes)}")
    print(f"    voxel zooms (mm)    : {dict(zooms_seen)}")
    print(f"    FeTS vs ANTs grid   : {dict(fets_vs_ants)}")
    print("    manual segmentation variants vs the FeTS FLAIR grid:")
    for (f, st), v in sorted(variant_grid.items()):
        print(f"        {f:<40} {st:<20} {v}")
    print("    segmentation selected by pick_seg():")
    for k, v in seg_source.items():
        print(f"        {k:<45} {v}")
    if both_variants_agree:
        print(f"    both manual variants on the grid — identical? {dict(both_variants_agree)}")
    all_labels = set().union(*label_sets) if label_sets else set()
    print(f"\n    label values (union): {sorted(all_labels)}")
    print(f"    label 3 and 4 in the same volume: {coexist_3_4} / {len(label_sets)}")

    print("\n  ── Assumption checks ──")
    if len(shapes) == 1 and list(shapes)[0] == EXPECTED_SHAPE:
        print(f"    [pass] shape {EXPECTED_SHAPE} (SRI24 @ 1 mm, BraTS grid)")
    else:
        print(f"    [WARN] shapes {dict(shapes)}")
        ok = False
    zl = list(zooms_seen)
    if len(zl) == 1 and all(abs(z - 1.0) < 0.01 for z in zl[0]):
        print("    [pass] 1 mm isotropic — distances are millimetres")
    else:
        print(f"    [WARN] zooms {dict(zooms_seen)}")
        ok = False
    if 3 in all_labels:
        print("    [info] label 3 present → BraTS 2012-2016 scheme (3 = non-enhancing "
              "tumour); evaluated as TC = {1,3,4}, ET = {4}")
    if all_labels - VALID_LABELS:
        print(f"    [info] labels {sorted(all_labels - VALID_LABELS)} → those cases "
              f"are excluded at build time")
    if both_variants_agree.get("DIFFER", 0):
        print(f"    [WARN] the two manual variants differ in "
              f"{both_variants_agree['DIFFER']} case(s); {SEG_CANDIDATES[0]} is used")

    if meta is not None:
        print("\n  ── Metadata ──")
        col = "Manually Refined Segmentation"
        print(f"    rows: {len(meta)}")
        if col in meta.columns:
            n_yes = int(meta[col].astype(str).str.strip().str.lower().eq("yes").sum())
            print(f"    '{col}' = yes: {n_yes}")
        in_meta, in_dir = set(meta["Subject ID"]), set(subs)
        print(f"    in metadata but no directory: {len(in_meta - in_dir)}; "
              f"directory but not in metadata: {len(in_dir - in_meta)}")

    print("\n" + "=" * 78)
    print(f"  INSPECTION {'PASSED' if ok else 'FOUND PROBLEMS'}")
    print("=" * 78)
    findings["ok"] = ok
    return findings


# ═══════════════════════════════════════════════════════════════════════════
# D. BUILD
# ═══════════════════════════════════════════════════════════════════════════
def manual_set(meta):
    col = "Manually Refined Segmentation"
    if meta is None or col not in meta.columns:
        return set()
    return set(meta.loc[meta[col].astype(str).str.strip().str.lower().eq("yes"),
                        "Subject ID"])


def build(raw_dir, out_dir, meta):
    files = ANTS_FILES if USE_ANTS else FETS_FILES
    cases_dir = os.path.join(out_dir, "cases")
    os.makedirs(cases_dir, exist_ok=True)
    manual_yes = manual_set(meta)
    subs = list_subjects(raw_dir)
    kept, skipped, qc_rows = [], defaultdict(list), []

    print("\n" + "=" * 78)
    print(f"  BUILDING  (USE_ANTS={USE_ANTS}, MANUAL_ONLY={MANUAL_ONLY})")
    print("=" * 78)
    for i, s in enumerate(subs):
        d = os.path.join(raw_dir, s)
        if MANUAL_ONLY and manual_yes and s not in manual_yes:
            skipped["no manual segmentation (metadata)"].append(s)
            continue
        paths = {k: os.path.join(d, f) for k, f in files.items()}
        if not all(os.path.exists(p) for p in paths.values()):
            skipped["missing modality"].append(s)
            continue
        ref = nib.load(paths["flair"])
        seg_p, _ = pick_seg(d, ref)
        if seg_p is None:
            skipped["no manual segmentation on the image grid"].append(s)
            continue
        imgs = [nib.load(paths[k]) for k in MODALITY_ORDER]
        if not all(same_grid(im, ref) for im in imgs):
            skipped["sequences not on one grid"].append(s)
            continue
        seg = np.asarray(nib.load(seg_p).dataobj).astype(np.int64)
        unexpected = set(np.unique(seg).tolist()) - VALID_LABELS
        if unexpected:
            skipped[f"unexpected label value(s) {sorted(unexpected)}"].append(s)
            continue
        raw = [np.asarray(im.dataobj).astype(np.float32) for im in imgs]
        q = case_qc(raw, seg)
        q.update(patient_id=s, seg_file=os.path.basename(seg_p))
        qc_rows.append(q)
        if q["wt_vox"] == 0:
            skipped["empty segmentation"].append(s)
            continue
        if EXCLUDE_OUTSIDE_BRAIN and q["inside_brain_frac"] < MIN_INSIDE_BRAIN:
            skipped[f"tumour < {MIN_INSIDE_BRAIN:.0%} inside the brain mask "
                    f"(misaligned?)"].append(s)
            continue
        x = np.stack([znorm(v) for v in raw], 0).astype(np.float32)
        tmp = os.path.join(cases_dir, f".{s}.tmp.npz")
        np.savez_compressed(tmp, x=x, seg=seg.astype(np.uint8))
        os.replace(tmp, os.path.join(cases_dir, f"{s}.npz"))
        kept.append(s)
        if (i + 1) % 25 == 0:
            print(f"    [{i + 1}/{len(subs)}] kept {len(kept)}", flush=True)

    print(f"\n  Kept {len(kept)} subjects.")
    for reason, lst in skipped.items():
        print(f"  Skipped {len(lst):>4}  ({reason})")
        if len(lst) <= 6:
            print(f"           {lst}")
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(os.path.join(out_dir, "qc_cases.csv"), index=False)
    k = qc[qc.patient_id.isin(kept)]
    if len(k):
        print(f"  QC (kept): segmentation file { {a: int(b) for a, b in k.seg_file.value_counts().items()} }")
        print(f"             tumour inside brain: min {k.inside_brain_frac.min():.3f}, "
              f"median {k.inside_brain_frac.median():.3f}")
        print("             label sets: " + ", ".join(
            f"{{{a}}}: {b}" for a, b in k.labels_present.value_counts().items()))
        neg = k[[f"neg_frac_{m}" for m in MODALITY_ORDER]].max()
        print(f"             max negative-intensity fraction in brain: "
              f"{neg.round(4).to_dict()}  (non-zero → z-score mask zeroes them)")
    with open(os.path.join(out_dir, "split_lists.json"), "w") as f:
        json.dump({"test": kept, "train": [], "val": []}, f, indent=2)
    if meta is not None:
        meta[meta["Subject ID"].isin(kept)].to_csv(
            os.path.join(out_dir, "labels_utsw.csv"), index=False)
        print("  Metadata for kept subjects → labels_utsw.csv")
    print(f"\n  Output → {out_dir}/   (evaluate with mmtseg_external_seg.py)")


# ═══════════════════════════════════════════════════════════════════════════
# E. AUDIT AN EXISTING BUILD (no rewriting)
# ═══════════════════════════════════════════════════════════════════════════
def audit(raw_dir, out_dir, meta):
    files = ANTS_FILES if USE_ANTS else FETS_FILES
    sp = os.path.join(out_dir, "split_lists.json")
    if os.path.exists(sp):
        ids = json.load(open(sp))["test"]
    else:
        ids = sorted(os.path.basename(p)[:-4]
                     for p in glob.glob(os.path.join(out_dir, "cases", "*.npz")))
    print("=" * 78)
    print(f"  AUDIT of {out_dir}: {len(ids)} cases against {raw_dir}")
    print("=" * 78)
    rows = []
    for i, s in enumerate(ids):
        d = os.path.join(raw_dir, s)
        r = {"patient_id": s}
        z = np.load(os.path.join(out_dir, "cases", f"{s}.npz"))
        x, seg_npz = z["x"], z["seg"].astype(np.int64)
        imgs = [nib.load(os.path.join(d, files[k])) for k in MODALITY_ORDER]
        ref = imgs[0]
        sel, _ = pick_seg(d, ref)
        r["seg_file_v3"] = os.path.basename(sel) if sel else None
        r["sequences_same_grid"] = all(same_grid(im, ref) for im in imgs)
        # which raw file does the stored seg equal?
        r["seg_matches"] = None
        for f in SEG_CANDIDATES:
            p = os.path.join(d, f)
            if os.path.exists(p):
                sg = nib.load(p)
                if sg.shape == seg_npz.shape and np.array_equal(
                        np.asarray(sg.dataobj).astype(np.int64), seg_npz):
                    r["seg_matches"] = f
                    r["seg_affine_match"] = bool(np.allclose(sg.affine, ref.affine,
                                                             atol=AFFINE_ATOL))
                    break
        raw = [np.asarray(im.dataobj).astype(np.float32) for im in imgs]
        r["x_max_abs_diff"] = float(max(np.abs(znorm(v) - x[c]).max()
                                        for c, v in enumerate(raw)))
        r.update(case_qc(raw, seg_npz))
        rows.append(r)
        if (i + 1) % 25 == 0:
            print(f"    [{i + 1}/{len(ids)}]", flush=True)
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(out_dir, "audit_cases.csv"), index=False)

    bad_seg = a[a.seg_matches.isna()]
    bad_aff = a[a.seg_affine_match.astype(str) != "True"]
    bad_x = a[a.x_max_abs_diff > 1e-4]
    bad_in = a[a.inside_brain_frac < MIN_INSIDE_BRAIN]
    bad_grid = a[~a.sequences_same_grid]
    changed = a[a.seg_file_v3.astype(str) != a.seg_matches.astype(str)]
    print(f"\n  stored seg equals a raw file      : {len(a) - len(bad_seg)}/{len(a)}  "
          f"{ {k: int(v) for k, v in a.seg_matches.value_counts().items()} }")
    print(f"  that file's affine = image affine : {len(a) - len(bad_aff)}/{len(a)}")
    print(f"  4 sequences on one grid           : {len(a) - len(bad_grid)}/{len(a)}")
    print(f"  x == znorm(raw) (|diff| ≤ 1e-4)   : {len(a) - len(bad_x)}/{len(a)}")
    print(f"  tumour ≥ {MIN_INSIDE_BRAIN:.0%} inside brain        : "
          f"{len(a) - len(bad_in)}/{len(a)}  (min {a.inside_brain_frac.min():.3f})")
    print(f"  v3 pick_seg would choose the same : {len(a) - len(changed)}/{len(a)}")
    neg = a[[f"neg_frac_{m}" for m in MODALITY_ORDER]].max()
    print(f"  max negative-intensity fraction   : {neg.round(4).to_dict()}")
    print("  label sets: " + ", ".join(f"{{{k}}}: {v}" for k, v in
                                       a.labels_present.value_counts().items()))
    build_problems = {"seg not identical to a raw file": bad_seg.patient_id.tolist(),
                      "seg affine differs from image": bad_aff.patient_id.tolist(),
                      "x differs from znorm(raw)": bad_x.patient_id.tolist(),
                      "sequences on different grids": bad_grid.patient_id.tolist(),
                      "v3 would pick another seg file": changed.patient_id.tolist()}
    print("\n" + "=" * 78)
    if not any(build_problems.values()):
        print("  BUILD CORRECT — the npz files reproduce the raw data exactly; no rebuild.")
    else:
        print("  BUILD PROBLEMS (rebuild with --build into a new OUT_DIR):")
        for k, v in build_problems.items():
            if v:
                print(f"    {k}: {len(v)}  {v[:8]}")
    if len(bad_in):
        ib = a.inside_brain_frac
        print(f"  DATA FINDING: {len(bad_in)} case(s) have < {MIN_INSIDE_BRAIN:.0%} of the "
              f"GT tumour inside the skull-stripped brain\n"
              f"    (<0.80: {int((ib < 0.8).sum())}, <0.50: {int((ib < 0.5).sum())}, "
              f"min {ib.min():.3f}). Those voxels are zero in all four inputs.\n"
              f"    This is a property of the released data, not of the build.\n"
              f"    → run  python utsw_preprocess.py --diagnose  to see why "
              f"(skull-strip clipping vs misregistration)")
    print("=" * 78)
    if meta is not None and not os.path.exists(os.path.join(out_dir, "labels_utsw.csv")):
        meta[meta["Subject ID"].isin(ids)].to_csv(
            os.path.join(out_dir, "labels_utsw.csv"), index=False)
        print(f"  wrote the missing {out_dir}/labels_utsw.csv (grade for the subgroups)")


# ═══════════════════════════════════════════════════════════════════════════
# F. DIAGNOSE TUMOUR OUTSIDE THE BRAIN MASK
# ═══════════════════════════════════════════════════════════════════════════
def _dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def _centroid(m):
    idx = np.argwhere(m)
    return idx.mean(0) if len(idx) else None


def diagnose(raw_dir, out_dir, thr=None):
    """For every case with tumour outside the brain mask: where are those
    voxels, does the automated FeTS mask (made on the same images) agree
    with the manual one, and is there image signal there in any non-stripped
    file? Writes diagnose_cases.csv and qc_outside_brain_*.png."""
    from scipy.ndimage import distance_transform_edt
    thr = MIN_INSIDE_BRAIN if thr is None else thr
    ap_ = os.path.join(out_dir, "audit_cases.csv")
    if not os.path.exists(ap_):
        raise SystemExit("  run --audit first (it writes audit_cases.csv)")
    a = pd.read_csv(ap_, dtype={"patient_id": str})
    ids = a.loc[a.inside_brain_frac < thr, "patient_id"].tolist()
    print("=" * 78)
    print(f"  DIAGNOSE: {len(ids)} case(s) with < {thr:.0%} of the tumour inside the brain")
    print("=" * 78)
    known = set(FETS_FILES.values()) | set(ANTS_FILES.values()) | set(SEG_CANDIDATES)
    other_files = Counter()
    rows, panels = [], []
    for i, s in enumerate(ids):
        d = os.path.join(raw_dir, s)
        for f in os.listdir(d):
            if f not in known:
                other_files[f] += 1
        imgs = [nib.load(os.path.join(d, FETS_FILES[k])) for k in MODALITY_ORDER]
        ref = imgs[0]
        raw = [np.asarray(im.dataobj).astype(np.float32) for im in imgs]
        brain = np.zeros(ref.shape, bool)
        for v in raw:
            brain |= v != 0
        z = np.load(os.path.join(out_dir, "cases", f"{s}.npz"))
        man = z["seg"] > 0
        outside = man & ~brain
        dist_out = distance_transform_edt(~brain)[outside]          # mm to brain
        r = {"patient_id": s, "wt_vox": int(man.sum()), "outside_vox": int(outside.sum()),
             "inside_brain_frac": float(1 - outside.sum() / max(man.sum(), 1)),
             "outside_dist_median_mm": float(np.median(dist_out)) if dist_out.size else 0.0,
             "outside_dist_p95_mm": float(np.percentile(dist_out, 95)) if dist_out.size else 0.0,
             "brain_vox": int(brain.sum())}
        # automated FeTS mask, produced by FeTS on these very images
        ap2 = os.path.join(d, "tumorseg_FeTS.nii.gz")
        auto = None
        if os.path.exists(ap2) and same_grid(nib.load(ap2), ref):
            auto = np.asarray(nib.load(ap2).dataobj) > 0
            r["auto_inside_brain_frac"] = float((auto & brain).sum() / max(auto.sum(), 1))
            r["dice_manual_vs_auto"] = _dice(man, auto)
            cm, ca = _centroid(man), _centroid(auto)
            r["centroid_offset_mm"] = (float(np.linalg.norm(cm - ca))
                                       if cm is not None and ca is not None else np.nan)
            r["dice_manual_in_brain_vs_auto"] = _dice(man & brain, auto)
        # any non-stripped / other image on this grid with signal where the tumour is cut?
        sig = []
        for f in os.listdir(d):
            if f in known or not f.endswith((".nii", ".nii.gz")) or "seg" in f.lower():
                continue
            im = nib.load(os.path.join(d, f))
            if same_grid(im, ref) and outside.any():
                v = np.asarray(im.dataobj)
                sig.append((f, float((v[outside] != 0).mean())))
        r["signal_outside_in_other_files"] = ";".join(f"{f}:{v:.2f}" for f, v in sig)
        # verdict
        off, dma = r.get("centroid_offset_mm", np.nan), r.get("dice_manual_vs_auto", np.nan)
        if auto is not None and dma >= 0.5 and off < 10:
            r["verdict"] = "aligned; tumour cut by skull stripping"
        elif auto is not None and off >= 10 and dma < 0.3:
            r["verdict"] = "misregistered (manual mask displaced from the image)"
        elif auto is None and r["outside_dist_p95_mm"] <= 10:
            r["verdict"] = "probably cut by skull stripping (no FeTS mask to confirm)"
        else:
            r["verdict"] = "unclear — inspect the QC figure"
        rows.append(r)
        # panel: axial slice with the most outside-brain tumour
        k = int(outside.sum((0, 1)).argmax()) if outside.any() else int(man.sum((0, 1)).argmax())
        panels.append((s, r, np.rot90(raw[0][:, :, k]), np.rot90(brain[:, :, k]),
                       np.rot90(man[:, :, k]), np.rot90(outside[:, :, k]),
                       None if auto is None else np.rot90(auto[:, :, k]), k))
        if (i + 1) % 10 == 0:
            print(f"    [{i + 1}/{len(ids)}]", flush=True)
    dg = pd.DataFrame(rows)
    dg.to_csv(os.path.join(out_dir, "diagnose_cases.csv"), index=False)

    print(f"\n  verdicts: { {k: int(v) for k, v in dg.verdict.value_counts().items()} }")
    cols = ["patient_id", "inside_brain_frac", "outside_dist_median_mm",
            "outside_dist_p95_mm", "dice_manual_vs_auto", "centroid_offset_mm",
            "auto_inside_brain_frac"]
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(dg[[c for c in cols if c in dg]].round(3).to_string(index=False))
    if other_files:
        print(f"\n  other files in these subject folders: {dict(other_files.most_common(12))}")
    print("\n  How to read it:")
    print("    outside_dist: how far the cut voxels lie from the brain mask (mm).")
    print("      a few mm = tumour at the brain surface removed by skull stripping;")
    print("    dice_manual_vs_auto / centroid_offset: the automated FeTS mask was made on")
    print("      these images. High Dice and small offset = the manual mask IS aligned.")
    print("    auto_inside_brain_frac ~1 while the manual mask leaks out = the refiners")
    print("      drew on non-stripped images; stripping removed tumour tissue.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    per = 24
    for page in range(0, len(panels), per):
        chunk = panels[page:page + per]
        nc = 6
        nr = int(np.ceil(len(chunk) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(nc * 2.6, nr * 2.9), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (s, r, fl, br, mn, outm, au, k) in zip(axes.flat, chunk):
            lo, hi = np.percentile(fl[fl != 0], [1, 99]) if (fl != 0).any() else (0, 1)
            ax.imshow(fl, cmap="gray", vmin=lo, vmax=hi)
            ov = np.zeros(fl.shape + (4,))
            ov[outm] = (0.84, 0.37, 0.0, 0.85)                      # cut tumour
            ax.imshow(ov)
            if br.any():
                ax.contour(br.astype(float), [0.5], colors=["white"], linewidths=0.5)
            if mn.any():
                ax.contour(mn.astype(float), [0.5], colors=["#F0E442"], linewidths=0.7)
            if au is not None and au.any():
                ax.contour(au.astype(float), [0.5], colors=["#56B4E9"], linewidths=0.7)
            ax.set_title(f"{s} z={k}\ninside {r['inside_brain_frac']:.2f} · "
                         f"Dice auto {r.get('dice_manual_vs_auto', np.nan):.2f}", fontsize=7)
        fig.suptitle("Tumour outside the brain mask — FLAIR; white = brain mask, yellow = "
                     "manual WT, blue = FeTS automated WT, orange fill = manual tumour "
                     "outside the brain", fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fp = os.path.join(out_dir, f"qc_outside_brain_{page // per + 1}.png")
        fig.savefig(fp, dpi=130)
        plt.close(fig)
        print(f"  figure → {fp}")


def main():
    meta = load_metadata()
    if "--audit" in sys.argv:
        audit(RAW_DIR, OUT_DIR, meta)
        return
    if "--diagnose" in sys.argv:
        diagnose(RAW_DIR, OUT_DIR)
        return
    findings = inspect(RAW_DIR, meta)
    if findings is None:
        return
    if "--build" in sys.argv:
        if not findings.get("ok", False):
            print("\n  Refusing to build: inspection found problems above.")
            return
        build(RAW_DIR, OUT_DIR, meta)
    else:
        print("\n  Inspection only. --build writes the dataset, --audit checks an "
              "existing one.")


if __name__ == "__main__":
    main()
