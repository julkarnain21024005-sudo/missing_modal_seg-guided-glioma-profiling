"""
═══════════════════════════════════════════════════════════════════════════════
EGD / XNAT  →  MMTSeg-compatible preprocessing
═══════════════════════════════════════════════════════════════════════════════

Produces volumes whose intensity + channel conventions match the BraTS-2018
data the frozen MMTSeg backbone was trained on, plus a label table for the
downstream multi-task heads.

THREE CORRECTIONS vs. the previous EGD preprocessing script
───────────────────────────────────────────────────────────
1. MODALITY ORDER.  MMTSeg defines M = {FLAIR, T1ce, T1, T2} and gives each
   modality its own encoder `enc_m[m]`.  The previous script emitted
   [FLAIR, T1, T2, T1GD], which routes T1 into the T1ce encoder and vice
   versa.  Correct mapping for EGD filenames:

       channel 0 = FLAIR.nii.gz
       channel 1 = T1GD.nii.gz    (T1ce)
       channel 2 = T1.nii.gz
       channel 3 = T2.nii.gz

2. NO N4.  BraTS-2018 released volumes are co-registered, resampled to 1 mm
   isotropic and skull-stripped, but are NOT N4 bias-corrected.  Applying N4
   to EGD introduces an intensity-domain shift the frozen encoders never saw.
   APPLY_N4 defaults to False.

3. BRAIN-CENTERED CROP.  Cropping around the ground-truth tumour bounding box
   uses the label to define the input, which makes any downstream Dice or
   classification number circular.  CROP_MODE defaults to "brain".

Outputs
───────
  OUT_DIR/cases/<patient_id>.npz     x   (4, 128, 128, 128) float32
                                     seg (128, 128, 128)    uint8  {0,1}
  OUT_DIR/labels.csv                 per-patient labels + QC fields
  OUT_DIR/label_audit.txt            availability report — READ THIS FIRST

Note on the segmentation label: EGD manual masks are WHOLE-TUMOUR binary.
They are NOT the BraTS NCR/ED/ET sub-region scheme, so only the WT channel
of MMTSeg's 3-channel output can legitimately be scored against them.
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import gc
import json
import warnings
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import zoom
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR               = os.environ.get("EGD_RAW", "EGD_XNAT/SUBJECTS")
SHARED_BRAIN_MASK_PATH = os.environ.get("EGD_BRAIN_MASK", "EGD_XNAT/METADATA/Brain_mask.nii.gz")
OUT_DIR                = os.environ.get("EGD_PRE", "EGD_MMTSeg_Preprocessed")

TARGET_SIZE    = (128, 128, 128)
TARGET_SPACING = (1.0, 1.0, 1.0)

# "brain" — crop around the brain-mask bounding box (no label information used).
# "tumor" — crop around the GT tumour bounding box.  ONLY for diagnostics; any
#           metric computed on a tumour-centred crop is not a clinically valid
#           number because the crop already encodes the answer.
CROP_MODE   = "brain"
CROP_MARGIN = 5

APPLY_N4 = False   # keep False — BraTS-2018 is not N4-corrected

# Keep only expert-drawn masks.  metadata.json Segmentation_source.Observer is
# "AUTO" for algorithm-generated masks; anything else (OBS1, OBS2, …) is manual.
MANUAL_ONLY = True

# MMTSeg channel order; values are the EGD filename stems.
MODALITY_FILES = ["FLAIR", "T1GD", "T1", "T2"]
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]

os.makedirs(os.path.join(OUT_DIR, "cases"), exist_ok=True)


# ── I/O helpers ───────────────────────────────────────────────────────────────
def load_nifti(path):
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32), nib.affines.voxel_sizes(img.affine)


def resample_to_spacing(vol, cur_spacing, tgt_spacing=TARGET_SPACING, order=1):
    """Resample by TRUE physical spacing so mm/voxel is identical across
    patients.  A no-op when the source grid is already 1 mm isotropic."""
    factors = tuple(float(c) / float(t) for c, t in zip(cur_spacing, tgt_spacing))
    if all(abs(f - 1.0) < 1e-6 for f in factors):
        return vol
    return zoom(vol, factors, order=order)


def bbox_from_mask(mask, margin=5):
    nz = np.nonzero(mask)
    if len(nz[0]) == 0:
        return tuple(slice(0, s) for s in mask.shape)
    sl = []
    for ax in range(3):
        lo = max(0, int(nz[ax].min()) - margin)
        hi = min(mask.shape[ax], int(nz[ax].max()) + margin + 1)
        sl.append(slice(lo, hi))
    return tuple(sl)


def pad_or_crop(vol, target=TARGET_SIZE):
    """Centre pad/crop with NO interpolation, preserving 1 mm physical scale."""
    out = np.zeros(target, dtype=vol.dtype)
    src, dst = [], []
    for d in range(3):
        s, t = vol.shape[d], target[d]
        if s <= t:
            p = (t - s) // 2
            src.append(slice(0, s)); dst.append(slice(p, p + s))
        else:
            c = (s - t) // 2
            src.append(slice(c, c + t)); dst.append(slice(0, t))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def zscore_nonzero(vol):
    """Identical to the BraTS-2018 preprocessing used to train the backbone:
    mean/std over non-zero (brain) voxels; background stays exactly 0."""
    m = vol > 0
    if m.sum() == 0:
        return vol.astype(np.float32)
    mu, sd = float(vol[m].mean()), float(vol[m].std())
    if sd < 1e-8:
        sd = 1.0
    return np.where(m, (vol - mu) / sd, 0.0).astype(np.float32)


def n4_correct(vol, mask):
    try:
        import SimpleITK as sitk
    except ImportError:
        warnings.warn("SimpleITK missing — skipping N4.")
        return vol
    img = sitk.GetImageFromArray(vol.astype(np.float32))
    msk = sitk.GetImageFromArray((mask > 0).astype(np.uint8))
    return sitk.GetArrayFromImage(
        sitk.N4BiasFieldCorrectionImageFilter().Execute(img, msk))


_BRAIN_MASK = None


def shared_brain_mask():
    """EGD registers every subject onto one atlas grid, so a single
    Brain_mask.nii.gz covers all patients.  Loaded and cached once."""
    global _BRAIN_MASK
    if _BRAIN_MASK is None:
        d, sp = load_nifti(SHARED_BRAIN_MASK_PATH)
        _BRAIN_MASK = (resample_to_spacing(d, sp, order=0) > 0.5).astype(np.uint8)
    return _BRAIN_MASK


# ── Label parsing ─────────────────────────────────────────────────────────────
def parse_metadata(meta):
    """Extract labels, mapping unknowns to -1 consistently.

    WHO grade in EGD is 1-4.  We emit both the 4-class ordinal target and the
    binary HGG/LGG collapse that matches the BraTS convention (grade 1-2 = LGG,
    3-4 = HGG), so downstream code can choose.
    """
    gh   = meta.get("Genetic_and_Histological_labels", {}) or {}
    clin = meta.get("Clinical_data", {}) or {}
    seg  = meta.get("Segmentation_source", {}) or {}
    scan = meta.get("Scan_characteristics", {}) or {}

    def _int(v):
        try:
            iv = int(v)
            return iv if iv >= 0 else -1
        except (TypeError, ValueError):
            return -1

    grade_raw = _int(gh.get("Grade", -1))
    if grade_raw in (1, 2):
        grade_bin = 1          # LGG
    elif grade_raw in (3, 4):
        grade_bin = 0          # HGG
    else:
        grade_bin = -1

    grade4 = grade_raw - 1 if grade_raw in (1, 2, 3, 4) else -1

    return {
        "idh":        _int(gh.get("IDH", -1)),
        "codel_1p19q": _int(gh.get("1p19q", -1)),
        "grade_who":  grade_raw,
        "grade4":     grade4,
        "grade_bin":  grade_bin,
        "age":        clin.get("Age", -1),
        "sex":        clin.get("Sex", "NA"),
        "observer":   str(seg.get("Observer", "")).upper(),
        "orig_scan":  str(seg.get("Original scan", "NA")),
        "manufacturer": scan.get("Manufacturer", "NA"),
        "system":     scan.get("System", "NA"),
        "field":      scan.get("Field", -1),
    }


def collect_patients(root):
    records, skipped = [], {"files": 0, "meta": 0, "auto": 0}
    for pid in sorted(os.listdir(root)):
        pdir = os.path.join(root, pid)
        if not os.path.isdir(pdir):
            continue

        paths = {k: os.path.join(pdir, f"{k}.nii.gz") for k in MODALITY_FILES}
        paths["MASK"] = os.path.join(pdir, "MASK.nii.gz")
        meta_p = os.path.join(pdir, "metadata.json")

        if not all(os.path.exists(p) for p in paths.values()):
            skipped["files"] += 1
            continue
        if not os.path.exists(meta_p):
            skipped["meta"] += 1
            continue

        try:
            with open(meta_p) as f:
                meta = json.load(f)
        except Exception:
            skipped["meta"] += 1
            continue

        lab = parse_metadata(meta)
        if MANUAL_ONLY and lab["observer"] == "AUTO":
            skipped["auto"] += 1
            continue

        rec = {"patient_id": pid, "dir": pdir,
               "mod_paths": [paths[k] for k in MODALITY_FILES],
               "seg_path": paths["MASK"]}
        rec.update(lab)
        records.append(rec)

    return records, skipped


# ── Per-case processing ───────────────────────────────────────────────────────
def process_case(rec):
    brain = shared_brain_mask()

    seg, sp = load_nifti(rec["seg_path"])
    seg = np.round(resample_to_spacing(seg, sp, order=0)).astype(np.uint8)
    seg = (seg > 0).astype(np.uint8)          # EGD masks are whole-tumour binary

    mods = []
    for p in rec["mod_paths"]:
        v, s = load_nifti(p)
        mods.append(resample_to_spacing(v, s, order=1))

    shapes = {v.shape for v in mods} | {brain.shape, seg.shape}
    if len(shapes) > 1:
        raise ValueError(f"shape mismatch after resampling: {shapes}")

    if APPLY_N4:
        mods = [n4_correct(v, brain) for v in mods]

    mods = [v * brain for v in mods]           # skull-strip to match BraTS

    sl = bbox_from_mask(seg if CROP_MODE == "tumor" else brain, CROP_MARGIN)
    mods = [v[sl] for v in mods]
    seg = seg[sl]

    # z-score AFTER cropping but on non-zero voxels only — same as BraTS prep
    mods = [pad_or_crop(zscore_nonzero(v)) for v in mods]
    seg = pad_or_crop(seg)

    x = np.stack(mods, axis=0).astype(np.float32)   # (4, 128, 128, 128)
    return x, seg.astype(np.uint8)


# ── Label audit ───────────────────────────────────────────────────────────────
def write_audit(df, skipped, path):
    lines = []
    A = lines.append
    A("=" * 78)
    A("  EGD LABEL AVAILABILITY AUDIT")
    A("=" * 78)
    A(f"  Patients written              : {len(df)}")
    A(f"  Skipped (missing files)       : {skipped['files']}")
    A(f"  Skipped (bad/absent metadata) : {skipped['meta']}")
    A(f"  Skipped (Observer == AUTO)    : {skipped['auto']}")
    A("")
    A("  Task label availability (-1 == unknown):")
    A(f"  {'task':<16}{'labelled':>10}{'pct':>8}   class distribution")
    A(f"  {'-'*16}{'-'*10}{'-'*8}   {'-'*30}")
    for task in ["idh", "codel_1p19q", "grade_bin", "grade4"]:
        v = df[task].values
        n = int((v >= 0).sum())
        pct = 100.0 * n / max(len(df), 1)
        dist = dict(zip(*np.unique(v[v >= 0], return_counts=True))) if n else {}
        dist = {int(k): int(x) for k, x in dist.items()}
        A(f"  {task:<16}{n:>10}{pct:>7.1f}%   {dist}")
    A("")
    A("  Observers : " + str(df["observer"].value_counts().to_dict()))
    A("  Scanners  : " + str(df["manufacturer"].value_counts().to_dict()))
    A("")
    A("  INTERPRETATION")
    A("  A task with fewer than ~80 labelled cases, or with a minority class")
    A("  below ~25 cases, will not support a defensible AUC with 5-fold CV.")
    A("  Drop it, or report it explicitly as underpowered rather than quoting")
    A("  a point estimate.  Check the scanner distribution too: if one vendor")
    A("  dominates a class, any classifier can exploit the acquisition")
    A("  signature instead of tumour biology.")
    A("=" * 78)
    txt = "\n".join(lines)
    with open(path, "w") as f:
        f.write(txt + "\n")
    print("\n" + txt + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if not os.path.exists(SHARED_BRAIN_MASK_PATH):
        print(f"ERROR: brain mask not found at {SHARED_BRAIN_MASK_PATH}")
        return

    print(f"Config: CROP_MODE={CROP_MODE}  APPLY_N4={APPLY_N4}  "
          f"MANUAL_ONLY={MANUAL_ONLY}")
    print(f"Channel order (MMTSeg): {MODALITY_NAMES}")
    print(f"  sourced from files    : {MODALITY_FILES}\n")

    records, skipped = collect_patients(DATA_DIR)
    print(f"Found {len(records)} candidate patients.")
    if not records:
        print("ERROR: nothing to do — check DATA_DIR.")
        return

    shared_brain_mask()
    rows, failed = [], []

    for rec in tqdm(records, desc="Preprocessing", unit="pt"):
        try:
            x, seg = process_case(rec)
            np.savez_compressed(
                os.path.join(OUT_DIR, "cases", f"{rec['patient_id']}.npz"),
                x=x, seg=seg)

            row = {k: rec[k] for k in
                   ["patient_id", "idh", "codel_1p19q", "grade_who", "grade4",
                    "grade_bin", "age", "sex", "observer", "orig_scan",
                    "manufacturer", "system", "field"]}
            row["vol_wt"] = int(seg.sum())
            rows.append(row)
            del x, seg
            gc.collect()
        except Exception as exc:
            tqdm.write(f"  [ERROR] {rec['patient_id']}: {exc}")
            traceback.print_exc()
            failed.append({"patient_id": rec["patient_id"], "error": str(exc)})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "labels.csv"), index=False)
    if failed:
        pd.DataFrame(failed).to_csv(os.path.join(OUT_DIR, "failed.csv"),
                                    index=False)

    write_audit(df, skipped, os.path.join(OUT_DIR, "label_audit.txt"))
    print(f"Wrote {len(df)} cases → {OUT_DIR}/cases/")
    print(f"Labels → {OUT_DIR}/labels.csv")


if __name__ == "__main__":
    main()
