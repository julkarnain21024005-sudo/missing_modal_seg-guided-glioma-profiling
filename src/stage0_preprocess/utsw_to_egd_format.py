"""v3 — replicate egd_prepare_for_mmtseg.py EXACTLY on UTSW raw FeTS NIfTIs:

    skull-strip   : already done (FeTS 'brain_*' files; asserted)
    resample      : no-op (UTSW is 1mm isotropic; asserted)
    crop          : brain bounding box (union of modalities > 0), margin 5
    z-score       : AFTER crop, over nonzero voxels only   <- the fix
    pad/crop      : centre, no interpolation, to 128^3     <- the fix

v2's center-crop + pre-baked z-norm recovered Dice (82.17%) but left a
feature-statistics mismatch: EGD's final nonzero means are +0.03..+0.08
(z-scored over the crop, then truncated by pad_or_crop), while v2's were
exactly 0 (z-scored over the full brain before cropping). v3 reproduces
the EGD ordering, so the intensity signature should match too.

Reads the RAW NIfTIs (not UTSW_Preprocessed_v3's already-normalised npz),
processes exactly the `kept` list from split_lists.json (which already
excludes the 5 label-5 subjects), and reuses the seg-selection logic from
utsw_preprocess.py (rtumorseg preferred, grid-matched, manual only)."""
import os
import json
import shutil
from pathlib import Path

import numpy as np
import nibabel as nib

RAW_DIR = Path(os.environ.get("UTSW_RAW", "UTSW-Glioma"))
SRC_LISTS = Path(os.environ.get("UTSW_FULL", "UTSW_Preprocessed_v3")) / "split_lists.json"
LABELS_SRC = os.environ.get("UTSW_LABELS", "utsw_labels.csv")   # release: written by utsw_labels.py
DST = os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed")

TARGET = (128, 128, 128)
MARGIN = 5
ORDER = ["flair", "t1ce", "t1", "t2"]
FETS = {"flair": "brain_flair.nii.gz", "t1ce": "brain_t1ce.nii.gz",
        "t1": "brain_t1.nii.gz", "t2": "brain_t2.nii.gz"}
SEG_CANDIDATES = ["rtumorseg_manual_correction.nii.gz",
                  "tumorseg_manual_correction.nii.gz"]

os.makedirs(os.path.join(DST, "cases"), exist_ok=True)
with open(SRC_LISTS) as f:
    kept = json.load(f)["test"]


def bbox(mask, margin=MARGIN):
    nz = np.nonzero(mask)
    if len(nz[0]) == 0:
        return tuple(slice(0, s) for s in mask.shape)
    sl = []
    for ax in range(3):
        lo = max(0, int(nz[ax].min()) - margin)
        hi = min(mask.shape[ax], int(nz[ax].max()) + margin + 1)
        sl.append(slice(lo, hi))
    return tuple(sl)


def pad_or_crop(vol, target=TARGET):
    out = np.zeros(target, vol.dtype)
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


def zscore_nonzero(vol):                     # verbatim from the EGD script
    m = vol > 0
    if m.sum() == 0:
        return vol.astype(np.float32)
    mu, sd = float(vol[m].mean()), float(vol[m].std())
    if sd < 1e-8:
        sd = 1.0
    return np.where(m, (vol - mu) / sd, 0.0).astype(np.float32)


def pick_seg(subj, ref_shape):
    for f in SEG_CANDIDATES:
        p = subj / f
        if p.exists() and nib.load(p).shape == ref_shape:
            return p
    return None


n_done, means = 0, []
for i, pid in enumerate(kept):
    subj = RAW_DIR / pid
    vols, ref = [], None
    for k in ORDER:
        img = nib.load(subj / FETS[k])
        if ref is None:
            ref = img.shape
        assert img.shape == ref, f"{pid}: modality grid mismatch"
        zooms = np.asarray(img.header.get_zooms()[:3])
        assert np.allclose(zooms, 1.0, atol=0.01), \
            f"{pid}: not 1mm isotropic ({zooms})"
        vols.append(img.get_fdata(dtype=np.float32))
    brain = np.zeros(ref, bool)
    for v in vols:                            # union: robust to any one
        brain |= v > 0                        # modality's background noise
    sl = bbox(brain)

    seg_p = pick_seg(subj, ref)
    assert seg_p is not None, f"{pid}: no aligned manual segmentation"
    seg = (np.asarray(nib.load(seg_p).dataobj) > 0).astype(np.uint8)

    x = np.stack([pad_or_crop(zscore_nonzero(v[sl])) for v in vols])
    s = pad_or_crop(seg[sl])
    np.savez_compressed(os.path.join(DST, "cases", f"{pid}.npz"),
                        x=x.astype(np.float32), seg=s)
    n_done += 1
    m = x[0] > 0                              # FLAIR channel, final volume
    if m.any():
        means.append(float(x[0][m].mean()))
    if (i + 1) % 50 == 0:
        print(f"  [{i+1}/{len(kept)}]", flush=True)

assert n_done == len(kept), f"incomplete: {n_done}/{len(kept)}"
shutil.copy(LABELS_SRC, os.path.join(DST, "labels.csv"))
print(f"\n  wrote {n_done} cases → {DST}/cases/")
print(f"  final FLAIR nonzero-mean (EGD signature is +0.03..+0.08): "
      f"{np.mean(means):+.3f} ± {np.std(means):.3f}")
print("  ~0.000 would mean the z-norm order is still wrong — recheck.")
