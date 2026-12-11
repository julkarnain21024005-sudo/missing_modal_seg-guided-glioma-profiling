"""
═══════════════════════════════════════════════════════════════════════════════
UCSF-PDGM  →  MMTSeg-compatible preprocessing  (external test cohort)
═══════════════════════════════════════════════════════════════════════════════

Reproduces the EGD / UTSW pipeline used for the pooled experiment, so the
UCSF-PDGM arrays enter the frozen MMTSeg backbone exactly like the training
cohorts did:

    channel order : 0 FLAIR, 1 T1ce (UCSF "T1c"), 2 T1, 3 T2
    bias field    : NOT corrected — the plain files are used, never *_bias
                    (same "no N4" convention as EGD/UTSW; --use-bias to change)
    orientation   : reoriented to the axis codes of a reference UTSW FeTS
                    NIfTI (BraTS/SRI24 convention) so that array axes mean the
                    same thing as in the training cohorts
    spacing       : 1 mm isotropic (resampled only if a file is not)
    skull strip   : image × UCSF brain_segmentation mask
    crop          : brain-mask bounding box, margin 5 (no label information)
    z-score       : AFTER the crop, over non-zero voxels  (verbatim EGD code)
    pad/crop      : centre, no interpolation, to 128³

Outputs (same format as EGD_MMTSeg_Preprocessed / UTSW_MMTSeg_Preprocessed)
    OUT_DIR/cases/<patient_id>.npz   x        (4,128,128,128) float32
                                     seg      (128,128,128) uint8 {0,1}  WT
                                     seg_full (128,128,128) uint8 raw BraTS
                                              labels (1 NCR, 2 ED, 4 ET) — for
                                              optional TC/ET scoring
    OUT_DIR/labels.csv               EGD column names and encodings:
                                       idh              1 = mutant, 0 = wildtype
                                       codel_1p19q      1 = codeleted, 0 = intact
                                                        (MEASURED value only)
                                       codel_1p19q_dx   same, filled from the
                                                        WHO-2021 diagnosis where
                                                        the test is missing
                                       grade_bin_brats  1 = LGG (WHO 2–3),
                                                        0 = HGG (WHO 4)
                                       grade_bin        = grade_bin_brats
    OUT_DIR/label_audit.txt          availability + mapping report — READ IT
    OUT_DIR/excluded.csv             every folder not written, with the reason
    OUT_DIR/qc_orientation.png       UCSF vs UTSW vs EGD model-input arrays
    OUT_DIR/qc/<patient_id>.json     per-case QC (makes --build resumable)

Usage (WSL; Windows paths such as F:\\... are converted to /mnt/f/...)
    python ucsf_pdgm_preprocess.py                 # inspect only, writes nothing
    python ucsf_pdgm_preprocess.py --build         # inspect, then build
    python ucsf_pdgm_preprocess.py --build --limit 5     # quick trial run
    python ucsf_pdgm_preprocess.py --build --workers 4   # parallel
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import glob
import json
import os
import re
import sys
import traceback
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import zoom

warnings.filterwarnings("ignore")

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG — defaults; every path can also be given on the command line
# ═════════════════════════════════════════════════════════════════════════════
SRC_DIR = os.environ.get("UCSF_SRC", "UCSF-PDGM-v5")
META_CSV = os.environ.get("UCSF_META", "UCSF-PDGM-metadata.csv")
OUT_DIR = os.environ.get("UCSF_PRE", "UCSF_MMTSeg_Preprocessed")

# v1.2 (release): this script reads UCSF-PDGM files only. The arrays are reoriented to the
# fixed axis codes LPS (--target-axcodes), the axis codes of the BraTS/SRI24 space of the
# training cohorts; v1.1 took them from a UTSW reference file (same arrays, max |diff| 0).
REF_NIFTI = ""
EGD_REF_DIR = ""
REF_NPZ_DIRS = {}

TARGET_SIZE = (128, 128, 128)
TARGET_SPACING = (1.0, 1.0, 1.0)
CROP_MARGIN = 5
N_INSPECT = 8

# MMTSeg channel order -> UCSF file stems
MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
MODALITY_STEMS = ["FLAIR", "T1c", "T1", "T2"]
MASK_STEM = "brain_segmentation"
SEG_STEM = "tumor_segmentation"
EXPECTED_SEG_LABELS = {0, 1, 2, 3, 4}

# Manual overrides for metadata strings the automatic mapping can't decide.
# Keys are lower-cased, whitespace-collapsed raw strings. Example:
#   CODEL_OVERRIDES = {"relative co-deletion": 1}
IDH_OVERRIDES = {}
CODEL_OVERRIDES = {}


# ═════════════════════════════════════════════════════════════════════════════
# 0. PATHS
# ═════════════════════════════════════════════════════════════════════════════
def to_local(p):
    """F:\\a\\b -> /mnt/f/a/b when running under Linux/WSL."""
    if p is None:
        return None
    p = str(p)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", p):
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p


def find_stem(folder, prefix, stem, use_bias=False):
    """<prefix>_<stem>[_bias].nii[.gz]; exact suffix match, so 'T1' never
    picks up 'T1c' or 'T1_bias'."""
    s = f"{stem}_bias" if use_bias else stem
    for ext in (".nii.gz", ".nii"):
        p = os.path.join(folder, f"{prefix}_{s}{ext}")
        if os.path.exists(p):
            return p
    try:
        files = os.listdir(folder)
    except OSError:
        return None
    for ext in (".nii.gz", ".nii"):
        want = f"_{s}{ext}".lower()
        hits = [f for f in files if f.lower().endswith(want)]
        if len(hits) == 1:
            return os.path.join(folder, hits[0])
    return None


def resolve_ref_nifti(p):
    p = to_local(p)
    if not p or not os.path.exists(p):
        return None
    if os.path.isfile(p):
        return p
    for pat in ("BT*/brain_flair.nii.gz", "*/brain_flair.nii.gz",
                "*/FLAIR.nii.gz", "*/FLAIR.nii"):
        hits = sorted(glob.glob(os.path.join(p, pat)))
        if hits:
            return hits[0]
    return None


def axcodes_of(path):
    return "".join(nib.aff2axcodes(nib.load(path).affine))


# ═════════════════════════════════════════════════════════════════════════════
# 1. FOLDERS  (one exam per patient)
# ═════════════════════════════════════════════════════════════════════════════
FOLDER_RE = re.compile(r"^UCSF-PDGM-(\d+)(.*?)(?:_nifti)?$", re.I)
ID_RE = re.compile(r"UCSF-PDGM-(\d+)", re.I)


def list_exams(src):
    """{patient number: chosen folder}, plus duplicate-exam bookkeeping."""
    by_num = defaultdict(list)
    for d in sorted(os.listdir(src)):
        full = os.path.join(src, d)
        if not os.path.isdir(full):
            continue
        m = FOLDER_RE.match(d)
        if not m:
            continue
        by_num[int(m.group(1))].append((m.group(2), d))
    chosen, dups = {}, []
    for num, lst in sorted(by_num.items()):
        # prefer the plain exam (no suffix); otherwise the first in sort order
        lst = sorted(lst, key=lambda t: (t[0] != "", t[1]))
        chosen[num] = lst[0][1]
        for _suf, d in lst[1:]:
            dups.append({"folder": d, "patient_num": num,
                         "reason": f"additional exam of patient "
                                   f"(kept {lst[0][1]})"})
    return chosen, dups


def case_paths(src, folder, use_bias):
    prefix = re.sub(r"_nifti$", "", folder, flags=re.I)
    fdir = os.path.join(src, folder)
    paths = {n: find_stem(fdir, prefix, s, use_bias)
             for n, s in zip(MODALITY_NAMES, MODALITY_STEMS)}
    paths["MASK"] = find_stem(fdir, prefix, MASK_STEM)
    paths["SEG"] = find_stem(fdir, prefix, SEG_STEM)
    return paths


# ═════════════════════════════════════════════════════════════════════════════
# 2. METADATA → EGD-style labels
# ═════════════════════════════════════════════════════════════════════════════
def _norm(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


COL_KEYS = {  # target -> substrings that identify the metadata column
    "id": ["id"],
    "sex": ["sex"],
    "age": ["age at mri", "age"],
    "grade": ["who cns grade", "grade"],
    "dx": ["final pathologic diagnosis", "diagnosis"],
    "mgmt": ["mgmt status"],
    "mgmt_index": ["mgmt index"],
    "codel": ["1p/19q", "1p19q"],
    "idh": ["idh"],
    "dead": ["1-dead", "dead"],
    "os": ["os"],
    "eor": ["eor"],
    "biopsy": ["biopsy prior"],
    "brats21_id": ["brats21 id"],
    "brats21_seg": ["brats21 segmentation cohort"],
    "brats21_mgmt": ["brats21 mgmt cohort"],
}


def find_columns(df):
    cols = {c: _norm(c) for c in df.columns}
    out = {}
    for key, subs in COL_KEYS.items():
        hit = None
        for s in subs:
            exact = [c for c, n in cols.items() if n == s]
            part = [c for c, n in cols.items() if s in n]
            cand = exact or part
            if key == "id":
                cand = [c for c, n in cols.items() if n == "id"] or \
                       [c for c, n in cols.items() if n.endswith(" id")
                        and "brats" not in n]
            if key == "os":
                cand = [c for c, n in cols.items() if n == "os"]
            if key == "idh":
                cand = [c for c, n in cols.items() if n == "idh"] or cand
            if cand:
                hit = cand[0]
                break
        out[key] = hit
    return out


AMBIG = ("relative", "partial", "equivocal", "indeterminate", "inconclusive",
         "pending", "unknown", "not done", "n/a", "na", "failed")


def map_idh(raw):
    t = _norm(raw)
    if t in IDH_OVERRIDES:
        return IDH_OVERRIDES[t], "override"
    if t == "":
        return -1, "blank"
    if any(t == a or t.startswith(a) for a in AMBIG):
        return -1, "ambiguous"
    if "wild" in t or t in ("wt", "negative", "neg", "0"):
        return 0, "ok"
    if "mut" in t or t in ("positive", "pos", "1"):
        return 1, "ok"
    # UCSF-PDGM v5 reports the variant itself, e.g. "IDH1 p.R132H",
    # "IDH2 p.R172K", "IDH1 p.Arg132His" -> any named IDH1/IDH2 variant
    # (codon 132 of IDH1 or 172 of IDH2) is a mutation
    if re.search(r"\bidh[12]\b.*p\.|\b(r|arg)1(32|72)", t):
        return 1, "ok"
    return -1, "UNMAPPED"


def map_codel(raw):
    t = _norm(raw)
    if t in CODEL_OVERRIDES:
        return CODEL_OVERRIDES[t], "override"
    if t == "":
        return -1, "blank"
    if any(a in t.split() or t.startswith(a) for a in AMBIG):
        return -1, "ambiguous"
    if "intact" in t or "no deletion" in t or "not deleted" in t \
            or "non-codeleted" in t or "negative" == t:
        return 0, "ok"
    if re.search(r"co-?\s?del|codeleted|co-deleted|deleted|positive", t):
        return 1, "ok"
    return -1, "UNMAPPED"


def codel_from_dx(dx):
    """WHO 2021 definitions: oligodendroglioma = IDH-mutant AND 1p/19q
    codeleted; astrocytoma, IDH-mutant = WITHOUT codeletion. Glioblastoma
    IDH-wildtype says nothing about 1p/19q -> unknown."""
    t = _norm(dx)
    if "oligodendroglioma" in t:
        return 1
    if "astrocytoma" in t and "idh-mutant" in t:
        return 0
    return -1


def _int(v):
    try:
        iv = int(float(v))
        return iv if iv >= 0 else -1
    except (TypeError, ValueError):
        return -1


def grade_bins(g):
    clinical = 1 if g in (1, 2) else (0 if g in (3, 4) else -1)
    brats = 1 if g in (2, 3) else (0 if g == 4 else -1)
    return clinical, brats


def load_metadata(path):
    meta = pd.read_csv(path, dtype=str, keep_default_na=False)
    meta.columns = [c.strip() for c in meta.columns]
    cols = find_columns(meta)
    if cols["id"] is None:
        raise RuntimeError(f"no ID column in {path}: {list(meta.columns)}")
    rows, notes = {}, Counter()
    raw_seen = {"idh": Counter(), "codel": Counter(), "grade": Counter(),
                "dx": Counter()}
    conflicts = []
    for _, r in meta.iterrows():
        m = ID_RE.search(str(r[cols["id"]]))
        if not m:
            notes["row without a UCSF-PDGM id"] += 1
            continue
        num = int(m.group(1))
        g = lambda k: r[cols[k]] if cols.get(k) else ""
        idh, idh_st = map_idh(g("idh"))
        codel, codel_st = map_codel(g("codel"))
        grade = _int(g("grade"))
        dx = str(g("dx")).strip()
        raw_seen["idh"][(str(g("idh")).strip(), idh, idh_st)] += 1
        raw_seen["codel"][(str(g("codel")).strip(), codel, codel_st)] += 1
        raw_seen["grade"][str(g("grade")).strip()] += 1
        raw_seen["dx"][dx] += 1

        dxl = _norm(dx)
        if "idh-wildtype" in dxl and idh == 1:
            conflicts.append((num, "IDH column mutant, diagnosis IDH-wildtype"))
        if "idh-mutant" in dxl and idh == 0:
            conflicts.append((num, "IDH column wildtype, diagnosis IDH-mutant"))
        cdx = codel_from_dx(dx)
        if cdx >= 0 and codel >= 0 and cdx != codel:
            conflicts.append((num, f"1p/19q column {codel}, diagnosis implies "
                                   f"{cdx}"))
        gc_, gb = grade_bins(grade)
        rec = {
            "metadata_id": str(r[cols["id"]]).strip(),
            "idh": idh,
            "codel_1p19q": codel,
            "codel_1p19q_dx": codel if codel >= 0 else cdx,
            "grade_who": grade,
            "grade4": grade - 1 if grade in (1, 2, 3, 4) else -1,
            "grade_bin": gb,
            "grade_bin_clinical": gc_,
            "grade_bin_brats": gb,
            "age": pd.to_numeric(g("age"), errors="coerce"),
            "sex": str(g("sex")).strip() or "NA",
            "diagnosis_who2021": dx,
            "idh_raw": str(g("idh")).strip(),
            "codel_raw": str(g("codel")).strip(),
            "mgmt_status": str(g("mgmt")).strip(),
            "mgmt_index": str(g("mgmt_index")).strip(),
            "dead": str(g("dead")).strip(),
            "os_days": str(g("os")).strip(),
            "eor": str(g("eor")).strip(),
            "biopsy_prior": str(g("biopsy")).strip(),
            "brats21_id": str(g("brats21_id")).strip(),
            "brats21_seg_cohort": str(g("brats21_seg")).strip(),
            "brats21_mgmt_cohort": str(g("brats21_mgmt")).strip(),
            "observer": "MANUAL_CORRECTED",
            "manufacturer": "GE",
            "system": "Discovery 750",
            "field": 3.0,
        }
        if num in rows:
            prev = rows[num]
            same = all(prev[k] == rec[k] for k in
                       ("idh", "codel_1p19q", "grade_who"))
            notes["duplicate metadata row (labels "
                  f"{'identical' if same else 'DIFFER'}) — first kept"] += 1
            continue
        rows[num] = rec
    return rows, cols, raw_seen, conflicts, notes


# ═════════════════════════════════════════════════════════════════════════════
# 3. IMAGE PROCESSING  (helpers copied from the EGD script)
# ═════════════════════════════════════════════════════════════════════════════
def resample_to_spacing(vol, cur_spacing, tgt_spacing=TARGET_SPACING, order=1):
    factors = tuple(float(c) / float(t) for c, t in zip(cur_spacing, tgt_spacing))
    if all(abs(f - 1.0) < 1e-6 for f in factors):
        return vol
    return zoom(vol, factors, order=order)


def bbox_from_mask(mask, margin=CROP_MARGIN):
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
    m = vol > 0
    if m.sum() == 0:
        return vol.astype(np.float32)
    mu, sd = float(vol[m].mean()), float(vol[m].std())
    if sd < 1e-8:
        sd = 1.0
    return np.where(m, (vol - mu) / sd, 0.0).astype(np.float32)


def load_oriented(path, target_axcodes, order):
    """Load, reorient to target_axcodes (pure axis permutation/flip, no
    interpolation), then resample to 1 mm if needed."""
    img = nib.load(path)
    src_codes = "".join(nib.aff2axcodes(img.affine))
    if target_axcodes and src_codes != target_axcodes:
        tr = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(img.affine),
            nib.orientations.axcodes2ornt(tuple(target_axcodes)))
        img = img.as_reoriented(tr)
    vol = img.get_fdata(dtype=np.float32)
    sp = nib.affines.voxel_sizes(img.affine)
    vol = resample_to_spacing(vol, sp, order=order)
    return vol, src_codes, tuple(np.round(sp, 3))


def process_case(job):
    """job: dict(pid, paths, out_dir, target_axcodes, save_full). Returns a
    QC dict; raises on failure."""
    p, tgt = job["paths"], job["target_axcodes"]
    mods, codes, zooms = [], set(), set()
    for n in MODALITY_NAMES:
        v, c, z = load_oriented(p[n], tgt, order=1)
        mods.append(v); codes.add(c); zooms.add(z)
    brain, c, z = load_oriented(p["MASK"], tgt, order=0)
    codes.add(c); zooms.add(z)
    segr, c, z = load_oriented(p["SEG"], tgt, order=0)
    codes.add(c); zooms.add(z)
    brain = brain > 0.5
    segr = np.rint(segr).astype(np.int16)

    shapes = {v.shape for v in mods} | {brain.shape, segr.shape}
    if len(shapes) > 1:
        raise ValueError(f"grid mismatch between modalities/mask/seg: {shapes}")
    if brain.sum() < 1000:
        raise ValueError(f"brain mask nearly empty ({int(brain.sum())} voxels)")

    seg_labels = sorted(set(np.unique(segr).tolist()))
    outside = [float(((v != 0) & ~brain).sum()) / max(float((v != 0).sum()), 1)
               for v in mods]
    neg_frac = [float(((v < 0) & brain).sum()) / float(brain.sum())
                for v in mods]

    mods = [v * brain for v in mods]                    # skull strip
    sl = bbox_from_mask(brain, CROP_MARGIN)             # brain bbox, no labels
    crop_shape = tuple(s.stop - s.start for s in sl)
    x = np.stack([pad_or_crop(zscore_nonzero(v[sl])) for v in mods]
                 ).astype(np.float32)
    seg_full = pad_or_crop(np.clip(segr[sl], 0, 255).astype(np.uint8))
    seg = (seg_full > 0).astype(np.uint8)

    wt_total = int((segr > 0).sum())
    wt_kept = int(seg.sum())
    arrays = {"x": x, "seg": seg}
    if job["save_full"]:
        arrays["seg_full"] = seg_full
    tmp = os.path.join(job["out_dir"], "cases", f".{job['pid']}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, os.path.join(job["out_dir"], "cases", f"{job['pid']}.npz"))

    qc = {
        "patient_id": job["pid"], "exam_folder": job["folder"],
        "orient_in": "/".join(sorted(codes)), "orient_out": tgt or "native",
        "zooms_in": "/".join(str(z) for z in sorted(zooms)),
        "grid_in": "x".join(str(s) for s in next(iter(shapes))),
        "brain_bbox": "x".join(str(s) for s in crop_shape),
        "seg_labels": " ".join(str(v) for v in seg_labels),
        "unexpected_seg_labels": " ".join(
            str(v) for v in seg_labels if v not in EXPECTED_SEG_LABELS),
        "vol_wt": wt_kept, "vol_wt_full": wt_total,
        "wt_kept_frac": (wt_kept / wt_total) if wt_total else float("nan"),
        "nonzero_outside_mask_frac": float(np.max(outside)),
        "neg_in_brain_frac": float(np.max(neg_frac)),
        **{f"mean_nz_{n}": float(x[i][x[i] != 0].mean()) if (x[i] != 0).any()
           else float("nan") for i, n in enumerate(MODALITY_NAMES)},
    }
    with open(os.path.join(job["out_dir"], "qc", f"{job['pid']}.json"),
              "w") as f:
        json.dump(qc, f)
    return qc


# ═════════════════════════════════════════════════════════════════════════════
# 4. INSPECTION
# ═════════════════════════════════════════════════════════════════════════════
def inspect(a, exams, dups, meta_rows, meta_info):
    cols, raw_seen, conflicts, notes = meta_info
    ok = True
    P = print
    P("=" * 78)
    P("  UCSF-PDGM — INSPECTION")
    P("=" * 78)
    P(f"  SRC_DIR  : {a.src}")
    P(f"  META_CSV : {a.meta}")
    P(f"  exam folders recognised : {len(exams) + len(dups)}  "
      f"-> {len(exams)} patients ({len(dups)} additional exams set aside)")
    for d in dups[:10]:
        P(f"      {d['folder']}: {d['reason']}")

    # ── metadata join ────────────────────────────────────────────────────
    in_meta, in_dir = set(meta_rows), set(exams)
    P(f"\n  ── Metadata ──")
    P(f"  columns used: " + ", ".join(f"{k}='{v}'" for k, v in cols.items()
                                       if v))
    missing_cols = [k for k in ("idh", "codel", "grade", "age", "dx")
                    if not cols.get(k)]
    if missing_cols:
        P(f"  [WARN] metadata columns not found: {missing_cols}")
        ok = False
    for k, v in notes.items():
        P(f"  [note] {k}: {v}")
    P(f"  patients with images AND metadata : {len(in_dir & in_meta)}")
    P(f"  images but no metadata row         : {len(in_dir - in_meta)}"
      + (f"  e.g. {[f'UCSF-PDGM-{n:04d}' for n in sorted(in_dir - in_meta)[:5]]}"
         if in_dir - in_meta else ""))
    P(f"  metadata row but no image folder   : {len(in_meta - in_dir)}"
      + (f"  e.g. {[f'UCSF-PDGM-{n:04d}' for n in sorted(in_meta - in_dir)[:5]]}"
         if in_meta - in_dir else ""))

    P("\n  IDH mapping (raw value -> label, status, n):")
    for (raw, lab, st), n in sorted(raw_seen["idh"].items(),
                                    key=lambda kv: -kv[1]):
        P(f"      {raw!r:<30} -> {lab:>2}  {st:<9} n={n}")
    P("  1p/19q mapping (raw value -> label, status, n):")
    for (raw, lab, st), n in sorted(raw_seen["codel"].items(),
                                    key=lambda kv: -kv[1]):
        P(f"      {raw!r:<30} -> {lab:>2}  {st:<9} n={n}")
    unm = [k for k in list(raw_seen["idh"]) + list(raw_seen["codel"])
           if k[2] in ("UNMAPPED", "ambiguous")]
    if unm:
        P("  [WARN] some values are UNMAPPED/ambiguous (set to -1). Check them;"
          " add IDH_OVERRIDES / CODEL_OVERRIDES at the top if they should map.")
    P("  WHO grade values: " + str(dict(raw_seen["grade"])))
    P("  Diagnoses (WHO 2021):")
    for dx, n in raw_seen["dx"].most_common():
        P(f"      {n:>4}  {dx}")
    if conflicts:
        P(f"  [WARN] {len(conflicts)} label/diagnosis conflicts:")
        for num, msg in conflicts[:15]:
            P(f"      UCSF-PDGM-{num:04d}: {msg}")

    # ── file availability over ALL folders ───────────────────────────────
    P("\n  ── File availability (all patients) ──")
    have, miss_ex = Counter(), defaultdict(list)
    for num, folder in exams.items():
        p = case_paths(a.src, folder, a.use_bias)
        for k, v in p.items():
            if v:
                have[k] += 1
            else:
                miss_ex[k].append(folder)
    for k in MODALITY_NAMES + ["MASK", "SEG"]:
        P(f"    {k:<6} {have[k]:>4} / {len(exams)}"
          + (f"   missing e.g. {miss_ex[k][:3]}" if miss_ex[k] else ""))
    P(f"    using {'*_bias' if a.use_bias else 'plain (non-bias)'} images")

    # ── orientation references ───────────────────────────────────────────
    P("\n  ── Orientation ──")
    ref = resolve_ref_nifti(a.ref_nifti)
    if a.target_axcodes:
        P(f"    target axis codes (forced) : {a.target_axcodes}")
    elif ref:
        P(f"    UTSW reference             : {ref}")
        P(f"    target axis codes          : {axcodes_of(ref)}")
    else:
        P(f"    [WARN] no orientation reference found at {a.ref_nifti}. Give")
        P(f"           --ref-nifti <UTSW brain_flair.nii.gz> or "
          f"--target-axcodes LPS")
        ok = False
    egd = resolve_ref_nifti(EGD_REF_DIR)
    if egd:
        P(f"    EGD file (info only)       : {axcodes_of(egd)}  ({egd})")

    # ── sample geometry ──────────────────────────────────────────────────
    P(f"\n  ── Geometry (first {a.n_inspect} patients) ──")
    shapes, zooms, codes, labs = Counter(), Counter(), Counter(), Counter()
    grid_bad, stripped = 0, []
    for num, folder in list(exams.items())[:a.n_inspect]:
        p = case_paths(a.src, folder, a.use_bias)
        if not all(p.values()):
            continue
        imgs = {k: nib.load(v) for k, v in p.items()}
        sh = {im.shape[:3] for im in imgs.values()}
        if len(sh) > 1:
            grid_bad += 1
        shapes[imgs["FLAIR"].shape[:3]] += 1
        zooms[tuple(round(float(z), 2) for z in imgs["FLAIR"].header.get_zooms()[:3])] += 1
        codes["".join(nib.aff2axcodes(imgs["FLAIR"].affine))] += 1
        labs[tuple(sorted(np.unique(np.asarray(imgs["SEG"].dataobj)
                                    .astype(np.int16)).tolist()))] += 1
        fl = np.asarray(imgs["FLAIR"].dataobj)
        bm = np.asarray(imgs["MASK"].dataobj) > 0.5
        stripped.append(float(((fl != 0) & ~bm).sum()) /
                        max(float((fl != 0).sum()), 1))
    P(f"    shapes      : {dict(shapes)}")
    P(f"    voxel sizes : {dict(zooms)}")
    P(f"    axis codes  : {dict(codes)}")
    P(f"    seg labels  : {dict(labs)}")
    if stripped:
        P(f"    FLAIR non-zero voxels outside brain mask: "
          f"median {np.median(stripped)*100:.1f}%  "
          f"({'already skull-stripped' if np.median(stripped) < 0.01 else 'NOT stripped — mask will be applied'})")
    if grid_bad:
        P(f"    [WARN] {grid_bad} sampled patients: images/mask/seg on "
          f"different grids")
        ok = False
    if any(abs(z - 1) > 0.01 for zz in zooms for z in zz):
        P("    [note] not 1 mm isotropic -> resampled (linear images, "
          "nearest mask/seg)")
    bad_lab = {l for t in labs for l in t} - EXPECTED_SEG_LABELS
    if bad_lab:
        P(f"    [WARN] unexpected segmentation labels {sorted(bad_lab)} — "
          f"WT (any non-zero) still valid; check before scoring TC/ET")

    P("\n" + "=" * 78)
    P(f"  INSPECTION {'PASSED' if ok else 'FOUND PROBLEMS'}")
    P("=" * 78)
    return ok, ref


# ═════════════════════════════════════════════════════════════════════════════
# 5. AUDIT + VISUAL QC
# ═════════════════════════════════════════════════════════════════════════════
def write_audit(df, excluded, path):
    L = []
    A = L.append
    A("=" * 78)
    A("  UCSF-PDGM LABEL AVAILABILITY AUDIT")
    A("=" * 78)
    A(f"  Patients written : {len(df)}")
    for reason, n in Counter(e["reason"].split(":")[0]
                             for e in excluded).items():
        A(f"  Excluded         : {n:>4}  ({reason})")
    A("")
    A("  Encodings (identical to EGD labels.csv):")
    A("    idh 1 = mutant | codel_1p19q 1 = codeleted (measured only) |")
    A("    codel_1p19q_dx = measured, else WHO-2021 diagnosis |")
    A("    grade_bin_brats 1 = LGG (WHO 2-3), 0 = HGG (WHO 4)")
    A("")
    A(f"  {'task':<20}{'labelled':>10}{'pct':>8}   class counts [0, 1]")
    for task in ("idh", "codel_1p19q", "codel_1p19q_dx", "grade_bin_brats",
                 "grade_bin_clinical"):
        v = df[task].values.astype(int)
        lab = v[v >= 0]
        cnt = np.bincount(lab, minlength=2).tolist() if len(lab) else [0, 0]
        A(f"  {task:<20}{len(lab):>10}{100*len(lab)/max(len(df),1):>7.1f}%"
          f"   {cnt}")
    A("")
    A("  WHO grade: " + str(df["grade_who"].value_counts().sort_index()
                            .to_dict()))
    sub = df[df.idh >= 0]
    A("  1p/19q tested rate by IDH status:")
    for v, n in ((0, "IDH wildtype"), (1, "IDH mutant")):
        g = sub[sub.idh == v]
        t = int((g.codel_1p19q >= 0).sum())
        A(f"    {n:<13} n={len(g):>4}  tested {t:>4} "
          f"({100*t/max(len(g),1):.1f}%)")
    A("")
    A("  QC:")
    A(f"    tumour fully inside the 128^3 crop : "
      f"{int((df.wt_kept_frac >= 0.999).sum())} / {len(df)}")
    low = df[df.wt_kept_frac < 0.95]
    A(f"    < 95% of tumour kept               : {len(low)}"
      + (f"  {low.patient_id.tolist()[:10]}" if len(low) else ""))
    A(f"    brain bbox larger than 128 on any axis : "
      f"{int(df.brain_bbox.apply(lambda s: max(map(int, s.split('x'))) > 128).sum())}")
    A(f"    unexpected seg labels                  : "
      f"{int((df.unexpected_seg_labels.astype(str).str.len() > 0).sum())}")
    A(f"    in BraTS 2021 (brats21_id present)      : "
      f"{int((df.brats21_id.astype(str).str.len() > 0).sum())}")
    A("    final non-zero mean per channel (EGD signature +0.03..+0.08):")
    for n in MODALITY_NAMES:
        c = df[f"mean_nz_{n}"]
        A(f"      {n:<6} {c.mean():+.3f} ± {c.std():.3f}")
    A("=" * 78)
    txt = "\n".join(L)
    with open(path, "w") as f:
        f.write(txt + "\n")
    print("\n" + txt)


def ref_intensity(dirs, n=20):
    out = {}
    for name, d in dirs.items():
        d = to_local(d)
        files = sorted(glob.glob(os.path.join(d, "*.npz")))[:n] if d else []
        if not files:
            continue
        vals = defaultdict(list)
        for f in files:
            x = np.load(f)["x"]
            for i, m in enumerate(MODALITY_NAMES):
                nz = x[i][x[i] != 0]
                if nz.size:
                    vals[m].append(float(nz.mean()))
        out[name] = {m: (np.mean(v), np.std(v)) for m, v in vals.items()}
    return out


def qc_figure(out_dir, pids, ref_dirs, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [qc] matplotlib missing — figure skipped")
        return
    rows = []
    for name, d in ref_dirs.items():
        d = to_local(d)
        files = sorted(glob.glob(os.path.join(d, "*.npz"))) if d else []
        if files:
            rows.append((f"{name} (training cohort)", files[0]))
    for pid in pids:
        rows.append((f"UCSF {pid}", os.path.join(out_dir, "cases",
                                                 f"{pid}.npz")))
    if not rows:
        return
    fig, ax = plt.subplots(len(rows), 6, figsize=(13, 2.3 * len(rows)))
    ax = np.atleast_2d(ax)
    # identical display transform for every row: differences you see are
    # differences in the arrays the model receives
    for r, (title, f) in enumerate(rows):
        z = np.load(f)
        x, s = z["x"], z["seg"]
        for c, (ch, axis) in enumerate([(0, 0), (0, 1), (0, 2),
                                        (1, 0), (1, 1), (1, 2)]):
            sl = [slice(None)] * 3
            sl[axis] = 64
            im = np.rot90(x[ch][tuple(sl)])
            sg = np.rot90(s[tuple(sl)])
            ax[r, c].imshow(im, cmap="gray", vmin=-2, vmax=4)
            if sg.any():
                ax[r, c].contour(sg, levels=[0.5], colors="r", linewidths=0.6)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(f"{MODALITY_NAMES[ch]}  axis{axis}=64",
                                   fontsize=8)
        ax[r, 0].set_ylabel(title, fontsize=8)
    fig.suptitle("Model-input arrays: UCSF must show the SAME anatomy "
                 "orientation per column as UTSW/EGD", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  [qc] {path}")


# ═════════════════════════════════════════════════════════════════════════════
# 6. BUILD
# ═════════════════════════════════════════════════════════════════════════════
def build(a, exams, dups, meta_rows, target):
    os.makedirs(os.path.join(a.out, "cases"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "qc"), exist_ok=True)
    excluded = list(dups)
    jobs, qcs = [], {}
    for num, folder in exams.items():
        pid = f"UCSF-PDGM-{num:04d}"
        if num not in meta_rows:
            excluded.append({"folder": folder, "patient_num": num,
                             "reason": "no metadata row"})
            continue
        p = case_paths(a.src, folder, a.use_bias)
        absent = [k for k, v in p.items() if v is None]
        if absent:
            excluded.append({"folder": folder, "patient_num": num,
                             "reason": f"missing file: {absent}"})
            continue
        npz = os.path.join(a.out, "cases", f"{pid}.npz")
        qcj = os.path.join(a.out, "qc", f"{pid}.json")
        if not a.overwrite and os.path.exists(npz) and os.path.exists(qcj):
            with open(qcj) as f:
                qcs[pid] = json.load(f)
            continue
        jobs.append({"pid": pid, "folder": folder, "paths": p, "out_dir": a.out,
                     "target_axcodes": target, "save_full": not a.no_seg_full})
    if a.limit:
        jobs = jobs[:max(0, a.limit - len(qcs))]
    print(f"\n  BUILD: {len(jobs)} to process, {len(qcs)} already done "
          f"(resume), {len(excluded)} excluded so far")

    failed = []

    def _done(i, pid, res, err):
        if err is None:
            qcs[pid] = res
        else:
            failed.append({"folder": pid, "patient_num": int(pid[-4:]),
                           "reason": f"processing error: {err}"})
            print(f"  [ERROR] {pid}: {err}")
        if (i + 1) % 25 == 0 or i + 1 == len(jobs):
            print(f"    [{i+1}/{len(jobs)}] ok={len(qcs)} failed={len(failed)}",
                  flush=True)

    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            fut = {ex.submit(process_case, j): j["pid"] for j in jobs}
            for i, f in enumerate(as_completed(fut)):
                try:
                    _done(i, fut[f], f.result(), None)
                except Exception as e:
                    _done(i, fut[f], None, repr(e))
    else:
        for i, j in enumerate(jobs):
            try:
                _done(i, j["pid"], process_case(j), None)
            except Exception as e:
                traceback.print_exc()
                _done(i, j["pid"], None, repr(e))
    excluded += failed

    rows = []
    for pid, qc in sorted(qcs.items()):
        rows.append({"patient_id": pid, **meta_rows[int(pid[-4:])], **qc})
    df = pd.DataFrame(rows)
    if df.empty:
        print("  nothing written")
        return
    first = ["patient_id", "idh", "codel_1p19q", "codel_1p19q_dx", "grade_who",
             "grade4", "grade_bin", "grade_bin_clinical", "grade_bin_brats",
             "age", "sex", "observer", "manufacturer", "system", "field",
             "vol_wt"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(os.path.join(a.out, "labels.csv"), index=False)
    pd.DataFrame(excluded, columns=["folder", "patient_num", "reason"]).to_csv(
        os.path.join(a.out, "excluded.csv"), index=False)
    write_audit(df, excluded, os.path.join(a.out, "label_audit.txt"))

    refs = ref_intensity(REF_NPZ_DIRS)
    if refs:
        print("\n  Intensity signature, non-zero mean per channel "
              "(UCSF should sit near the training cohorts):")
        print("    cohort  " + "".join(f"{m:>16}" for m in MODALITY_NAMES))
        for name, d in list(refs.items()) + [("UCSF", {
                m: (df[f"mean_nz_{m}"].mean(), df[f"mean_nz_{m}"].std())
                for m in MODALITY_NAMES})]:
            print(f"    {name:<8}" + "".join(
                f"{d[m][0]:>+9.3f}±{d[m][1]:.3f}" if m in d else f"{'-':>16}"
                for m in MODALITY_NAMES))
    qc_figure(a.out, df.patient_id.tolist()[:3], REF_NPZ_DIRS,
              os.path.join(a.out, "qc_orientation.png"))
    print(f"\n  wrote {len(df)} cases -> {a.out}/cases/   labels -> "
          f"{a.out}/labels.csv")


# ═════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--src", default=SRC_DIR)
    ap.add_argument("--meta", default=META_CSV)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--ref-nifti", default=REF_NIFTI,
                    help="UTSW FeTS brain_flair.nii.gz (or its folder) whose "
                         "axis codes the UCSF arrays are reoriented to")
    ap.add_argument("--target-axcodes", default="LPS",
                    help="force axis codes, e.g. LPS (overrides --ref-nifti)")
    ap.add_argument("--no-reorient", action="store_true",
                    help="keep UCSF native orientation (not recommended)")
    ap.add_argument("--use-bias", action="store_true",
                    help="use the *_bias images instead of the plain ones")
    ap.add_argument("--no-seg-full", action="store_true",
                    help="do not store raw sub-region labels")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-inspect", type=int, default=N_INSPECT)
    a = ap.parse_args()
    a.src, a.meta, a.out = to_local(a.src), to_local(a.meta), a.out
    a.target_axcodes = a.target_axcodes.upper() if a.target_axcodes else None

    if not os.path.isdir(a.src):
        print(f"ERROR: SRC_DIR not found: {a.src}")
        sys.exit(1)
    if not os.path.isfile(a.meta):
        print(f"ERROR: metadata CSV not found: {a.meta}")
        sys.exit(1)

    exams, dups = list_exams(a.src)
    if not exams:
        print(f"ERROR: no UCSF-PDGM-*_nifti folders in {a.src}. First "
              f"entries: {sorted(os.listdir(a.src))[:10]}")
        sys.exit(1)
    meta_rows, cols, raw_seen, conflicts, notes = load_metadata(a.meta)
    ok, ref = inspect(a, exams, dups, meta_rows,
                      (cols, raw_seen, conflicts, notes))

    if a.no_reorient:
        target = None
    else:
        target = a.target_axcodes or (axcodes_of(ref) if ref else None)
    if not a.build:
        print("\n  Inspection only. Re-run with --build to write the dataset.")
        return
    if not ok:
        print("\n  Refusing to build: fix the [WARN] items above first.")
        sys.exit(1)
    print(f"\n  reorienting to: {target or 'native (no reorientation)'}")
    build(a, exams, dups, meta_rows, target)


if __name__ == "__main__":
    main()
