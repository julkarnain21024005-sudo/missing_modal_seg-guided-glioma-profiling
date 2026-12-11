# ════════════════════════════════════════════════════════════════════════════
# BraTS 2018 Preprocessing v2 — MMTSeg Exact Replication
# ════════════════════════════════════════════════════════════════════════════
#
# WHAT CHANGED FROM v1 AND WHY:
# ─────────────────────────────
# v1 (wrong): cropped all volumes to exactly 128³ during preprocessing.
# v2 (correct): saves at full BraTS resolution (240×240×155) after
#   z-score normalisation only — NO spatial cropping here.
#
# The MMTSeg paper explicitly classifies the 128³ sizing as DATA AUGMENTATION:
#   "Randomly crop the spatial resolution to a size of 128×128×128"
#   (Implementation Details, Section IV-C)
#
# Cropping is a random-crop operation that must happen inside the DataLoader
# to provide spatial translation variance (different crop positions on every
# epoch). A static center-crop at preprocessing time collapses all 240³ ×
# crop-position diversity to a single fixed window — which eliminates a core
# regularisation mechanism of the paper.
#
# Paper preprocessing (all that should happen offline):
#   1. Registration          — already done by BraTS dataset
#   2. Skull stripping       — already done by BraTS dataset
#   3. Resampling to 1 mm³  — already done by BraTS dataset
#   4. Z-score normalisation — implemented here
#
# Paper augmentation (all done on-the-fly in the DataLoader):
#   5. Randomly crop to 128×128×128
#   6. Random rotation
#   7. Intensity shifts
#   8. Mirror flipping
#
# Output:
#   OUT_DIR/cases/<patient_id>.npz   → keys: x (4,240,240,155), seg (240,240,155)
#   OUT_DIR/metadata.csv
#   OUT_DIR/split_lists.json
#
# Storage estimate: ~15–20 MB per patient after npz compression
#   (skull-stripped zeros compress extremely well → ~5 GB total for 285 patients)
# ════════════════════════════════════════════════════════════════════════════

import os, gc, json, warnings, traceback
import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# ── Configuration ─────────────────────────────────────────────────────────────
ROOT_DIR = os.environ.get('BRATS2018_RAW', 'MICCAI_BraTS_2018_Data_Training')   # HGG/, LGG/, survival_data.csv
OUT_DIR  = os.environ.get('BRATS_PRE', 'mmtseg_preprocessed_v2')
SEED     = 42
VAL_FRAC = 0.10
TEST_FRAC = 0.20

# Modality order — matches MMTSeg: M = {FLAIR, T1ce, T1, T2}
MODALITY_KEYS  = ['flair', 't1ce', 't1', 't2']
MODALITY_NAMES = ['FLAIR', 'T1ce', 'T1', 'T2']

# BraTS 2018 label set
VALID_LABEL_SET = frozenset([0, 1, 2, 4])

# Native BraTS volume size (unchanged after registration + resampling)
NATIVE_SIZE = (240, 240, 155)

os.makedirs(os.path.join(OUT_DIR, 'cases'), exist_ok=True)

# ── Load survival CSV (unchanged) ─────────────────────────────────────────────
def load_survival_csv(path):
    if not os.path.exists(path):
        print(f'  ⚠  survival_data.csv not found at {path}')
        return None
    for sep in [',', r'\s+']:
        try:
            df = pd.read_csv(path, sep=sep, engine='python')
            if df.shape[1] >= 3:
                break
        except Exception:
            continue
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    rename_map = {}
    for c in df.columns:
        if 'brats' in c or 'id' in c: rename_map[c] = 'patient_id'
        elif c == 'age':              rename_map[c] = 'age'
        elif 'survival' in c:        rename_map[c] = 'survival_days'
        elif 'resect' in c:          rename_map[c] = 'resection'
    df = df.rename(columns=rename_map)
    df['patient_id'] = df['patient_id'].astype(str).str.strip()
    for col in ['age', 'survival_days']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    print(f'  Loaded survival CSV: {len(df)} rows')
    return df

surv_df = load_survival_csv(os.path.join(ROOT_DIR, 'survival_data.csv'))

# ── Patient discovery (unchanged) ─────────────────────────────────────────────
def scan_patients(root_dir):
    required = MODALITY_KEYS + ['seg']
    records  = []
    for grade_str, grade_int in [('HGG', 0), ('LGG', 1)]:
        grade_dir = os.path.join(root_dir, grade_str)
        if not os.path.isdir(grade_dir):
            print(f'  ⚠  {grade_dir} not found — skipping')
            continue
        for pid in sorted(os.listdir(grade_dir)):
            pdir = os.path.join(grade_dir, pid)
            if not os.path.isdir(pdir):
                continue
            all_present = all(
                os.path.exists(os.path.join(pdir, f'{pid}_{m}.nii')) or
                os.path.exists(os.path.join(pdir, f'{pid}_{m}.nii.gz'))
                for m in required)
            if all_present:
                records.append({'patient_id': pid, 'grade': grade_int,
                                'grade_str': grade_str, 'dir_path': pdir})
    return records

print('\nScanning patient directories …')
patients = scan_patients(ROOT_DIR)
print(f'  Found {len(patients)} patients  '
      f'(HGG={sum(1 for p in patients if p["grade"]==0)}, '
      f'LGG={sum(1 for p in patients if p["grade"]==1)})')

# ── NIfTI loader ──────────────────────────────────────────────────────────────
def load_nii(stem: str) -> np.ndarray:
    for ext in ('.nii', '.nii.gz'):
        fpath = stem + ext
        if os.path.exists(fpath):
            return nib.load(fpath).get_fdata(dtype=np.float32)
    raise FileNotFoundError(f'NIfTI not found: {stem}[.nii|.nii.gz]')

# ── Z-score normalisation (non-zero brain voxels only) ────────────────────────
def zscore_normalise(volume: np.ndarray) -> np.ndarray:
    """
    Matches paper: 'Z-score normalization on the input MRI image'.
    Background (skull-stripped zeros) stays exactly 0.
    """
    mask = volume > 0
    if mask.sum() == 0:
        return volume.copy()
    mu  = float(volume[mask].mean())
    std = float(volume[mask].std())
    if std < 1e-8:
        std = 1.0
    return np.where(mask, (volume - mu) / std, 0.0).astype(np.float32)

# ── Main preprocessing loop ───────────────────────────────────────────────────
#
#  The ONLY spatial operation is loading the native 240×240×155 volume.
#  We save at NATIVE_SIZE — no cropping, no resizing.
#  Random 128³ crops happen in the DataLoader (see mmtseg_brats2018_v2.py).

metadata_rows = []
failed_rows   = []

print(f'\nPreprocessing {len(patients)} patients …')
print(f'  Saving at native BraTS resolution {NATIVE_SIZE} (no spatial crop)')
print(f'  Output → {OUT_DIR}/cases/\n')

for pat in tqdm(patients, desc='Patients'):
    pid   = pat['patient_id']
    pdir  = pat['dir_path']
    grade = pat['grade']

    try:
        # ── 1. Load and z-score normalise each modality (FLAIR, T1ce, T1, T2) ──
        mod_vols = []
        for mod_key in MODALITY_KEYS:
            raw = load_nii(os.path.join(pdir, f'{pid}_{mod_key}'))
            mod_vols.append(zscore_normalise(raw))
            del raw
        vols = np.stack(mod_vols, axis=0)    # (4, 240, 240, 155)
        del mod_vols

        # ── 2. Load segmentation (keep raw labels {0, 1, 2, 4}) ──────────────
        seg = load_nii(os.path.join(pdir, f'{pid}_seg')).astype(np.uint8)

        # Sanity-check labels
        unexpected = set(np.unique(seg).tolist()) - VALID_LABEL_SET
        if unexpected:
            print(f'\n  ⚠  {pid}: unexpected labels {unexpected} — zeroing')
            seg = np.where(np.isin(seg, [0, 1, 2, 4]), seg, 0).astype(np.uint8)

        # ── 3. Verify shapes ──────────────────────────────────────────────────
        assert vols.shape == (4, *NATIVE_SIZE), \
            f'Unexpected volume shape: {vols.shape}'
        assert seg.shape  == NATIVE_SIZE, \
            f'Unexpected seg shape: {seg.shape}'

        # ── 4. Save  ──────────────────────────────────────────────────────────
        #    x   : (4, 240, 240, 155)  float32  — modality order [FLAIR,T1ce,T1,T2]
        #    seg : (240, 240, 155)     uint8    — labels {0,1,2,4}
        out_path = os.path.join(OUT_DIR, 'cases', f'{pid}.npz')
        np.savez_compressed(out_path, x=vols, seg=seg)

        # ── 5. Collect metadata ───────────────────────────────────────────────
        wt = int((seg > 0).sum())
        tc = int(np.isin(seg, [1, 4]).sum())
        et = int((seg == 4).sum())

        age = surv_days = -1.0
        resection = 'NA'
        if surv_df is not None:
            row = surv_df[surv_df['patient_id'] == pid]
            if len(row):
                r = row.iloc[0]
                age       = float(r['age'])          if pd.notna(r.get('age',           np.nan)) else -1.0
                surv_days = float(r['survival_days']) if pd.notna(r.get('survival_days', np.nan)) else -1.0
                resection = str(r.get('resection', 'NA'))

        metadata_rows.append({
            'patient_id':    pid,
            'grade':         grade,
            'grade_str':     pat['grade_str'],
            'age':           round(age, 4),
            'survival_days': surv_days,
            'resection':     resection,
            'vol_wt':        wt,
            'vol_tc':        tc,
            'vol_et':        et,
        })

        del vols, seg
        gc.collect()

    except Exception as exc:
        print(f'\n  [ERROR] {pid}: {exc}')
        traceback.print_exc()
        failed_rows.append({'patient_id': pid, 'error': str(exc)})
        gc.collect()

print(f'\n  Completed: {len(metadata_rows)} / {len(patients)}'
      f'   Failed: {len(failed_rows)}')
if failed_rows:
    pd.DataFrame(failed_rows).to_csv(
        os.path.join(OUT_DIR, 'failed.csv'), index=False)

# ── Stratified splits (unchanged logic) ──────────────────────────────────────
meta_df  = pd.DataFrame(metadata_rows)
ids_all  = meta_df['patient_id'].tolist()
grds_all = meta_df['grade'].tolist()

val_over_tv = VAL_FRAC / (1.0 - TEST_FRAC)
ids_tv, ids_test, grd_tv, _ = train_test_split(
    ids_all, grds_all, test_size=TEST_FRAC,
    stratify=grds_all, random_state=SEED)
ids_train, ids_val = train_test_split(
    ids_tv, test_size=val_over_tv,
    stratify=grd_tv, random_state=SEED)

split_map = {pid: 'train' for pid in ids_train}
split_map.update({pid: 'val' for pid in ids_val})
split_map.update({pid: 'test' for pid in ids_test})
meta_df['split'] = meta_df['patient_id'].map(split_map)

print('\nSplit summary:')
print(f"  {'Split':<8}  {'N':>5}  {'HGG':>6}  {'LGG':>6}")
print(f"  {'─'*8}  {'─'*5}  {'─'*6}  {'─'*6}")
for split in ['train', 'val', 'test']:
    sub = meta_df[meta_df['split'] == split]
    print(f"  {split:<8}  {len(sub):>5}  "
          f"{int((sub['grade']==0).sum()):>6}  "
          f"{int((sub['grade']==1).sum()):>6}")

# ── Save metadata and split lists ─────────────────────────────────────────────
meta_df.to_csv(os.path.join(OUT_DIR, 'metadata.csv'), index=False)

splits_json = {'train': ids_train, 'val': ids_val, 'test': ids_test}
with open(os.path.join(OUT_DIR, 'split_lists.json'), 'w') as f:
    json.dump(splits_json, f, indent=2)

# ── Disk usage estimate ────────────────────────────────────────────────────────
npz_files = list(Path(os.path.join(OUT_DIR, 'cases')).glob('*.npz'))
total_mb   = sum(f.stat().st_size for f in npz_files) / 1e6
print(f'\n  .npz files: {len(npz_files)}   Disk: {total_mb:.0f} MB  '
      f'({total_mb/1024:.1f} GB)')

# ── Final verification (5 random samples) ────────────────────────────────────
print('\nVerifying 5 random samples …')
for pid in meta_df['patient_id'].sample(5, random_state=SEED).tolist():
    d = np.load(os.path.join(OUT_DIR, 'cases', f'{pid}.npz'))
    xs, ss = d['x'].shape, d['seg'].shape
    ok = (xs == (4, *NATIVE_SIZE)) and (ss == NATIVE_SIZE)
    print(f"  {'✓' if ok else '✗'}  {pid:<40}  x={xs}  seg={ss}")

print(f'\n{"═"*65}')
print(f'  Preprocessing v2 complete — output: {OUT_DIR}/')
print(f'  Volume shape : (4, 240, 240, 155) — FULL BraTS RESOLUTION')
print(f'  Modality order: {MODALITY_NAMES}')
print(f'  Random 128³ crop + rotation + flip → in DataLoader (v2 model script)')
print(f'{"═"*65}')
