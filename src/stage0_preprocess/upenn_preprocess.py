import os, gc, json, glob, re, warnings
import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ── Configuration ─────────────────────────────────────────────────────────────
IMAGES_DIR = os.environ.get("UPENN_IMAGES", "images_structural")
SEG_DIR    = os.environ.get("UPENN_SEGM", "images_segm")
CSV_PATH   = os.environ.get("UPENN_CLINICAL", "UPENN-GBM_clinical_info_v2.1.csv")
OUT_DIR    = os.environ.get("UPENN_PRE", "UPENN_Preprocessed_v2")

os.makedirs(os.path.join(OUT_DIR, 'cases'), exist_ok=True)

# ── Utilities ─────────────────────────────────────────────────────────────────
def load_nifti(path):
    return nib.load(path).get_fdata().astype(np.float32)

def zscore_normalize(volume):
    """Z-score normalize non-zero brain voxels only. Background stays 0."""
    mask = volume > 0
    if np.sum(mask) == 0:
        return volume
    mean = volume[mask].mean()
    std = volume[mask].std()
    if std < 1e-8:
        std = 1.0
    return np.where(mask, (volume - mean) / std, 0.0).astype(np.float32)

# ── Patient Discovery ────────────────────────────────────────────────────────
def collect_upenn_patients(images_dir, seg_dir):
    print("Scanning UPENN patient directories …")
    records = []
    patient_folders = sorted(os.listdir(images_dir))
    
    for patient in patient_folders:
        pdir = os.path.join(images_dir, patient)
        if not os.path.isdir(pdir):
            continue
            
        # UPENN modality file discovery
        flair = glob.glob(os.path.join(pdir, "*FLAIR.nii*"))
        t1    = glob.glob(os.path.join(pdir, "*T1.nii*"))
        t1gd  = glob.glob(os.path.join(pdir, "*T1GD.nii*"))
        t2    = glob.glob(os.path.join(pdir, "*T2.nii*"))
        
        if not all([flair, t1, t1gd, t2]):
            continue
            
        # Match segmentation file
        base_id = patient.split("_")[0] # e.g., UPENN-GBM-00002
        seg_pattern = os.path.join(seg_dir, f"{base_id}*_segm.nii*")
        seg_files = glob.glob(seg_pattern)
        
        if not seg_files:
            continue
            
        records.append((patient, flair[0], t1gd[0], t1[0], t2[0], seg_files[0]))
        
    print(f"Found {len(records)} valid patients with images and segmentations.")
    return records

# ── Main Preprocessing Loop ──────────────────────────────────────────────────
def main():
    all_records = collect_upenn_patients(IMAGES_DIR, SEG_DIR)
    if not all_records:
        print("ERROR: No valid patients found.")
        return
        
    print(f"\nPreprocessing {len(all_records)} patients …")
    print(f"  Saving at native UPENN resolution (NO spatial cropping or resizing)")
    print(f"  Output → {OUT_DIR}/cases/\n")
    
    test_ids = []
    
    for patient, f_path, t1gd_path, t1_path, t2_path, seg_path in tqdm(all_records, desc="Patients"):
        try:
            # 1. Load and Z-score normalize. 
            # MUST match MMTSeg training order: [FLAIR, T1ce, T1, T2]
            # UPENN T1GD is equivalent to BraTS T1ce
            flair_vol = zscore_normalize(load_nifti(f_path))
            t1ce_vol  = zscore_normalize(load_nifti(t1gd_path))
            t1_vol    = zscore_normalize(load_nifti(t1_path))
            t2_vol    = zscore_normalize(load_nifti(t2_path))
            
            # Stack to (4, H, W, D)
            vols = np.stack([flair_vol, t1ce_vol, t1_vol, t2_vol], axis=0)
            
            # 2. Load segmentation
            seg = load_nifti(seg_path).astype(np.uint8)
            
            # 3. Remap UPENN labels to BraTS 2018 labels
            # UPENN: 1=Necrosis, 2=Edema, 3=Enhancing
            # BraTS: 1=Necrosis, 2=Edema, 4=Enhancing
            if 3 in np.unique(seg) and 4 not in np.unique(seg):
                seg[seg == 3] = 4
                
            # 4. Save
            out_path = os.path.join(OUT_DIR, 'cases', f'{patient}.npz')
            np.savez_compressed(out_path, x=vols, seg=seg)
            test_ids.append(patient)
            
            del vols, seg, flair_vol, t1ce_vol, t1_vol, t2_vol
            gc.collect()
            
        except Exception as exc:
            print(f"\n  [ERROR] {patient}: {exc}")
            gc.collect()

    # 5. Create dummy split_lists.json (all patients go to 'test' for unseen eval)
    splits_json = {'train': [], 'val': [], 'test': test_ids}
    with open(os.path.join(OUT_DIR, 'split_lists.json'), 'w') as f:
        json.dump(splits_json, f, indent=2)
        
    print(f"\n✓ Preprocessing complete. {len(test_ids)} patients saved to {OUT_DIR}/cases/")

if __name__ == "__main__":
    main()
