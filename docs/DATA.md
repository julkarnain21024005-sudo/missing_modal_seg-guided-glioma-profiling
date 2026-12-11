# Data

All five cohorts are public. Download them yourself under their terms of use (several require a
data use agreement); this repository contains no images, labels or derived arrays. Set the paths
of `configs/paths.env` to the folders below. The preprocessing scripts check the layout and print
what they skip.

| cohort | use in the paper | where | layout expected |
|---|---|---|---|
| BraTS 2018 training set (285 patients) | stage 1 training (199), validation (29), test (57) | CBICA Image Processing Portal, BraTS 2018 data request | `$BRATS2018_RAW/{HGG,LGG}/<id>/<id>_{flair,t1,t1ce,t2,seg}.nii[.gz]`, `survival_data.csv` |
| Erasmus Glioma Database (EGD) | stage 2 development + held-out; zero-shot segmentation | XNAT (Health-RI / BMIA), project EGD, data use agreement | `$EGD_RAW/<EGD-xxxx>/{FLAIR,T1GD,T1,T2,MASK}.nii.gz` + `metadata.json`; `$EGD_BRAIN_MASK` = `METADATA/Brain_mask.nii.gz` |
| UTSW-Glioma | stage 2 development + held-out; zero-shot segmentation | TCIA (Reddy et al., Sci Data 2026) | `$UTSW_RAW/<BTxxxx>/brain_{flair,t1ce,t1,t2}.nii.gz` (FeTS-processed) + `rtumorseg_manual_correction.nii.gz`; metadata TSV `$UTSW_META_TSV` |
| UPenn-GBM | zero-shot segmentation only (160 patients) | TCIA, collection UPENN-GBM | `$UPENN_IMAGES/<id>/<id>_{FLAIR,T1,T1GD,T2}.nii.gz`, `$UPENN_SEGM/<id>_segm.nii.gz`, clinical CSV |
| UCSF-PDGM v5 | external test of the prediction (495 patients) | TCIA, collection UCSF-PDGM | `$UCSF_SRC/UCSF-PDGM-xxxx_nifti/` with `_FLAIR`, `_T1c`, `_T1`, `_T2`, `_brain_segmentation`, `_tumor_segmentation`; `$UCSF_META` |

## Inclusion, as the code applies it

- **BraTS 2018**: all 285 training patients; split 70/10/20 stratified by HGG/LGG with seed 42
  (`brats2018_preprocess.py`).
- **EGD**: patients with all four sequences, `metadata.json` and a **manual** whole-tumor mask
  (`MANUAL_ONLY`; automatic masks skipped): 374 patients. All of them enter the zero-shot
  segmentation evaluation (373 with a usable reference). For stage 2, `build_split()` removes a
  90-patient adaptation pool (label-poor first, seed 42; `ab_config.POOL_TARGET`,
  `POOL_SELECTION`), leaving the 284-patient classification cohort.
- **UTSW**: subjects with a manually refined segmentation on the image grid, all four sequences and
  no undocumented label 5: 357 kept (`utsw_preprocess.py` v3). The segmentation evaluation leaves out
  the two reference masks that `utsw_preprocess.py --diagnose` marks as misregistered (BT0812,
  BT0848): 355. Stage 2 removes a 90-patient adaptation pool in the same way as for EGD, leaving 267.
- **UPenn-GBM**: patients with all four sequences and a segmentation (160).
- **UCSF-PDGM**: one examination per patient (repeat examinations removed), the distributed brain
  mask applied before the common steps: 495 patients.

## Label encodings (every labels.csv)

`idh` 1 = mutant, 0 = wildtype; `codel_1p19q` 1 = codeleted, 0 = intact; `grade_bin_brats`
1 = WHO grade 2–3, 0 = grade 4; −1 = unknown. Positive classes in the paper: IDH-mutant, grade 2–3,
codeleted. For training only, the proposed head treats IDH-wildtype tumors without a 1p/19q result
as non-codeleted; evaluation always uses the recorded labels.

## Patient lists of the reported runs (`splits/`)

`heldout_ids.json` (140), `development_ids.json` (411) and `ucsf_ids.json` (495), taken from the
reported run's `stacker_inputs.npz`. They let a re-run confirm that it rebuilt the same cohorts;
`make_heldout_split.py` prints MATCH or MISMATCH.
