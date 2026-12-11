# Segmentation-Guided Glioma Molecular Profiling from MRI with Missing Sequences

Code of the paper *Segmentation-Guided Glioma Molecular Profiling from MRI with Missing Sequences*
(submitted to Medical Image Analysis).

**Stage 1 (modified MMTSeg).** Segments the whole tumor (WT), tumor core (TC) and enhancing tumor (ET)
from any nonempty subset of FLAIR, T1ce, T1 and T2 (15 subsets). It is trained on BraTS 2018 and then
frozen.

**Stage 2 (LS-MTCN).** Predicts IDH mutation, 1p/19q codeletion and WHO grade 2–3 vs 4.
- A deep head reads the frozen features and the predicted tumor maps.
- A logistic stacker combines the head's log-odds with 31 statistics measured inside the predicted masks
  (WT, ET and WT minus ET). The same extractor serves EGD, UTSW and UCSF-PDGM.
- One stacker serves all 15 subsets. Statistics of an absent sequence are missing and contribute nothing.

Every step starts from the raw images of the five public datasets. The scripts are the ones that
produced the reported results. They are changed only where `provenance/` records it, mainly path
settings.

## Repository layout

```
configs/paths.env.example   every input and output path (copy to configs/paths.env)
run/                        the pipeline, one numbered script per stage; run_all.sh runs them all
  from_paper_data.sh        Stage-2 tables, statistics and figures on a CPU from the paper_data bundle
src/core/                   modules shared by the stages (backbone, data, heads, configuration)
src/stage0_preprocess/      raw images -> model inputs, one script per cohort + preprocess.py
src/stage1_segmentation/    backbone training, segmentation evaluation of all cohorts, ablation
src/stage2_inputs/          patient splits, frozen-backbone feature caches, the 31 statistics
src/stage3_heads/           held-out split, heads (CV, held-out, UCSF-PDGM), stacker, ablation arms
src/stage4_analysis/        robustness, cohort controls, comparisons, statistical tests, check
src/stage5_figures/         figures
src/baselines/              the five re-implemented comparison methods
splits/                     patient lists of the reported runs (to check a re-run)
docs/                       DATA.md (datasets), PAPER_MAP.md (every table and figure -> code, file)
provenance/                 source and checksum of every file, and the patches applied
```

## Setup

- Python 3.10 or later.
- A CUDA GPU for stages 1–3, the baselines and the Grad-CAM and segmentation figures. The
  analyses and the other figures run on a CPU.

```bash
pip install -r requirements.txt
pip install mamba-ssm==2.3.2.post1 --no-build-isolation     # after torch; needs the CUDA toolkit
cp configs/paths.env.example configs/paths.env              # set RAW_ROOT and WORK_ROOT
run/00_check_setup.sh                                        # paths, packages, GPU, compilation
```

Download the datasets as described in [docs/DATA.md](docs/DATA.md).

## Reproducing the results

### 1. Full pipeline (GPU)

```bash
run/run_all.sh
```

`run_all.sh` runs the steps below in order. Each step can also be run alone. Long steps resume where
they stopped. The dispatchers (`preprocess.py`, `eval_segmentation.py`, `build_inputs.py`) take
`--dataset <name>` and `--dry-run`, which prints the commands without running them.

| step | what it does | paper |
|---|---|---|
| `01_preprocess.sh [cohort]` | BraTS 2018, EGD, UTSW, UPenn-GBM, UCSF-PDGM -> arrays | Section 3.2, Table 1 |
| `02_train_backbone.sh` | modified MMTSeg, 1,000 epochs on BraTS 2018. Skip it if `$BACKBONE_CKPT` exists | Section 3.4 |
| `03_segmentation_eval.sh [cohort] [--ablation]` | 15 subsets: BraTS 2018 test, zero-shot EGD, UPenn-GBM, UTSW. `--ablation` adds the 100-epoch Stage-1 ablation | Tables 4, 5 |
| `04_stage2_inputs.sh` | splits, feature caches, the 31 statistics of every cohort, blinding check | Table 2 |
| `05_heldout_split.sh` | the 140 held-out patients, carved once with seed 42 | Table 1 |
| `06_heads.sh` | CV on 411 development patients, held-out evaluation, UCSF-PDGM, stacker | Tables 6, 7 |
| `08_baselines.sh [method]` | GMMAS, RISEN, SSL-MISS-Net, Wu et al., PS-Net on the same patients | Tables 7, 12 |
| `07_analysis.sh` | ablation, robustness, controls, comparisons, CIs, statistical tests | Tables 6, 7, 9–12 |
| `09_figures.sh` | Figs. 4–12 (Figs. 1–3 are drawn schematics) | Figs. 4–12 |
| `10_check_against_paper.sh` | compares this run with the numbers printed in the paper | — |

Most GPU time goes to Stage 1 (about 4–5 days on one T4-class GPU), the CV of 14 heads × 3 seeds,
and the baselines.

### 2. Check a run against the paper

`run/10_check_against_paper.sh` (`src/stage4_analysis/check_reported.py`) compares the outputs in
`$FINAL_OUT` with the values printed in the paper:
- Mean-15 and ALL4 AUCs with their 95% CIs, held-out and UCSF-PDGM;
- operating points and kappas of Table 6, and the deep head of Table 11;
- 1p/19q within IDH-mutant tumors;
- the proposed row of Table 12.

Each value is listed as match or differ, and the comparison is written to
`$FINAL_OUT/check_against_paper.csv`.

### 3. Stage-2 analyses from the predictions (CPU, about 10 minutes)

`run/07_analysis.sh` writes `$FINAL_OUT/paper_data.zip`. This bundle holds the held-out and UCSF-PDGM
predictions, the stacker inputs, the figure data and the ablation tables. From it, without a GPU or
images:

```bash
run/from_paper_data.sh paper_data.zip rerun/ [$BASELINES_OUT]
```

This recomputes:
- Tables 6, 7, 9–12 and the CIs and subgroup results of Section 4;
- Figs. 6–10 and 12;
- the stacker's development CV;

and ends with the comparison against the paper. Run from the same bundle, every value matches the
printed one, because each analysis is seeded.

Without the baselines' folder:
- Table 7 uses the published baseline AUCs typed into `subset_compare.py`;
- the statistical tests cover the proposed model only.

The bundle contains per-patient labels and predictions of EGD, UTSW and UCSF-PDGM patients, so their
data-use terms apply to sharing it.

## Paper ↔ code

[docs/PAPER_MAP.md](docs/PAPER_MAP.md) maps every table and figure to the script, the run step and
the output file.

## Reproducibility notes

- Every split, fold, bootstrap and permutation is seeded (42; the statistical tests use 2026). Analyses
  run from the same predictions reproduce exactly.
- GPU kernels (convolutions, Mamba's selective scan) are not deterministic. A backbone or head
  retrained from scratch therefore differs slightly, and every later number with it.
- `make_heldout_split.py` prints MATCH or MISMATCH against `splits/heldout_ids.json`. Every
  statistics file is checked for blinding: no value for a sequence absent from the subset.
- Recorded environments:
  - Kaggle T4 (backbone, Stage 2, baselines): Python 3.12, mamba-ssm 2.3.2.post1.
  - Workstation RTX 5050 (preprocessing, segmentation ablation): Python 3.12.14, PyTorch 2.14.0
    (CUDA 13.0).
  - The CPU analyses were checked with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18,
    scikit-learn 1.9 and Matplotlib 3.11.
