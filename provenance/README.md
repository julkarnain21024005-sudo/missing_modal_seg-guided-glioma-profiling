# Provenance

`MANIFEST.csv` lists every file of `src/`. For each file it gives:
- its source: notebook cell, uploaded file, separately kept copy, or written for the release;
- the SHA-1 (first 12 hex digits) of the source text and of the released file;
- the number of patches applied, and a note.

The file kinds are:
- **verbatim**: the released file is the source text, unchanged.
- **patched**: only the replacements in `patches/<file>.diff` were applied. They do the following:
  - set paths from the environment (`configs/paths.env`) instead of Kaggle or local folders;
  - load checkpoints with `weights_only=False` (PyTorch ≥ 2.6);
  - change file names, version strings and docstring examples.

  One patch adds analysis code. In `head_arms_study.py --stage ablation_lock`, the stacker of every
  ablation arm is refitted with the statistics passed to the run. This is the block of
  `patch_ablation_lock.py` that was applied for Table 11.
- **new** / **reconstructed**: see the note of the file.

The sources are:
- `glioma-seg-molc-pred.ipynb` (all code, collected from three notebooks);
- `refit-wt-kaggle.ipynb` (`ab_config.py`);
- the separately kept files named in the manifest.

The release is assembled by a script that applies each patch as an exact string replacement. It stops
if a patch does not match the expected number of times.

## Differences from the collected notebook

| file | in the notebook | in the release |
|---|---|---|
| `core/ab_config.py`, `stage1_segmentation/eval_upenn_external.py` | `BASE_CKPT` and the UPenn-GBM evaluation pointed to an ablation checkpoint | every checkpoint is read from `$BACKBONE_CKPT` (the reported backbone) |
| `stage1_segmentation/eval_egd_external.py` | earlier copy (cell 17), which scores all 374 EGD patients without the Table 5 rules | the scored version: a reference of 1–9 voxels counts as absent, and a patient without a reference is left out (373) |
| `stage1_segmentation/utsw_rescore.py`, `utsw_preprocess.py --diagnose` | not in the notebook | added: Table 5 UTSW rows (355; TC and ET over the 264 enhancing tumors) |
| `stage0_preprocess/utsw_preprocess.py` | v2 | v3 (the build behind the results) |
| `stage0_preprocess/utsw_to_egd_format.py`, UTSW label table | missing | v3 added; `utsw_labels.py` reconstructed (see its header) |
| `stage2_inputs/egd_region_stats.py` | missing | added: the EGD statistics of the reported model, with `region_stats()` copied verbatim from `handcrafted_15_ucsf.py` |
| `stage5_figures/stacked_figures.py` | v1.2 | v1.3 (the version behind the figures) |
| UCSF-PDGM scripts | read UTSW and EGD paths (orientation reference, consistency checks) | v1.2: fixed axis codes (LPS, identical arrays). The optional UTSW checks run only when their paths are passed |
| statistics extractors | saved partial progress under the final file name | progress goes to `<file>.partial.csv` |
| `stage4_analysis/subset_compare.py` | compared with baseline AUCs typed from the published table | `--baseline NAME=<held-out probabilities>` replaces them |
| `core/mmtseg_multitask_heads.py` | two different copies (cells 17 and 24) | cell 24 is the library; the EGD evaluation is a separate file |

## Changes since the first release

- **EGD statistics.** The EGD statistics come from `egd_region_stats.py`, the same extractor as UTSW
  and UCSF-PDGM (31 statistics in every cohort).
- **Scripts removed.** These are no longer used by the reported model: `handcrafted_15_egd.py`,
  `make_egd_wt_stats.py`, `extract_inputs.py`, `all4_diagnostic.py` and
  `run/10_statistics_versions.sh`.
- **Scripts added.**
  - `stat_tests.py` (Table 12, the kappas of Table 6, paired AUC differences);
  - `with_input.py` (Table 7);
  - `check_reported.py` (comparison with the paper);
  - `seg_figures.py` (Fig. 4) and `ablation_figures.py` (Fig. 12);
  - `utsw_rescore.py` (Table 5).
- **Scripts changed.** `head_arms_study.py` refits the ablation arms' stackers. `eval_egd_external.py`
  is replaced by the scored version.
- **New run steps.** `run/10_check_against_paper.sh` and `run/from_paper_data.sh`.
- **Documentation.** The run scripts, README and PAPER_MAP follow the submitted manuscript.
