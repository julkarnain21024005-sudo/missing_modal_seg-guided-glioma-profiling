# Paper to code

Where each reported number and figure comes from. Numbering follows the submitted manuscript.
`$VAR` is a path of `configs/paths.env`; "run/NN" is the pipeline script that runs the command;
`LOCK` = `$FINAL_OUT/lock/x_impute+dcls_e150__es__es+hc`, `PD` = `$FINAL_OUT/paper_data`,
`FD` = `PD/figdata/x_impute+dcls_e150__es+hc`.

## Data and preprocessing (Section 3.2)

| item | code | output |
|---|---|---|
| BraTS 2018: full 240×240×155 volumes, z-score in the brain, split 199/29/57 | `stage0_preprocess/brats2018_preprocess.py` (run/01) | `$BRATS_PRE/split_lists.json`, `metadata.csv` |
| EGD: 1 mm, skull stripping (atlas brain mask), brain box + 5 voxels, z-score, 128³ | `egd_preprocess.py`, `egd_fix_labels.py` | `$EGD_PRE/cases/*.npz`, `labels.csv` |
| UTSW: full volumes for segmentation; the EGD steps on the FeTS files for classification | `utsw_preprocess.py` (v3; `--diagnose` lists misregistered references), `utsw_labels.py`, `utsw_to_egd_format.py` | `$UTSW_FULL`, `$UTSW_PRE` |
| UCSF-PDGM: distributed brain mask, then the EGD steps; one examination per patient | `ucsf_pdgm_preprocess.py` (v1.2) | `$UCSF_PRE` |
| UPenn-GBM (segmentation only) | `upenn_preprocess.py` | `$UPENN_PRE` |
| Stage-2 cohorts EGD 284 and UTSW 267 | `ab_common.build_split()` via `run_ablation.py` (EGD) and `run_utsw.py` (UTSW), run/04 | `$EGD_WORK/split.json`, `$UTSW_WORK/split.json` |
| Held-out 140 (70 EGD + 70 UTSW), development 411 | `stage3_heads/make_heldout_split.py` (run/05) | `$LOCK_JSON`; compared with `splits/heldout_ids.json` |
| Table 1 (cohorts, label counts) | printed by `make_heldout_split.py`; UCSF-PDGM by `ucsf_pdgm_preprocess.py` | |

## Method (Sections 3.4–3.9)

| item | code |
|---|---|
| Modified MMTSeg, L_MFD (weight 0.5), loss, 1,000-epoch schedule (Fig. 2) | `stage1_segmentation/train_mmtseg.py` (same classes in `core/mmtseg_multitask_heads.py`) |
| Frozen features (`f_en`, `seg_feat`, `seg_pred`) per subset | `core/ab_common.py` (`build_cache`, `_forward_one_patient`) |
| Deep head: mask attention, DCLS fusion, state-space refinement, tumor-weighted pooling, subset code, task gate (Fig. 3) | `core/head_arms.py` (arm `x_impute+dcls_e150`); training in `stage3_heads/head_arms_study.py` |
| The 31 statistics of Table 2 (WT, ET, WT minus ET; ratios; volume and enhancement) | `region_stats()`: `stage2_inputs/handcrafted_15_utsw.py` (UTSW), `handcrafted_15_ucsf.py` (UCSF-PDGM), `egd_region_stats.py` (EGD, verbatim copy, checked against the other two) |
| Blinding (statistics of absent sequences missing) | the extractors; checked by `check_stats_blinding.py` (run/04) and enforced at loading (`head_arms_study.py`: `_hc_enforce_blind`) |
| Logistic stacker (C = 0.5; z-scored statistics, missing = 0; no-statistics flag; subset code; deep log-odds) | `head_arms_study.py`: `class Stacker`, `load_hc`; re-implemented in `stage4_analysis/dev_cv_stacker.py` (reproduces the held-out predictions to 1e-13) |
| Nested early stopping, final heads at epoch 45, thresholds (Youden) from development out-of-fold predictions | `head_arms_study.py`: `stop_epochs`, `stage_lock`, `stage_lock_posthoc` |
| Baselines (Section 3.10) | `baselines/gmmas_reimpl.py` (reported arm `gmmas_full`), `risen_features.py` + `risen_reimpl.py` (`risen_paper`), `ssl_miss_reimpl.py` (`sslmiss_paper`), `wu_reimpl.py` (`wu_paper`; † `wu_all4_md`), `vdv_reimpl.py` = PS-Net (`vdv_paper`; † `vdv_all4_md`), run/08 |

## Tables

| table | produced by | file |
|---|---|---|
| 1 Cohorts and labels | `make_heldout_split.py` (run/05) | printed |
| 2 Handcrafted features | `region_stats()` (run/04) | `$EGD_STATS`, `$UTSW_STATS`, `$UCSF_STATS` (31 columns each) |
| 3 Segmentation methods on BraTS 2018 | published values; proposed row = Mean-15 of Table 5 | |
| 4 Stage-1 ablation (100 epochs) | `mmtseg_ablation.py` (run/03 `--ablation`) | `$WORK_ROOT/stage1_ablation/results/` |
| 5 Dice at 15 subsets: BraTS 2018 test | `eval_brats2018.py` (run/03) | `$SEG_EVAL_OUT/mmtseg_eval_v3/summary_test.csv` |
| 5 EGD (373, whole tumor) | `eval_egd_external.py` (MODE external) | `$SEG_EVAL_OUT/External_EGD_mmtseg_multitask_results/external_eval/external_per_subset.csv` |
| 5 UPenn-GBM (160) | `eval_upenn_external.py` | `$SEG_EVAL_OUT/...` (printed table) |
| 5 UTSW (355; TC and ET over the 264 enhancing tumors) | `mmtseg_external_seg.py --exclude-misregistered`, then `utsw_rescore.py` | `$SEG_EVAL_OUT/seg_external_utsw/rescored_quick/paper_table.csv` (rule raw, reference manual, protocol P0) |
| 6 Proposed model at 15 subsets, held-out: AUC, bAcc, Sens, Spec, PPV, NPV, F1 | `head_arms_study.py --stage refit` (run/06) | `PD/pooled_locked_deep_ens.csv` (`lock_auc`, `bacc`, …) |
| 6 UCSF-PDGM columns | `--stage external`, then `--stage refit` | `PD/external_per_subset_metrics.csv` (model `x_impute+dcls_e150@es+hc`) |
| 6 κ and κ4 (vs truth; vs the ALL4 decision) | `stage4_analysis/stat_tests.py` (run/07) | `$FINAL_OUT/stat_tests[_ucsf]/t5_kappa_truth.csv`, `t5_kappa_full_vs_incomplete.csv` |
| 7 AUC per subset vs the baselines (held-out) | `subset_compare.py` (run/07) with the baselines' held-out probabilities (RISEN arm `risen_paper`, mean of its ten seeds) | `$FINAL_OUT/subset_compare/subset_compare.csv` |
| 7 "With input" columns (Base., Prop.) | `with_input.py` (run/07) | `$FINAL_OUT/subset_compare/with_input.csv` |
| 8 UCSF-PDGM vs published methods | published values; proposed row = ALL4 / matching subsets of Table 6 | `PD/external_per_subset_metrics.csv` |
| 9 Robustness by cohort (Mean-15, worst, retention, agreement) | `robust_analysis.py` (run/07) | `$FINAL_OUT/robust/cohort_profile.csv`, `tex/tab_cohort_profile.tex` |
| 10 Cohort controls (shuffled statistics, shuffled labels, cohort only) | `robust_analysis.py` | `$FINAL_OUT/robust/controls_perm.csv`, `controls_label.csv`, `site_only.csv`, `tex/tab_controls.tex` |
| 11 Component ablation (deep head, proposed pipeline, without T1ce) | `run_head_ablation.py --steps train` (run/06), `head_arms_study.py --stage ablation_lock` (run/07; every arm's stacker refitted with the same 31 statistics) | `$FINAL_OUT/ablation_lock/ablation_summary.csv` (`d_mean15`, `d_wo_t1ce`, `p`), `table_*.csv` |
| 12 Statistical comparison (paired t-tests of error and shift, McNemar, κ, κ4, Bland–Altman) | `stat_tests.py` (run/07) | `$FINAL_OUT/stat_tests/t1_error_ttest.csv`, `t2_robustness_ttest.csv`, `t4_mcnemar.csv`, `t5_*.csv`, `t3_bland_altman.csv`, `summary.txt` |

## Numbers in the text (Section 4)

| item | produced by | file |
|---|---|---|
| Mean-15 and ALL4 AUC with 95% CI; with and without T1ce; Brier, ECE | `lock_stats.py` (run/07) | `$FINAL_OUT/lock_stats/lock_summary.csv` |
| 1p/19q within IDH-mutant (Mean-15 0.628) | `lock_stats.py` | `$FINAL_OUT/lock_stats/codel_within_idhmut.csv` |
| Gains from stacking with CIs (held-out, UCSF-PDGM) | `robust_analysis.py` | `$FINAL_OUT/robust/report.txt` |
| Calibration slopes, confidence, Shapley values, agreement | `robust_analysis.py` | `$FINAL_OUT/robust/missing_seq_stats.csv`, `agreement_by_subset.csv` |
| Development CV of the stacker | `dev_cv_stacker.py` (run/07) | printed |
| Paired AUC differences vs each baseline (bootstrap CI, Holm) | `stat_tests.py`, test 7 | `$FINAL_OUT/stat_tests/t7_auc_bootstrap.csv` |

## Figures

| figure | produced by (run/09) | file |
|---|---|---|
| 1–3 Pipeline, Stage 1, Stage 2 | drawn schematics | |
| 4 GT vs predicted masks, 15 subsets | `seg_figures.py` (10 random patients per cohort, seed 42; the paper shows one set) | `$FIG_OUT/segmentation/figures/fig1_set*.pdf` |
| 5 Training and validation curves | `train_val_curves.py` | `$FIG_OUT/curves/` |
| 6 ROC curves, held-out and UCSF-PDGM | `stacked_figures.py --only roc_main,roc_lock_external` | `$FIG_OUT/roc/roc_lock_external.pdf` |
| 7 AUC with 95% CI per subset | `stacked_figures.py` | `$FIG_OUT/stacked/` (`ci_auc`) |
| 8 Shapley values, confidence vs AUC, calibration slopes | `paper_figures.py` | `$FIG_OUT/paper/seq_robustness.pdf` |
| 9 Confusion matrices | `paper_figures.py` | `$FIG_OUT/paper/cm_selected.pdf` |
| 10 Share of the log-odds per input group | `stacked_figures.py` | `$FIG_OUT/stacked/` (`xai_share_by_subset`) |
| 11 Grad-CAM of one held-out patient (BT0190, fifth by mean distance from the thresholds among the 26 patients with all 12 decisions correct, as the script prints) | `gradcam_figure.py --pid BT0190` | `$FIG_OUT/gradcam/gradcam_figure.pdf`, `gradcam_patient.json` |
| 12 Change in AUC per subset for each ablation | `ablation_figures.py` | `$FIG_OUT/abl_delta.pdf` |

The LaTeX tables of the manuscript were typeset from the CSV files above; `check_reported.py`
(run/10) compares the main values with the printed ones.
