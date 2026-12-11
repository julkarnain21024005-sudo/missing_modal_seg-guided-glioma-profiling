#!/usr/bin/env bash
# The whole pipeline from the raw images, in order. Each step is resumable; GPU time is dominated by
# stage 1 (1,000 epochs, ~4-5 days on one T4-class GPU), the CV of 14 heads x 3 seeds and the baselines.
# With the backbone checkpoint already at $BACKBONE_CKPT, run/02 can be left out.
set -euo pipefail
cd "$(dirname "$0")"
./00_check_setup.sh
./01_preprocess.sh all
./02_train_backbone.sh
./03_segmentation_eval.sh all
./04_stage2_inputs.sh all
./05_heldout_split.sh
./06_heads.sh
./08_baselines.sh all
./07_analysis.sh
./09_figures.sh
./10_check_against_paper.sh
