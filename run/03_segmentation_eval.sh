#!/usr/bin/env bash
# Stage 1 evaluation at the 15 subsets: BraTS 2018 test, then zero-shot EGD, UPenn-GBM, UTSW (Table 5).
#   usage: run/03_segmentation_eval.sh [brats2018|egd|upenn|utsw|all] [--ablation]
# --ablation also runs the 100-epoch segmentation ablation of Table 4 (~11 h per arm on an 8 GB GPU).
source "$(dirname "$0")/_common.sh"
step stage1_segmentation eval_segmentation.py --dataset "${1:-all}"
if [[ "${2:-}" == "--ablation" ]]; then
  step stage1_segmentation mmtseg_ablation.py --data-dir "$BRATS_PRE" --work-root "$WORK_ROOT/stage1_ablation" --no-download
fi
