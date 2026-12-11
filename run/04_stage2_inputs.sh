#!/usr/bin/env bash
# Stage 2 inputs: patient splits, frozen-backbone feature caches and the 31 statistics of the predicted
# tumor (whole tumor, enhancing tumor, whole tumor minus enhancing tumor) at the 15 subsets, the same
# extractor for EGD, UTSW and UCSF-PDGM. 'all' ends with the blinding check of the three files (statistics
# of absent sequences must be missing) and a check that they hold the same columns in the same order.
#   usage: run/04_stage2_inputs.sh [utsw|egd|ucsf|all]      (utsw before egd: egd re-checks 3 UTSW patients)
source "$(dirname "$0")/_common.sh"
step stage2_inputs build_inputs.py --dataset "${1:-all}"
