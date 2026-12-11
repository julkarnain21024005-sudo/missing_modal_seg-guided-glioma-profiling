#!/usr/bin/env bash
# Stage 0: raw images -> model inputs.  usage: run/01_preprocess.sh [brats2018|egd|utsw|upenn|ucsf|all]
source "$(dirname "$0")/_common.sh"
step stage0_preprocess preprocess.py --dataset "${1:-all}"
