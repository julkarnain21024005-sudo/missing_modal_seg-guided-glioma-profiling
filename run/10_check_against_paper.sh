#!/usr/bin/env bash
# Compares the outputs of this run ($FINAL_OUT) with the numbers printed in the paper: Mean-15 and ALL4 AUCs
# with their CIs (held-out, UCSF-PDGM), the operating points and kappas of Table 6, the deep head of Table 11,
# 1p/19q within IDH-mutant, and the proposed row of Table 12. Writes $FINAL_OUT/check_against_paper.csv.
# GPU training is not bit-for-bit deterministic: a run from the raw images can differ in the last digit.
source "$(dirname "$0")/_common.sh"
step stage4_analysis check_reported.py --final "$FINAL_OUT"
