#!/usr/bin/env bash
# Stage 1: the modified MMTSeg backbone on BraTS 2018 (199 train / 29 val), 1,000 epochs, L_MFD weight 0.5.
# Resumable: rerun the same command; it continues from $STAGE1_OUT/latest.pt. The reported backbone is
# the epoch-1000 latest.pt ($BACKBONE_CKPT); every later stage loads it.
source "$(dirname "$0")/_common.sh"
step stage1_segmentation train_mmtseg.py
