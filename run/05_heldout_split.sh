#!/usr/bin/env bash
# The 140 held-out patients (70 EGD + 70 UTSW), carved once with seed 42 before any classification
# experiment, then frozen (an existing $LOCK_JSON is reused).
source "$(dirname "$0")/_common.sh"
step stage3_heads make_heldout_split.py --lock-json "$LOCK_JSON" --utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json"
