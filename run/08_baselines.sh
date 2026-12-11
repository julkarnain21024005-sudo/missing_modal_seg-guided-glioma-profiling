#!/usr/bin/env bash
# The five re-implemented baselines, trained on the same 411 development patients (350 training + the
# same 61 validation patients, chosen by GMMAS), tested on the same 140 held-out patients at 15 subsets.
#   usage: run/08_baselines.sh [gmmas|risen|ssl|wu|psnet|all]
# GMMAS first: the others read its val_ids.json. Each stops cleanly at --time-limit-h and resumes when
# rerun with --resume-from <its --out>.
source "$(dirname "$0")/_common.sh"
B="$BASELINES_OUT"; mkdir -p "$B"; what="${1:-all}"
VAL=(--val-ids "$B/gmmas_out/val_ids.json")
if [[ $what == gmmas || $what == all ]]; then
  step baselines gmmas_reimpl.py --out "$B/gmmas_out" --lock-json "$LOCK_JSON" --utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json"; fi
if [[ $what == risen || $what == all ]]; then
  step baselines risen_features.py --out "$B/risen_features" --lock-json "$LOCK_JSON" --utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json" --workers "$N_WORKERS"
  step baselines risen_reimpl.py --features "$B/risen_features" --out "$B/risen"; fi
if [[ $what == ssl || $what == all ]]; then
  step baselines ssl_miss_reimpl.py --out "$B/sslmiss_out" --lock-json "$LOCK_JSON" --utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json" "${VAL[@]}"; fi
if [[ $what == wu || $what == all ]]; then
  step baselines wu_reimpl.py --out "$B/wu_out" --lock-json "$LOCK_JSON" --utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json" "${VAL[@]}"; fi
if [[ $what == psnet || $what == all ]]; then
  step baselines vdv_reimpl.py --out "$B/vdv_out" --lock-json "$LOCK_JSON" --utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json" "${VAL[@]}"; fi
