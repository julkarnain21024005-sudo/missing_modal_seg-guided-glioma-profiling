#!/usr/bin/env bash
# Stage 2 heads and the proposed model (LS-MTCN: deep head + logistic stacker):
#  6a  5-fold CV on the 411 development patients, 3 seeds, for the proposed head, its ablation arms and the
#      reference head (150-epoch cosine schedule compared up to epoch 90, validation every 3 epochs)
#  6b  held-out evaluation of every arm: 3 final heads at the nested early-stopping epoch (es) + the logistic
#      stacker fitted on development out-of-fold log-odds and the 31 statistics (es+hc)
#  6c  UCSF-PDGM: the frozen final heads and stacker of the proposed model (nothing fitted on UCSF-PDGM)
#  6d  stage 'refit': the stacker of every arm re-applied to the saved held-out and UCSF-PDGM probabilities, in
#      the layout the analyses read (also writes stacker_inputs.npz). It first checks that it reproduces 6b-6c
#      with the same statistics (stops otherwise).
source "$(dirname "$0")/_common.sh"
WORKERS="${WORKERS:-0}"   # 0 = one training process per GPU
need_file "$EGD_STATS" "EGD statistics (run/04_stage2_inputs.sh)"
step stage3_heads run_head_ablation.py --steps train --out "$HEADS_OUT" --workers "$WORKERS" \
     --study-args "${DATA[*]} ${HC[*]}"
step stage3_heads head_arms_study.py --stage cv --arms early_reg_kd_e150 --out "$HEADS_OUT" "${COMMON[@]}" "${DATA[@]}" "${HC[@]}"
for ARM in "${ARMS[@]}"; do
  step stage3_heads head_arms_study.py --stage lock --arm "$ARM" --protocol es --posthoc es+hc \
       --out "$HEADS_OUT" "${COMMON[@]}" "${DATA[@]}" "${HC[@]}"
done
step stage3_heads head_arms_study.py --stage external --ext-from "$HEADS_OUT/lock/${FULL}__es__es+hc/plain_es" \
     --ext-hc "$UCSF_STATS" --out "$HEADS_OUT" "${COMMON[@]}" "${DATA[@]}" "${HC[@]}" "${UCSF[@]}"
step stage3_heads head_arms_study.py --stage refit --arms "$(join "${ARMS[@]}")" --refit-from "$HEADS_OUT" \
     --ext-hc "$UCSF_STATS" --refit-old-egd "$EGD_STATS" --out "$FINAL_OUT" "${COMMON[@]}" "${DATA[@]}" "${HC[@]}"
# the refit must reproduce the stored results and use the blinded 31 statistics
"$PY" - "$FINAL_OUT/refit/refit_summary.csv" "$LOCK_DIR/meta.json" "$FULL" <<'PY'
import json, sys
import pandas as pd
S, M, arm = pd.read_csv(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
r = S[S.arm == arm].iloc[0]
chk = {c: float(r[c]) for c in S.columns if c.startswith("check_") and pd.notna(r[c])}
print(f"  refit vs stored results: {chk}")
cols = M.get("hc_columns", [])
print(f"  stacker statistics: {len(cols)} columns; blinded: {M.get('hc_egd_blinded')}")
if any(v > 1e-6 for v in chk.values()):
    sys.exit("STOP: the refit does not reproduce the stored results")
if not M.get("hc_egd_blinded") or len(cols) != 31:
    sys.exit("STOP: the stacker does not use the 31 blinded statistics")
PY
