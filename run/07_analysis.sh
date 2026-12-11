#!/usr/bin/env bash
# Tables and analyses of the proposed model, all from $FINAL_OUT (run 06_heads.sh and 08_baselines.sh first):
#   component ablation on the held-out set, each arm's stacker refitted with the 31 statistics (Table 11)
#   figure data and stacker decomposition (Figs. 6, 7, 10)
#   within-cohort robustness, cohort controls, Shapley values (Tables 9, 10; Fig. 8)
#   per-subset comparison with the baselines and the 'With input' columns (Table 7)
#   the paper_data bundle that the figures read (+ zip)
#   held-out summary: Mean-15 CIs, 1p/19q within IDH-mutant, baselines over the subsets they can use
#   development CV of the stacker
#   patient-level statistical tests against the baselines (Table 12; kappa columns of Table 6)
# Without the baselines' probability files, Table 7 falls back to the published baseline AUCs typed into
# subset_compare.py and the statistical tests cover the proposed model only.
source "$(dirname "$0")/_common.sh"
step stage3_heads head_arms_study.py --stage ablation_lock --arms "$(join "${ARMS_ABL[@]}")" --out "$FINAL_OUT" \
     "${COMMON[@]}" "${DATA[@]}" "${HC[@]}"
step stage3_heads head_arms_study.py --stage figdata --arm "$FULL" --ext-hc "$UCSF_STATS" --out "$FINAL_OUT" \
     "${COMMON[@]}" "${DATA[@]}" "${HC[@]}"
step stage4_analysis robust_analysis.py --inputs "$LOCK_DIR/stacker_inputs.npz" --out "$FINAL_OUT/robust" \
     --n-boot 2000 --n-perm 200

# baselines as reported: RISEN keeps its arm 'risen_paper'; Wu et al. and PS-Net also as retrained with
# random-subset sampling (the rows marked with a dagger in Table 7)
BIN="$FINAL_OUT/baseline_inputs"; mkdir -p "$BIN"
if [[ -f "$RISEN_LOCK" ]]; then
  "$PY" - "$RISEN_LOCK" "$BIN/risen_paper_lock.csv" <<'PY'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1], dtype={"combo": str})
d[d.arm == "risen_paper"].to_csv(sys.argv[2], index=False)
PY
fi
CMP=()
for spec in "GMMAS=$GMMAS_LOCK" "PS-Net=$PSNET_LOCK" "RISEN=$BIN/risen_paper_lock.csv" "SSL-MISS-Net=$SSL_LOCK" \
            "Wu et al.=$WU_LOCK" "Wu et al. (random subsets)=$WU_RS_LOCK" "PS-Net (random subsets)=$PSNET_RS_LOCK"; do
  if [[ -f "${spec#*=}" ]]; then CMP+=(--baseline "$spec"); else echo "  [!] ${spec%%=*}: ${spec#*=} not found"; fi
done
step stage4_analysis subset_compare.py --refit-dir "$LOCK_DIR" "${CMP[@]}"
step stage4_analysis with_input.py --compare "$FINAL_OUT/subset_compare/subset_compare.csv"
step stage4_analysis collect_paper_data.py --out "$FINAL_OUT" --arm "$FULL" --zip "$FINAL_OUT/paper_data.zip"
step stage4_analysis lock_stats.py --probs "$PAPER_DATA/deep_lock_probs_ens.csv" \
     --ens "$PAPER_DATA/pooled_locked_deep_ens.csv" --out "$FINAL_OUT/lock_stats"
step stage4_analysis dev_cv_stacker.py "$PAPER_DATA/stacker_inputs.npz"

# statistical tests: baselines' classes at Youden thresholds from their own 61 validation patients where those
# predictions exist (PS-Net, SSL-MISS-Net, Wu et al.), else at 0.5 (GMMAS, RISEN)
ST=()
for spec in "GMMAS=$GMMAS_LOCK" "PS-Net=$PSNET_LOCK" "RISEN=$RISEN_LOCK" "SSL-MISS-Net=$SSL_LOCK" "Wu et al.=$WU_LOCK"; do
  if [[ -f "${spec#*=}" ]]; then ST+=(--baseline "$spec"); fi
done
for spec in "PS-Net=$PSNET_VAL" "SSL-MISS-Net=$SSL_VAL" "Wu et al.=$WU_VAL"; do
  if [[ -f "${spec#*=}" ]]; then ST+=(--baseline-val "$spec"); fi
done
if [[ ${#ST[@]} -gt 0 ]]; then
  ST+=(--filter "RISEN:arm=risen_paper" --filter "SSL-MISS-Net:arm=sslmiss_paper" --filter "Wu et al.:arm=wu_paper"
       --filter "PS-Net:arm=vdv_paper")
fi
step stage4_analysis stat_tests.py --pred "$FIGDATA/lock_predictions.csv" "${ST[@]}" --out "$FINAL_OUT/stat_tests"
step stage4_analysis stat_tests.py --cohort external --pred "$FIGDATA/external_predictions.csv" \
     --out "$FINAL_OUT/stat_tests_ucsf"
