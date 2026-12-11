#!/usr/bin/env bash
# Every table and statistic of Stage 2, and the figures that need no images, recomputed on a CPU from the
# paper_data bundle that run/07_analysis.sh writes (paper_data.zip): about 10 minutes, no GPU, no images.
#   usage: run/from_paper_data.sh <paper_data folder or paper_data.zip> [output folder] [baselines folder]
# The bundle holds per-patient predictions and labels of the held-out and UCSF-PDGM patients (EGD, UTSW and
# UCSF-PDGM data-use terms apply). The baselines folder (the --out folders of run/08_baselines.sh, as in
# $BASELINES_OUT) is optional: without it Table 7 uses the published baseline AUCs typed into
# subset_compare.py and the statistical tests cover the proposed model only.
# Ends with check_reported.py: every value that the paper prints and these outputs contain, side by side.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$REPO/src"
PY="${PYTHON:-python}"
IN="${1:?usage: run/from_paper_data.sh <paper_data folder or .zip> [output folder] [baselines folder]}"
OUT="$(mkdir -p "${2:-paper_data_rerun}" && cd "${2:-paper_data_rerun}" && pwd)"
B="${3:-}"
FULL="x_impute+dcls_e150"
if [[ "$IN" == *.zip ]]; then
  "$PY" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$IN" "$OUT/_bundle"
  IN="$(dirname "$(find "$OUT/_bundle" -name stacker_inputs.npz -not -path '*/lock/*' | head -1)")"
fi
[[ -f "$IN/stacker_inputs.npz" ]] || { echo "STOP: $IN/stacker_inputs.npz not found"; exit 1; }
# the analyses write into a copy, so the bundle itself stays as it was
rm -rf "$OUT/paper_data"; cp -r "$IN" "$OUT/paper_data"
PD="$OUT/paper_data"; FD="$PD/figdata/${FULL}__es+hc"
mkdir -p "$OUT/logs"
N=0
step() {  # step <stage folder> <script> [args...]
  local d="$1"; shift
  N=$((N + 1))
  echo; echo "[$d] \$ $PY $*"
  (cd "$SRC/$d" && "$PY" -u "$@") 2>&1 | tee "$OUT/logs/$(printf %02d "$N")_$(basename "$1" .py).log"
}
step stage4_analysis lock_stats.py --probs "$PD/deep_lock_probs_ens.csv" --ens "$PD/pooled_locked_deep_ens.csv" \
     --out "$OUT/lock_stats"
step stage4_analysis dev_cv_stacker.py "$PD/stacker_inputs.npz"
step stage4_analysis robust_analysis.py --inputs "$PD/stacker_inputs.npz" --out "$PD/robust" --n-boot 2000 --n-perm 200

CMP=(); ST=()
if [[ -n "$B" ]]; then
  if [[ -f "$B/risen/risen_probs_lock.csv" ]]; then
    "$PY" - "$B/risen/risen_probs_lock.csv" "$OUT/risen_paper_lock.csv" <<'PY'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1], dtype={"combo": str})
d[d.arm == "risen_paper"].to_csv(sys.argv[2], index=False)
PY
  fi
  for spec in "GMMAS=$B/gmmas_out/gmmas_probs_gmmas_full_lock.csv" "PS-Net=$B/vdv_out/vdv_probs_vdv_paper_lock.csv" \
              "RISEN=$OUT/risen_paper_lock.csv" "SSL-MISS-Net=$B/sslmiss_out/ssl_probs_sslmiss_paper_lock.csv" \
              "Wu et al.=$B/wu_out/wu_probs_wu_paper_lock.csv" \
              "Wu et al. (random subsets)=$B/wu_out/wu_probs_wu_all4_md_lock.csv" \
              "PS-Net (random subsets)=$B/vdv_out/vdv_probs_vdv_all4_md_lock.csv"; do
    if [[ -f "${spec#*=}" ]]; then CMP+=(--baseline "$spec"); fi
  done
  for spec in "GMMAS=$B/gmmas_out/gmmas_probs_gmmas_full_lock.csv" "PS-Net=$B/vdv_out/vdv_probs_vdv_paper_lock.csv" \
              "RISEN=$B/risen/risen_probs_lock.csv" "SSL-MISS-Net=$B/sslmiss_out/ssl_probs_sslmiss_paper_lock.csv" \
              "Wu et al.=$B/wu_out/wu_probs_wu_paper_lock.csv"; do
    if [[ -f "${spec#*=}" ]]; then ST+=(--baseline "$spec"); fi
  done
  for spec in "PS-Net=$B/vdv_out/vdv_val_probs.csv" "SSL-MISS-Net=$B/sslmiss_out/ssl_val_probs.csv" \
              "Wu et al.=$B/wu_out/wu_val_probs.csv"; do
    if [[ -f "${spec#*=}" ]]; then ST+=(--baseline-val "$spec"); fi
  done
  if [[ ${#ST[@]} -gt 0 ]]; then
    ST+=(--filter "RISEN:arm=risen_paper" --filter "SSL-MISS-Net:arm=sslmiss_paper" --filter "Wu et al.:arm=wu_paper"
         --filter "PS-Net:arm=vdv_paper")
  fi
fi
step stage4_analysis subset_compare.py --final "$PD/deep_lock_probs_ens.csv" --deep "$PD/deep_head/deep_lock_probs_ens.csv" \
     "${CMP[@]}" --out "$OUT/subset_compare"
step stage4_analysis with_input.py --compare "$OUT/subset_compare/subset_compare.csv"
step stage4_analysis stat_tests.py --pred "$FD/lock_predictions.csv" "${ST[@]}" --out "$OUT/stat_tests"
step stage4_analysis stat_tests.py --cohort external --pred "$FD/external_predictions.csv" --out "$OUT/stat_tests_ucsf"

step stage5_figures stacked_figures.py --figdata "$FD" --out "$OUT/figures/roc" --cohorts lock,external \
     --size-scale 0.77 --font-scale 1.05 --formats pdf,png --only roc_main,roc_lock_external
step stage5_figures stacked_figures.py --figdata "$FD" --out "$OUT/figures/stacked" --cohorts lock,external --formats pdf,png
step stage5_figures paper_figures.py --data "$PD" --arm "$FULL" --out "$OUT/figures/paper" --formats pdf,png
if [[ -f "$PD/ablation_lock/ablation_long.csv" ]]; then
  step stage5_figures ablation_figures.py --abl "$PD/ablation_lock" --out "$OUT/figures/abl_delta.pdf"
fi
step stage4_analysis check_reported.py --final "$OUT"
