#!/usr/bin/env bash
# Sourced by every run/ script: paths, PYTHONPATH, stop on the first error, log every command.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$REPO/configs/paths.env" ]]; then
  echo "STOP: configs/paths.env missing (cp configs/paths.env.example configs/paths.env and edit it)"; exit 1
fi
# shellcheck disable=SC1091
source "$REPO/configs/paths.env"
SRC="$REPO/src"
export PYTHONPATH="$SRC/core:$SRC/stage2_inputs:$SRC/stage3_heads${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python}"
LOGDIR="$WORK_ROOT/logs"; mkdir -p "$LOGDIR"
step() {  # step <stage folder> <script> [args...]: run inside src/<stage folder>, tee to logs/
  local d="$1"; shift
  local log="$LOGDIR/$(date +%Y%m%d-%H%M%S)_$(basename "$1" .py).log"
  echo; echo "[$d] \$ $PY $*"; echo "      log: $log"
  (cd "$SRC/$d" && PYTHONPATH="$SRC/$d:$PYTHONPATH" "$PY" -u "$@") 2>&1 | tee "$log"
}
need_file() {  # need_file <path> <what>: stop with a clear message if a file from an earlier step is missing
  if [[ ! -e "$1" ]]; then echo "STOP: $2 not found: $1"; exit 1; fi
}
# the proposed model and the arms of the component ablation (Table 11)
FULL="x_impute+dcls_e150"
TAGS=(nomaskatt noseg nowtpool noseggd nossm nogate nodelta noaux nokd noss)
ARMS_ABL=("$FULL" c1_impute_e150 c4_dcls_e150)
for t in "${TAGS[@]}"; do ARMS_ABL+=("x_impute+dcls+${t}_e150"); done
ARMS=("${ARMS_ABL[@]}" early_reg_kd_e150)
join() { local IFS=,; echo "$*"; }
SEEDS="42,1042,2042"
LOCK_DIR="$FINAL_OUT/lock/${FULL}__es__es+hc"          # the proposed model after the refit stage
PAPER_DATA="$FINAL_OUT/paper_data"                      # everything the tables and figures read
FIGDATA="$PAPER_DATA/figdata/${FULL}__es+hc"
COMMON=(--seeds "$SEEDS" --lock-seeds "$SEEDS" --train-epochs 90 --eval-every 3 --train-eval-every 9
        --ref-arm "$FULL" --ref-protocol es)
DATA=(--utsw-dir "$UTSW_PRE" --utsw-split "$UTSW_WORK/split.json" --cache-egd "$EGD_WORK/caches/f000_r0"
      --cache-utsw "$UTSW_WORK/caches/f000_r0" --lock-json "$LOCK_JSON")
HC=(--hc-egd "$EGD_STATS" --hc-utsw "$UTSW_STATS")   # 31 statistics per cohort (stage 2)
UCSF=(--ucsf-dir "$UCSF_PRE" --ucsf-cache "$UCSF_WORK/caches/f000_r0" --ucsf-ids "$UCSF_WORK/ids.json")
# held-out probabilities of the five baselines as reported (run/08_baselines.sh writes them)
B="$BASELINES_OUT"
GMMAS_LOCK="$B/gmmas_out/gmmas_probs_gmmas_full_lock.csv"
PSNET_LOCK="$B/vdv_out/vdv_probs_vdv_paper_lock.csv";      PSNET_VAL="$B/vdv_out/vdv_val_probs.csv"
PSNET_RS_LOCK="$B/vdv_out/vdv_probs_vdv_all4_md_lock.csv"  # retrained with random-subset sampling
RISEN_LOCK="$B/risen/risen_probs_lock.csv"                 # arms risen_paper (reported) and risen_all4
SSL_LOCK="$B/sslmiss_out/ssl_probs_sslmiss_paper_lock.csv"; SSL_VAL="$B/sslmiss_out/ssl_val_probs.csv"
WU_LOCK="$B/wu_out/wu_probs_wu_paper_lock.csv";            WU_VAL="$B/wu_out/wu_val_probs.csv"
WU_RS_LOCK="$B/wu_out/wu_probs_wu_all4_md_lock.csv"        # retrained with random-subset sampling
