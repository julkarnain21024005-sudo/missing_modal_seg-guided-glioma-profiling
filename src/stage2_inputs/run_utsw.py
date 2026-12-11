"""Dataset-2 replication: the full fine-tuning x MCFL ablation on UTSW.
Same protocol as EGD (disjoint pool, frozen folds, equal budget, paired
stats) by pointing the untouched pipeline at the converted UTSW data.
Tasks: idh / codel / grade (MGMT skipped per plan — it stays available in
labels.csv for a later run).

Codel viability on the 357-subject manually-refined subset is uncertain
(63 positives in the full 625); the driver lowers the viability bar to
n>=60 / minority>=20 for UTSW — REPORT whichever bar you use."""
import os

import ab_config as C
import mmtseg_multitask_heads as mm

# ── re-point the pipeline BEFORE importing any stage module ────────────────
from pathlib import Path
C.DATA_DIR = os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed")
C.WORK_DIR  = os.environ.get("UTSW_WORK", "ft_ablation_utsw")
C.SPLIT_PATH = os.path.join(C.WORK_DIR, "split.json")
C.CKPT_DIR  = os.path.join(C.WORK_DIR, "checkpoints")
C.CACHE_ROOT = os.path.join(C.WORK_DIR, "caches")
C.RESULT_DIR = os.path.join(C.WORK_DIR, "results")
C.LOG_DIR   = os.path.join(C.WORK_DIR, "logs")
for _d in (C.WORK_DIR, C.CKPT_DIR, C.CACHE_ROOT, C.RESULT_DIR, C.LOG_DIR):
    os.makedirs(_d, exist_ok=True)

mm.MIN_LABELLED = 60      # UTSW is smaller + MNAR testing; disclose the bar
mm.MIN_MINORITY = 20

from run_ablation import stage_run, stage_segeval, stage_report  # noqa: E402
from ab_common import build_split                               # noqa: E402

FRACTIONS = [0.0, 0.10, 0.30, 0.50, 1.00]
# release: the paper uses the frozen backbone only (fraction 0 -> caches/f000_r0).
# RUN_UTSW_FULL=1 also runs the original adaptation sweep (not reported in the paper).
FULL_SWEEP = os.environ.get("RUN_UTSW_FULL", "0") == "1"
if not FULL_SWEEP:
    FRACTIONS = [0.0]

split = build_split(force=True)      # fresh UTSW split JSON
stage_run(split, FRACTIONS)
if FULL_SWEEP:
    stage_segeval(split)
    stage_report(split)
