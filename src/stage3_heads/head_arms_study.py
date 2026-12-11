"""
═══════════════════════════════════════════════════════════════════════════════
head_arms_study.py — generalisation study of the classification head on the
frozen MMTSeg cache (dev folds only; the lock is read once, by --stage lock)
═══════════════════════════════════════════════════════════════════════════════
WHY
  The --deep-cv curves of run_pooled_locked_full.py show the head fitting the
  training folds far better than the held-out folds: at epoch 40 Mean-15 AUC
  train 0.96 / 0.97 / 0.97 vs validation 0.83 / 0.66 / 0.88 (IDH / 1p/19q /
  grade), validation loss lowest at epoch 18 and flat or rising after it. This
  script asks which head (capacity, where the segmentation stream is fused)
  and which recipe (regularisation, stopping) narrows that gap WITHOUT losing
  validation AUC. Arms are defined in head_arms.py.

WHAT IS RUN
  Same pooled EGD + UTSW cohort, same lock_ids.json, same 5 dev folds
  (StratifiedKFold, seed C.SEED, make_strata + site) as run_pooled_locked_full.py.
  Arm "base" is train_deep() step for step (same seeds, sample order, subset
  draws and loss accumulation), so its curves and out-of-fold predictions
  reproduce the earlier --deep-cv run (check with --ref-csv / --ref-curves;
  identical on CPU; on the GPU training is not bit-deterministic, so single
  cells can differ by a few 0.01, as between two runs of the original script).
  Each arm: 5 fold heads, every epoch evaluated in eval mode on
  the training fold and the held-out fold, all 15 subsets (the EMA weights for
  arms that use EMA). Validation predictions are kept for every epoch.

TWO STOPPING PROTOCOLS PER ARM (no extra training)
  last  the final epoch of the schedule (what the deep arm does now)
  es    early stopping, nested: the epoch of fold k is the optimum of the mean
        validation criterion of the OTHER four folds (--es-metric: loss, default,
        or Mean-15 AUC), so fold k's own patients never choose its epoch. The
        final head uses the optimum over all 5 folds and stops at that epoch of
        the same cosine schedule. Every evaluated epoch is a candidate (no
        patience window), so a longer schedule needs no extra stopping setting.

REPORTED PER (arm, protocol), averaged over --seeds
  pooled out-of-fold Mean-15 / ALL4 / with-T1ce / without-T1ce AUC per task;
  paired patient-bootstrap delta of Mean-15 AUC vs base@last (the current
  model) with 95% CI; train - validation gap at the stopping epoch (Mean-15
  AUC, balanced accuracy, loss); validation-loss rise; calibration (ECE,
  Brier) of the pooled out-of-fold probabilities; parameters; minutes.

SELECTION RULE (fixed before running; printed and saved in selection.json)
  1. admissible: mean-over-tasks delta >= --admit-mean (-0.005) AND every task
     delta >= --admit-task (-0.02) vs base@last  (pooled OOF Mean-15 AUC)
  2. among admissible: smallest mean-over-tasks Mean-15 AUC gap (train - val)
     at the stopping epoch
  3. gaps within --gap-tie (0.01): higher mean AUC, then fewer parameters,
     then 'last' before 'es'
  base@last is itself admissible, so "nothing beats the current model" is a
  possible outcome.

LOCK (once, for one arm)
  python head_arms_study.py --stage lock                  # the selected arm
  python head_arms_study.py --stage lock --arm early_reg --protocol es
  Trains the final head on all dev patients, thresholds from the arm's pooled
  OOF predictions (as the deep arm), lock metrics in the deep-arm format of
  pooled_locked_all_subsets.csv, per-patient probabilities in the
  deep_lock_probs.csv format, and (with --ref-lock-probs) a paired lock
  bootstrap vs the reported head. Locking a non-selected arm is allowed but
  flagged as exploratory.

OUTPUT (--out, default /kaggle/working/head_arms)
  runs/<arm>__s<seed>/fold<k>.pkl   per-fold curves + validation predictions (resume)
  curves_long.csv     one row per arm, seed, fold, epoch, split (same columns as
                      deep_curves.csv: loss, loss_<t>, acc_<t>, bacc_<t>, auc15_<t>)
  oof/<arm>__<protocol>__s<seed>.npz   pooled OOF probabilities (dev order)
  summary.csv, selection.json, report.txt
  curves_<arm>.png                    train vs validation per arm (loss / AUC / bAcc)
  overview_convergence.png            mean train vs validation loss, one panel per arm
  overview_tradeoff.png               validation AUC vs train-val gap, every arm/protocol
  lock/<arm>__<protocol>/            pooled_locked_deep.csv, deep_lock_probs.csv,
                                      final_head_s<seed>.pt, lock_vs_ref.csv, meta.json

USAGE (Kaggle, same inputs as run_pooled_locked_full.py)
  python head_arms_study.py --smoke                       # 2 epochs, 3 arms: catches errors
  python head_arms_study.py                               # all arms, seed 42
  python head_arms_study.py --arms base,early_reg,mlp_reg --seeds 42,1042,2042
  python head_arms_study.py --ref-csv /kaggle/input/<prev>/pooled_locked_all_subsets.csv \
                            --ref-curves /kaggle/input/<prev>/deep_curves.csv
  python head_arms_study.py --resume-from /kaggle/input/<this-run-output>/head_arms
  python head_arms_study.py --stage lock --ref-lock-probs <deep_lock_probs_final.csv>
  # longer schedules: suffix _e<N> per arm; criterion / rule chosen BEFORE running
  python head_arms_study.py --arms base,early_reg,early_reg_kd,early_reg_e150,early_reg_kd_e150 \
      --seeds 42,1042,2042 --eval-every 3 --resume-from <previous head_arms output>

v1.4 — TUMOUR-ATTENTION STUDY (arms in head_arms.ATT_ARMS)
  --loc-every N  every N epochs (and at the last), on the held-out fold, at the subsets of
                 --loc-subsets (default ALL4): tumour share of the f_en occlusion evidence
                 (causal), of |HiResCAM| and Grad-CAM at the explained map, pointing game,
                 and the attention map inside vs outside the tumour. Draws no random
                 numbers (training unchanged). Report: "WHERE THE EVIDENCE LIES" at each
                 fold's stopping epoch, plus within-site AUC (EGD | UTSW); loc_vs_auc.png.
  --select-by loc  among arms whose AUC is admissible vs --ref-arm, the largest tumour
                 share (--loc-metric occ_en | hires); ties (--loc-tie) -> higher AUC.
  python head_arms_study.py --arms early_reg_kd_e150,early_reg_kd_segatt_e150,\
      early_reg_kd_zatt_e150,early_reg_kd_segzatt_e150,early_reg_kd_gate_e150,\
      early_reg_kd_tumour_e150 --seeds 42,1042,2042 --ref-arm early_reg_kd_e150 \
      --ref-protocol es --loc-every 5 --select-by loc --out /kaggle/working/head_arms_att

v1.4.1
  --stop-epoch N  lock / snapshots: train the final head to epoch N instead of this CV's
                 early-stopping epoch (rebuild a published head); recorded in meta.json.
  The GradCAM column of "WHERE THE EVIDENCE LIES" now explains the class the head predicts
  (sign of the log-odds); v1.4 explained the positive class. occ_en / |HiResCAM| unchanged.
  oof/<arm>__<protocol>__s<seed>.npz also store y_<task>, dev_site, combos (for compare_heads.py).
  The "next (lock read once)" hint no longer adds --epochs for *_e<N> arms.

v1.6 — COMPONENT ABLATION of the proposed model (head_arms.py v1.6, category-5 tags)
  --stage ablation --ref-arm <full model, e.g. x_impute+dcls_e150> --arms <full>,<ablation arms>
  no training: pooled out-of-fold per-subset AUC of (main) the full model minus one component,
  every arm stacked like the full model, + deep head only + statistics only; (deep) every arm
  without the stacker; (stacker) stacker variants on the full arm. Paired patient-bootstrap
  deltas vs the full model for Mean-15, the 7 subsets without T1ce, the 8 with T1ce and the
  4 single sequences. Output <out>/ablation/ (csv per table and task, xlsx, figures, report).
  Stacker(cols=..., use_delta=...) and hc_nested(..., **spec): defaults unchanged.
  sub_w "all4" (tag noss): training on ALL4 only.
v1.6.1 --stage ablation_lock: the same three tables on the lock (held-out patients), from the
  lock folders of every arm (--stage lock --protocol es --posthoc es+hc, seed ensemble); stacker
  variants fitted on the dev out-of-fold predictions exactly as the lock stacker; paired bootstrap
  over the lock patients (--lock-n-boot). Output <out>/ablation_lock/.
v1.6.2 --stage figdata --arm <arm>: per-patient predictions, thresholds and the exact additive
  decomposition of the stacker (lock + external) and the deep XAI input for make_deep_figures.py,
  for stacked_figures.py. No training.
v1.6.3 --stage refit --arms <arms> --refit-from <saved outputs> --hc-egd <new EGD stats>: the statistics
  stacker refitted with other handcrafted statistics on the SAME final heads (no training, CPU): dev
  out-of-fold head probabilities of the first CV seed + the statistics now loaded, C = 0.5, applied to
  every final head's saved lock (and, with --ext-hc, external) probabilities; thresholds from the nested
  stacked dev OOF. A reproduction check first refits with the statistics of the original lock run
  (--refit-old-egd) and compares with the stored stacked ensemble. Writes <out>/lock/<arm>__es__es+hc/ in
  the format of the lock stage (plain_es/ links to the unchanged deep-head files) + stacker_inputs.npz
  (for robust_analysis.py) and <out>/refit/refit_summary.csv; --stage ablation_lock and --stage figdata
  then run on <out> unchanged. ablation_lock / figdata meta.json record the statistics files and whether
  they are blinded (hc_egd_blinded: no value for a sequence absent from the subset).
v1.6.4 blinding enforced in code: every statistic of a sequence that the subset lacks is set to NaN
  (absent -> 0 in the stacker) when the statistics are loaded (dev, held-out and external), whatever the
  file holds; the subset code decides, not the file. With blinded files nothing changes (0 values
  blanked; results identical). A file that needed blanking is reported, and --stage refit stops on it
  (--allow-unblinded overrides).

v1.5.3 (handcrafted stats: label-like column names and one-site columns are reported; an external
  stats column that UTSW never had is taken as NaN, as for UTSW in training)
v1.5.2 (--stage external --ext-hc: the stacked es+hc model on the external cohort)
v1.5.1 (lock screen support; nothing changes for cv / report / posthoc / snapshots)
  lock stages also write deep_lock_probs_s<seed>.csv for every lock seed and, with more
  than one lock seed, the seed ensemble (mean probability of the final heads):
  deep_lock_probs_ens.csv + pooled_locked_deep_ens.csv. The primary files (first lock seed)
  are unchanged.
  --posthoc es+hc also writes the plain 'es' result of the SAME final heads into
  lock/<arm>__es__es+hc/plain_es/ (both candidates from one training run; checkpoints saved there).
  --stage external --ext-from <lock folder>: the frozen final heads on UCSF-PDGM (--ucsf-dir,
  --ucsf-cache, --ucsf-ids); thresholds from the dev out-of-fold predictions; nothing fitted on
  the external cohort. Writes <lock folder>/external_ucsf/.

v1.5 — FOUR-CATEGORY STUDY (arms c1_* .. c4_* and x_<tag>+<tag> of head_arms.py v1.5)
  Training options of the new arms (arm["x"]) are applied in train_arm; with none set, every
  operation and random draw is that of v1.4.1 (R0 reproduces its saved folds).
  --train-epochs N   train at most N epochs of the cosine schedule (same trajectory, the run
                     is a prefix of the full one); saved longer runs are truncated to N, so
                     every arm is compared on the same horizon ('last' = epoch N)
  --eval-every k     saved runs evaluated more often are reduced to the same epoch grid
  --no-report        cv stage: train only (parallel workers); run --stage report afterwards
  --select-by codel  admissible arms (as before) -> largest 1p/19q Mean-15 delta; within 0.005:
                     higher 1p/19q AUC on the 3- and 4-sequence subsets, then higher sequence gain
  New report block SEQUENCE CONSISTENCY: per task the AUC over the 3- and 4-sequence subsets
  ('rich'), the sequence gain (mean AUC change when ONE sequence is added, over the 28
  subset -> superset pairs) and the share of pairs where adding a sequence lowers the AUC,
  the T1ce penalty (without-T1ce minus with-T1ce mean AUC) and 1p/19q within IDH-mutant.
  --stage posthoc    no training: for the saved runs of --arms, post-processing variants of
                     the out-of-fold predictions, all nested in the dev folds:
                       es_task   per-task early stopping (each task its own validation loss)
                       es_ens    mean of the predictions within +-ens-window epochs of the stop
                       submean   prediction at subset S = mean log-odds over every sub-subset
                                 of S (needs the backbone on each sub-subset at test time)
                       subauc    as submean, sub-views weighted by exp(beta x their AUC on
                                 the other folds), beta by inner cross-validation
                       hc        logistic stacking of the head's log-odds with the handcrafted
                                 per-subset intensity statistics (T2/FLAIR ratio = mismatch
                                 proxy), fitted on the other folds
                     posthoc/summary.csv, per_subset.csv, report.txt, selection.json
  --stage lock --posthoc <config>   applies a posthoc configuration to the final head
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.getcwd())
import ab_config as C  # noqa: E402
from ab_common import (build_split, load_labels, load_cache, free, fast_auc,  # noqa: E402
                       full_metrics, fit_thr, make_strata, COMBO_KEYS,
                       expected_calibration_error)
from mmtseg_multitask_heads import usable_tasks, ALL_COMBOS, device  # noqa: E402
import mmtseg_multitask_heads as _MMH  # noqa: E402
MAMBA_OK = bool(getattr(_MMH, "MAMBA_OK", True))
from rsmtmamba_radiomics import logit_adjustment  # noqa: E402
from head_arms import (DEFAULT_ARMS, build_head, recipe, arm_hash,  # noqa: E402
                       count_params, la_ce, kd_loss, ModelEMA, get_arm, is_arm, arm_epochs,
                       arm_x, WT as WT_CH)
from head_arms import MODS as H_MODS  # noqa: E402  (v1.6 ablation row labels)
import re  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="cv", choices=["cv", "report", "lock", "snapshots", "posthoc", "external",
                                                  "ablation", "ablation_lock", "figdata", "refit"],
                help="cv: train/evaluate the arms on the dev folds (+ report); report: "
                     "rebuild tables/figures from saved folds; lock: final head of ONE arm on the "
                     "lock; posthoc: post-processing variants of saved out-of-fold predictions; "
                     "ablation (v1.6): per-subset tables of the component ablation vs --ref-arm")
ap.add_argument("--abl-out", default=None, help="v1.6 ablation stage: output folder "
                "(default <out>/ablation)")
ap.add_argument("--fig-out", default=None, help="v1.6.2 figdata stage: output root (default <out>/figdata)")
ap.add_argument("--fig-external", default=None, help="v1.6.2 figdata: external folder of the deep head "
                "(default <lock folder>/plain_es/external_ucsf; its hc/ subfolder = the stacked model)")
ap.add_argument("--fig-coef-boot", type=int, default=200, help="v1.6.2 figdata: dev bootstrap refits "
                "of the stacker for coefficient CIs")
ap.add_argument("--train-epochs", type=int, default=None,
                help="v1.5: train at most this many epochs of each arm's cosine schedule (the run "
                     "is a prefix of the full one; saved longer runs are truncated to it)")
ap.add_argument("--train-eval-every", type=int, default=0,
                help="v1.5: evaluate the TRAINING split only every k epochs (0 = as --eval-every); it "
                     "only feeds the train - validation gaps (taken at the nearest evaluated epoch); "
                     "the validation split, and so early stopping, keeps --eval-every")
ap.add_argument("--no-report", action="store_true",
                help="v1.5 cv stage: train the arms and exit (parallel workers); then --stage report")
ap.add_argument("--ens-window", type=int, default=6,
                help="v1.5 posthoc es_ens: epochs on each side of the stopping epoch averaged")
ap.add_argument("--posthoc", default="none",
                help="v1.5 lock stage: posthoc configuration applied to the final head (a name of "
                     "posthoc/summary.csv, e.g. es+subauc); 'none' = v1.4 lock")
ap.add_argument("--hc-egd", default=None, help="v1.5: handcrafted per-subset stats, EGD (csv)")
ap.add_argument("--hc-utsw", default=None, help="v1.5: handcrafted per-subset stats, UTSW (csv)")
ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
ap.add_argument("--seeds", default=str(C.SEED),
                help="head-training seeds; the first one is C.SEED to reproduce train_deep")
ap.add_argument("--epochs", type=int, default=None,
                help="cosine schedule length (default 40 = train_deep; lock stage: the schedule "
                     "recorded in selection.json)")
ap.add_argument("--eval-every", type=int, default=1,
                help="evaluate train/validation every k epochs (the last epoch always); the "
                     "early-stopping epoch is chosen among the evaluated epochs")
ap.add_argument("--es-metric", default="loss", choices=["loss", "auc"],
                help="criterion of the 'es' protocol: minimum validation loss (default) or maximum "
                     "validation Mean-15 AUC averaged over the tasks")
ap.add_argument("--select-by", default="gap", choices=["gap", "auc", "loc", "codel"],
                help="selection rule after the admissibility filter: smallest train-val gap "
                     "(default), highest mean AUC among arms whose gap is <= --max-gap (auc), "
                     "largest tumour share of the evidence, --loc-metric (loc; needs --loc-every), "
                     "or largest 1p/19q Mean-15 delta (codel, v1.5)")
ap.add_argument("--max-gap", type=float, default=0.10,
                help="--select-by auc: largest admissible mean train-val Mean-15 AUC gap")
ap.add_argument("--loc-every", type=int, default=0,
                help="v1.4: localisation metrics on the held-out fold every N epochs (and at the "
                     "last epoch); 0 = off. Saved folds without them are retrained when on.")
ap.add_argument("--loc-subsets", default="1111",
                help="subsets for the localisation metrics: comma list of keys (FLAIR T1ce T1 "
                     "T2 bits, e.g. 1111,0111) or 'all'")
ap.add_argument("--loc-metric", default="occ_en", choices=["occ_en", "hires"],
                help="--select-by loc: tumour share of the encoder-occlusion evidence (occ_en) "
                     "or of HiResCAM at the explained map (hires)")
ap.add_argument("--loc-tie", type=float, default=0.02,
                help="--select-by loc: tumour shares within this of the best count as tied")
ap.add_argument("--loc-bs", type=int, default=32,
                help="patients per gradient pass of the localisation metrics (memory)")
ap.add_argument("--eval-bs", type=int, default=128)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--ref-arm", default="base")
ap.add_argument("--ref-protocol", default="last", choices=["last", "es"])
ap.add_argument("--admit-mean", type=float, default=-0.005)
ap.add_argument("--admit-task", type=float, default=-0.02)
ap.add_argument("--gap-tie", type=float, default=0.01)
ap.add_argument("--cache-device", default="auto", choices=["auto", "gpu", "cpu"])
ap.add_argument("--ref-csv", default=None,
                help="pooled_locked_all_subsets.csv of a --deep-cv run: base@last must reproduce cv_auc")
ap.add_argument("--ref-curves", default=None,
                help="deep_curves.csv of a --deep-cv run: base must reproduce the fold curves")
ap.add_argument("--out", default=os.environ.get("HEADS_OUT", "head_arms"))
ap.add_argument("--resume-from", default=None)
ap.add_argument("--time-limit-h", type=float, default=11.5)
ap.add_argument("--smoke", action="store_true",
                help="2 epochs, 3 arms, 50 bootstrap draws, separate output folder")
# lock stage
ap.add_argument("--arm", default=None, help="lock stage: arm (default: selection.json)")
ap.add_argument("--protocol", default=None, choices=[None, "last", "es"],
                help="lock stage: stopping protocol (default: selection.json)")
ap.add_argument("--lock-seeds", default=str(C.SEED),
                help="lock stage: final-head seeds; the first is the reported model, the others "
                     "show the seed spread")
ap.add_argument("--lock-n-boot", type=int, default=2000, help="as --n-boot of the pooled script")
ap.add_argument("--stop-epoch", type=int, default=None,
                help="v1.4.1 lock/snapshots: train the final head to THIS epoch instead of the "
                     "early-stopping epoch of the CV curves (e.g. to rebuild a published head that "
                     "was stopped by a 3-seed CV); recorded as 'pinned' in meta.json")
# snapshots stage
ap.add_argument("--snap-epochs", default="es,60,70,75",
                help="snapshots stage: epochs of the arm's schedule to save and evaluate; 'es' = "
                     "the early-stopping epoch of the final head (as the lock stage)")
ap.add_argument("--snap-out", default="epoch_eval",
                help="snapshots stage: one sub-folder e<epoch>/ per snapshot")
ap.add_argument("--head-ckpt", default=None,
                help="snapshots stage: final_head_s42.pt of the lock stage; used as THE final head "
                     "at the 'es' epoch so the figures match the published lock CSV exactly")
ap.add_argument("--es-csv", default=None,
                help="snapshots stage: pooled_locked_deep.csv of that lock run; copied into the "
                     "'es' folder (its thresholds came from the nested out-of-fold predictions)")
ap.add_argument("--font-scale", type=float, default=1.75,
                help="snapshots stage: font scale of the per-sequence grid figures")
ap.add_argument("--ref-lock-probs", default=None,
                help="deep_lock_probs(_final).csv of the reported head: paired lock test")
ap.add_argument("--ref-table", default=None,
                help="pooled_locked_all_subsets.csv of the reported run: side-by-side lock AUCs")
# inputs (defaults = run_pooled_locked_full.py)
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
ap.add_argument("--cache-egd", default=os.path.join(os.environ.get("EGD_WORK", "ft_ablation"), "caches", "f000_r0"))
ap.add_argument("--cache-utsw", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "caches", "f000_r0"))
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
# v1.5.1 --stage external: frozen final heads of a lock folder on an external cohort (UCSF-PDGM)
ap.add_argument("--ext-from", default=None,
                help="external stage: lock folder holding final_head_s<seed>.pt (e.g. "
                     "<out>/lock/<arm>__es or <out>/lock/<arm>__es__es+hc/plain_es)")
ap.add_argument("--ext-out", default=None, help="external stage: output folder (default "
                "<ext-from>/external_ucsf)")
ap.add_argument("--ucsf-dir", default=os.environ.get("UCSF_PRE", "UCSF_MMTSeg_Preprocessed"), help="holds labels.csv")
ap.add_argument("--ucsf-cache", default=os.path.join(os.environ.get("UCSF_WORK", "ft_ablation_ucsf"), "caches", "f000_r0"))
ap.add_argument("--ucsf-ids", default=os.path.join(os.environ.get("UCSF_WORK", "ft_ablation_ucsf"), "ids.json"))
ap.add_argument("--codel-col", default=None, help="UCSF column of the codel task (default: the "
                "same column name as the training cohort)")
ap.add_argument("--ext-hc", default=None, help="external stage: handcrafted stats csv of the external cohort "
                "(pid, combo, the same columns as the dev stats) -> also evaluates the stacked es+hc model")
ap.add_argument("--refit-from", default=None, help="v1.6.3 refit stage: comma-separated saved outputs (each with "
                "lock/<arm>__es__es+hc/ and runs/), searched in order; read only. --out must be a new folder")
ap.add_argument("--refit-old-egd", default=None, help="v1.6.3 refit stage: EGD statistics of the original lock run, "
                "for the reproduction check (default: the first existing default EGD file)")
ap.add_argument("--refit-force", action="store_true", help="v1.6.3 refit stage: write even if the reproduction "
                "check fails")
ap.add_argument("--allow-unblinded", action="store_true", help="v1.6.3 refit stage: accept statistics that hold "
                "values for sequences absent from the subset (never for the paper)")
args = ap.parse_args()

# the newest selection wins: --out (written by the cv/report stage of this session) before
# --resume-from (an older saved run)
_SEL_FILE = next((p for p in (os.path.join(args.out, "selection.json"),
                              os.path.join(args.resume_from or "", "selection.json"))
                  if args.out and os.path.exists(p)), "")
_SEL0 = json.load(open(_SEL_FILE)) if _SEL_FILE else None
if args.epochs is None:          # lock stage follows the schedule of the selected CV run
    args.epochs = (int(_SEL0.get("default_epochs", _SEL0["schedule_epochs"]))
                   if (args.stage in ("lock", "snapshots") and _SEL0) else 40)
if args.stage in ("lock", "snapshots") and _SEL0 and args.seeds == str(C.SEED):
    args.seeds = ",".join(str(s) for s in _SEL0.get("seeds", [C.SEED]))
if args.smoke:
    args.epochs, args.n_boot, args.lock_n_boot = 2, 50, 50
    if args.arms == ",".join(DEFAULT_ARMS):
        args.arms = "base,early_reg,mlp_reg"
    args.out = args.out.rstrip("/") + "_smoke"

T0 = time.time()
TASKS_ORDER = ("idh", "codel", "grade")
NAMES = {"idh": "IDH", "codel": "1p/19q", "grade": "Grade"}
MODS_LABEL = {"1000": "FLAIR", "0100": "T1ce", "0010": "T1", "0001": "T2",
              "1100": "F+Tc", "1010": "F+T1", "1001": "F+T2", "0110": "Tc+T1",
              "0101": "Tc+T2", "0011": "T1+T2", "1110": "F+Tc+T1", "1101": "F+Tc+T2",
              "1011": "F+T1+T2", "0111": "Tc+T1+T2", "1111": "ALL4"}
K = len(ALL_COMBOS)
K_ALL4 = COMBO_KEYS.index("1111")
WITH_T1CE = np.array([c[1] == "1" for c in COMBO_KEYS])
PROTOCOLS = ("last", "es")
if args.loc_subsets.strip().lower() == "all":
    LOC_KS = list(range(K))
else:
    _loc = [c.strip() for c in args.loc_subsets.split(",") if c.strip()]
    _bad = [c for c in _loc if c not in COMBO_KEYS]
    if _bad or not _loc:
        sys.exit(f"STOP: --loc-subsets {_bad or args.loc_subsets!r}: use keys of {COMBO_KEYS} or 'all'")
    LOC_KS = [COMBO_KEYS.index(c) for c in _loc]
if args.select_by == "loc" and args.loc_every <= 0 and args.stage == "cv":
    sys.exit("STOP: --select-by loc needs the localisation metrics: add --loc-every 5")


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


ARM_LIST = [a.strip() for a in args.arms.split(",") if a.strip()]
for a in ARM_LIST:
    if not is_arm(a):
        sys.exit(f"STOP: unknown arm {a!r}; known: {', '.join(DEFAULT_ARMS)} "
                 f"(append _e<N> for an N-epoch schedule, e.g. early_reg_kd_e150)")
if args.ref_arm not in ARM_LIST and args.stage not in ("lock", "snapshots") and not args.no_report:
    ARM_LIST.insert(0, args.ref_arm)
    log(f"reference arm '{args.ref_arm}' added to the run (every delta is computed against it)")
SEEDS = [int(s) for s in args.seeds.split(",") if s.strip()]

os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
os.makedirs(os.path.join(args.out, "oof"), exist_ok=True)
if args.resume_from and os.path.abspath(args.resume_from) != os.path.abspath(args.out):
    src = os.path.join(args.resume_from, "runs")
    n_cp = 0
    for d in (os.listdir(src) if os.path.isdir(src) else []):
        os.makedirs(os.path.join(args.out, "runs", d), exist_ok=True)
        for fn in os.listdir(os.path.join(src, d)):
            dst = os.path.join(args.out, "runs", d, fn)
            if not os.path.exists(dst):
                shutil.copy(os.path.join(src, d, fn), dst)
                n_cp += 1
    for fn in ("selection.json",):
        if os.path.exists(os.path.join(args.resume_from, fn)) and \
                not os.path.exists(os.path.join(args.out, fn)):
            shutil.copy(os.path.join(args.resume_from, fn), os.path.join(args.out, fn))
    log(f"resumed {n_cp} per-fold result files from {args.resume_from}")

# ═════════════════════════════════════════════════════════════════════════════
# 1. COHORT, LOCK, FOLDS — identical to run_pooled_locked_full.py
# ═════════════════════════════════════════════════════════════════════════════
ids_e = build_split()["cls_ids"]
lab_e = load_labels()[lambda d: d.patient_id.isin(ids_e)].set_index("patient_id").loc[ids_e]
with open(args.utsw_split) as f:
    ids_u = json.load(f)["cls_ids"]
lab_u = (pd.read_csv(os.path.join(args.utsw_dir, "labels.csv"), dtype={"patient_id": str})
         .set_index("patient_id").loc[ids_u])
tasks = usable_tasks(lab_e.reset_index())
ids = list(ids_e) + list(ids_u)
ne = len(ids_e)
site = np.array([0] * ne + [1] * len(ids_u))
y = {t: pd.concat([lab_e[c["col"]], lab_u[c["col"]]]).values.astype(int)
     for t, c in tasks.items()}
TASKS = list(tasks)          # usable_tasks order = loss-accumulation order of train_deep
TK = [t for t in TASKS_ORDER if t in TASKS] + [t for t in TASKS if t not in TASKS_ORDER]

if not os.path.exists(args.lock_json):
    sys.exit(f"STOP: {args.lock_json} not found. This study never carves a lock — run "
             f"run_pooled_locked_full.py once first.")
lock_ids = set(json.load(open(args.lock_json)))
if lock_ids - set(ids):
    sys.exit("STOP: the lock references patients outside this cohort (was the cohort restricted "
             "with --restrict-no-stats?). Run with the same cohort as the locked evaluation.")
lock_mask = np.array([p in lock_ids for p in ids])
dev = np.where(~lock_mask)[0]
lock = np.where(lock_mask)[0]
strata_all = make_strata(pd.concat([lab_e.reset_index(drop=True),
                                    lab_u.reset_index(drop=True)]), tasks) + site * 10
folds = list(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(dev, strata_all[dev]))
DEV_SHA = hashlib.sha1(json.dumps([[ids[i] for i in dev[va]] for _, va in folds]).encode()
                       ).hexdigest()[:12]
log(f"cohort {len(ids)} (EGD {ne} + UTSW {len(ids_u)}); dev {len(dev)}, lock {len(lock)}; "
    f"folds sha {DEV_SHA}; tasks {TASKS}")
for t in TK:
    v = y[t][dev]
    log(f"   {t:<6} dev labelled {int((v >= 0).sum()):>4}  positive {int((v == 1).sum()):>4}")


def _idh_mutant_class():
    """IDH class of the 1p/19q-codeleted tumours (WHO 2021: codeletion implies IDH mutation):
    the IDH label most frequent among dev patients with codel = 1; 1 if undetermined."""
    if not {"idh", "codel"} <= set(y):
        return 1
    m = (y["codel"][dev] == 1) & (y["idh"][dev] >= 0)
    if not m.any():
        return 1
    v = np.bincount(y["idh"][dev][m], minlength=2)
    return int(np.argmax(v))


IDH_MUT = _idh_mutant_class()
if {"idh", "codel"} <= set(y):
    _m = (y["codel"][dev] >= 0) & (y["idh"][dev] >= 0)
    _wt_codel = int(((y["idh"][dev] == 1 - IDH_MUT) & (y["codel"][dev] == 1)).sum())
    _imp = int(((y["codel"][dev] < 0) & (y["idh"][dev] == 1 - IDH_MUT)).sum())
    log(f"   IDH-mutant = class {IDH_MUT}; dev 1p/19q-labelled with IDH label {int(_m.sum())}, of which "
        f"IDH-mutant {int((_m & (y['idh'][dev] == IDH_MUT)).sum())}; codeleted but IDH-wildtype "
        f"{_wt_codel} (should be 0 under WHO 2021); IDH-wildtype without a 1p/19q label {_imp} "
        f"(taken as non-codeleted by the 'impute' arms, training folds only)")

# ═════════════════════════════════════════════════════════════════════════════
# 2. FEATURE CACHE (fp16, pooled order: EGD rows, then UTSW rows)
# ═════════════════════════════════════════════════════════════════════════════
cache_e, cache_u = load_cache(args.cache_egd, ids_e), load_cache(args.cache_utsw, ids_u)
KEYS = ("f_en", "seg_feat", "seg_pred")
for nm, cch, n_exp in (("EGD", cache_e, ne), ("UTSW", cache_u, len(ids_u))):
    if cch["f_en"].shape[0] != n_exp:
        sys.exit(f"STOP: {nm} cache holds {cch['f_en'].shape[0]} patients, cohort {n_exp}")
nbytes = sum(cache_e[k].nbytes + cache_u[k].nbytes for k in KEYS)
cdev = torch.device("cpu")
if device.type == "cuda" and args.cache_device in ("auto", "gpu"):
    free_b = torch.cuda.mem_get_info()[0]
    if args.cache_device == "gpu" or nbytes < 0.6 * free_b:
        cdev = device
G = {k: torch.from_numpy(np.concatenate([np.asarray(cache_e[k]), np.asarray(cache_u[k])], 0))
     .to(cdev) for k in KEYS}
del cache_e, cache_u
free()
assert G["f_en"].shape[0] == len(ids) and G["f_en"].shape[1] == K
log(f"feature cache {nbytes / 1e9:.2f} GB fp16 on {cdev} (fp16 -> fp32 as ab_radiomics.gather)")
DELTA = torch.tensor(ALL_COMBOS, dtype=torch.float32, device=device)
CH_MAIN = int(G["f_en"].shape[2])          # channels of the cached f_en (fused view)


K_SINGLE = [COMBO_KEYS.index(c) for c in ("1000", "0100", "0010", "0001")]   # F, T1ce, T1, T2
# SUBSET[k, j]: subset j is contained in subset k;  SUPERS[k]: strict supersets of k
SUBSET = np.array([[all(b == "0" or a == "1" for a, b in zip(COMBO_KEYS[k], COMBO_KEYS[j]))
                    for j in range(len(COMBO_KEYS))] for k in range(len(COMBO_KEYS))])
SUPERS = [[j for j in range(len(COMBO_KEYS)) if SUBSET[j, k] and j != k]
          for k in range(len(COMBO_KEYS))]
# the 28 (subset, subset + one sequence) pairs and the 3- / 4-sequence subsets
SEQ_PAIRS = [(k, COMBO_KEYS.index(c[:m] + "1" + c[m + 1:]))
             for k, c in enumerate(COMBO_KEYS) for m in range(4) if c[m] == "0"]
RICH = np.array([c.count("1") >= 3 for c in COMBO_KEYS])


def gather(idx, ck, views=False):
    """Cached maps of patients idx at subsets ck. views (v1.5 'views' arms): f_en also carries
    the four singleton views [FLAIR, T1ce, T1, T2]-only, zero for the sequences absent from ck,
    so nothing of an absent sequence reaches the head."""
    i = torch.as_tensor(np.asarray(idx), device=cdev)
    k = torch.as_tensor(np.asarray(ck), device=cdev)
    out = [G[key][i, k].to(device).float() for key in KEYS]
    if views:
        ckn = np.broadcast_to(np.asarray(ck), (len(np.atleast_1d(idx)),))
        avail = torch.tensor([ALL_COMBOS[int(c)] for c in ckn], dtype=torch.float32, device=device)
        sing = [G["f_en"][i, K_SINGLE[m]].to(device).float() * avail[:, m].view(-1, 1, 1, 1, 1)
                for m in range(4)]
        out[0] = torch.cat([out[0]] + sing, 1)
    return out


def _views(model):
    return bool(getattr(model, "views", False))


# ═════════════════════════════════════════════════════════════════════════════
# 3. METRICS
# ═════════════════════════════════════════════════════════════════════════════
def auc_cols(yy, M):
    """AUC of every column of M (ties averaged, = fast_auc per column)."""
    yy = np.asarray(yy)
    n1 = int((yy == 1).sum())
    n0 = len(yy) - n1
    if n0 == 0 or n1 == 0:
        return np.full(M.shape[1], np.nan)
    R = rankdata(M, axis=0)
    return (R[yy == 1].sum(0) - n1 * (n1 + 1) / 2.0) / (n0 * n1)


@torch.no_grad()
def predict(model, idx):
    """Main-head and prelim-head logits (n, K, 2) per task for every patient in
    idx at every subset. Eval mode; draws no random numbers."""
    was = model.training
    model.eval()
    idx = np.asarray(idx, dtype=int)
    L = {t: np.zeros((len(idx), K, 2), np.float32) for t in TASKS}
    Lp = None
    for k in range(K):
        for b0 in range(0, len(idx), args.eval_bs):
            sel = idx[b0:b0 + args.eval_bs]
            f_en, sf, sp = gather(sel, np.full(len(sel), k), _views(model))
            o, pre = model(f_en, sf, sp, DELTA[k].expand(len(sel), -1))
            for t in TASKS:
                L[t][b0:b0 + len(sel), k] = o[t].float().cpu().numpy()
            if pre:
                if Lp is None:
                    Lp = {t: np.zeros((len(idx), K, 2), np.float32) for t in TASKS}
                for t in TASKS:
                    Lp[t][b0:b0 + len(sel), k] = pre[t].float().cpu().numpy()
    model.train(was)
    return L, Lp


def split_metrics(L, Lp, idx, adj):
    """Eval-mode metrics over every (patient, subset) pair of idx — the
    definitions of curve_metrics() in run_pooled_locked_full.py:
      loss_<t>      main-head logit-adjusted CE (used for stopping and figures)
      loss_aux_<t>  + W_AUX x prelim-head CE  (= 'loss' of deep_curves.csv)
      acc / bacc    at P >= 0.5 (the arg-max), auc15 = mean of the 15 subset AUCs."""
    res, tot, tot_aux = {}, 0.0, 0.0
    for t in TASKS:
        yy = y[t][idx]
        m = yy >= 0
        if not m.any():
            continue
        a = adj[t].detach().cpu().view(1, 1, -1)
        tgt = torch.from_numpy(yy[m]).long().view(-1, 1).expand(-1, K).reshape(-1)
        lg = torch.from_numpy(L[t][m])
        l_main = F.cross_entropy((lg + a).reshape(-1, 2), tgt).item()
        l_aux = l_main
        if Lp is not None:
            l_aux = l_main + C.W_AUX * F.cross_entropy(
                (torch.from_numpy(Lp[t][m]) + a).reshape(-1, 2), tgt).item()
        p = torch.softmax(lg, -1)[..., 1].numpy()                  # (n, K)
        yk = np.repeat(yy[m][:, None], K, 1)
        pred = (p >= 0.5).astype(int)
        rec = [float((pred[yk == c] == c).mean()) for c in (0, 1) if (yk == c).any()]
        aucs = auc_cols(yy[m], p)
        res[f"loss_{t}"] = l_main
        res[f"loss_aux_{t}"] = l_aux
        res[f"acc_{t}"] = float((pred == yk).mean())
        res[f"bacc_{t}"] = float(np.mean(rec))
        res[f"auc15_{t}"] = float(np.nanmean(aucs))
        res[f"auc4_{t}"] = float(aucs[K_ALL4])
        tot += l_main
        tot_aux += l_aux
    res["loss"] = tot / max(len(TASKS), 1)         # train_deep divides by the task count
    res["loss_aux"] = tot_aux / max(len(TASKS), 1)
    res["auc15"] = float(np.nanmean([res[f"auc15_{t}"] for t in TASKS if f"auc15_{t}" in res]))
    res["bacc"] = float(np.nanmean([res[f"bacc_{t}"] for t in TASKS if f"bacc_{t}" in res]))
    return res


def _logodds(o):
    """Positive-class log-odds per row of a logit tensor (B, n_cls)."""
    if o.shape[1] == 2:
        return o[:, 1] - o[:, 0]
    return o[:, 1] - torch.logsumexp(torch.cat([o[:, :1], o[:, 2:]], 1), 1)


def _share(mp, occ):
    """Per-sample tumour share of a non-negative map: sum(map x WT occupancy) / sum(map).
    A map spread evenly over the grid scores the mean occupancy (the chance level)."""
    num = (mp * occ).flatten(1).sum(1)
    den = mp.flatten(1).sum(1)
    return torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.full_like(den, float("nan")))


def _point(mp, occ):
    """Pointing game: the map's maximum lies in a block with >= 50% WT, with a one-block
    (16 mm) tolerance."""
    occd = F.max_pool3d(occ, 3, 1, 1).flatten(1)
    am = mp.flatten(1).argmax(1)
    return (occd.gather(1, am[:, None])[:, 0] >= 0.5).float()


LOC_BASE = ("occ_en", "hires", "gradcam", "point")


def loc_metrics(model, idx):
    """Where the head's evidence lies on the held-out fold (no labels needed). Draws no
    random numbers, so switching it on does not change training.
      occ_en_<t>   tumour share of |delta log-odds| when one f_en cell (4^3 grid, 32 mm
                   blocks) is set to zero: causal, at the head's input
      hires_<t>    tumour share of |HiResCAM| (gradient x activation) at the explained map
                   (EarlySegFusionHead.explain = the map make_deep_figures.py explains)
      gradcam_<t>  tumour share of Grad-CAM at the same map, for the class the head
                   predicts (sign of the log-odds; v1.4.1 - v1.4 explained the positive class,
                   whose evidence lies outside the tumour for predicted-negative patients)
      point_<t>    pointing game of |HiResCAM| (maximum in a >= 50 %-WT block, 16 mm tolerance)
      att_in / att_out   mean attention map inside the tumour (WT >= 0.5) and in the
                   background (no WT within 16 mm); ratio = how tumour-focused it is
      chance8 / chance4  tumour share of a uniform map on the 8^3 / 4^3 grid
    Tumour = the frozen segmentation's WT occupancy (the model's own WT, available for
    every patient and subset), not the ground truth. Positive-class log-odds per task."""
    was = model.training
    model.eval()
    idx = np.asarray(idx, dtype=int)
    layer = getattr(model, "explain", None)
    acc = {}

    def add(key, v):
        acc.setdefault(key, []).append(v.detach().float().cpu().numpy())

    for k in LOC_KS:
        for b0 in range(0, len(idx), args.loc_bs):
            sel = idx[b0:b0 + args.loc_bs]
            B = len(sel)
            f_en, sf, sp = gather(sel, np.full(B, k), _views(model))
            delta = DELTA[k].expand(B, -1)
            occ = sp[:, WT_CH:WT_CH + 1].clamp(0.0, 1.0)
            grid4 = tuple(f_en.shape[2:])
            occ4 = F.adaptive_avg_pool3d(occ, grid4)
            add("chance8", occ.flatten(1).mean(1))
            add("chance4", occ4.flatten(1).mean(1))
            if layer is not None:                     # gradient maps at the explained layer
                cap = {}
                hk = layer.register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o))
                try:
                    fe = f_en.detach().clone().requires_grad_(True)   # builds the graph (EMA
                    with torch.enable_grad():                         # weights need no grad)
                        o, _ = model(fe, sf, sp, delta)
                        A = cap["h"]
                        for j, t in enumerate(TASKS):
                            s_t = _logodds(o[t])
                            g = torch.autograd.grad(s_t.sum(), A,
                                                    retain_graph=j < len(TASKS) - 1)[0]
                            hr = (g * A).sum(1, keepdim=True).abs()
                            sg = torch.where(s_t.detach() >= 0, torch.ones_like(s_t),
                                             -torch.ones_like(s_t)).detach().view(-1, 1, 1, 1, 1)
                            gc = F.relu((sg * g.mean((2, 3, 4), keepdim=True) * A
                                         ).sum(1, keepdim=True))
                            add(f"hires_{t}", _share(hr, occ))
                            add(f"gradcam_{t}", _share(gc, occ))
                            add(f"point_{t}", _point(hr, occ))
                finally:
                    hk.remove()
            with torch.no_grad():
                m = model.attention_map(sp) if hasattr(model, "attention_map") else None
                if m is not None:
                    inn = (occ >= 0.5).float()
                    bg = (F.max_pool3d(occ, 3, 1, 1) < 0.05).float()
                    add("att_in", (m * inn).flatten(1).sum(1) / inn.flatten(1).sum(1).clamp_min(1))
                    add("att_out", (m * bg).flatten(1).sum(1) / bg.flatten(1).sum(1).clamp_min(1))
                o0, _ = model(f_en, sf, sp, delta)
                s0 = {t: _logodds(o0[t]) for t in TASKS}
                cells = int(np.prod(grid4))
                D = {t: torch.zeros(B, cells, device=f_en.device) for t in TASKS}
                nc = max(1, args.eval_bs // B)        # occluded copies per forward
                for c0 in range(0, cells, nc):
                    cs = list(range(c0, min(cells, c0 + nc)))
                    n = len(cs)
                    fo = f_en.repeat(n, 1, 1, 1, 1)
                    fv = fo.view(n, B, fo.shape[1], cells)
                    for i_, c in enumerate(cs):
                        fv[i_, :, :, c] = 0
                    oc, _ = model(fo, sf.repeat(n, 1, 1, 1, 1), sp.repeat(n, 1, 1, 1, 1),
                                  delta.repeat(n, 1))
                    for t in TASKS:
                        D[t][:, cs] = (s0[t].repeat(n) - _logodds(oc[t])).view(n, B).T
                for t in TASKS:
                    add(f"occ_en_{t}", _share(D[t].abs().view(B, 1, *grid4), occ4))
    model.train(was)
    out = {key: float(np.nanmean(np.concatenate(v))) for key, v in acc.items()}
    for b in LOC_BASE:
        vals = [out[f"{b}_{t}"] for t in TASKS if f"{b}_{t}" in out]
        if vals:
            out[b] = float(np.nanmean(vals))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# 4. TRAINING (train_deep generalised to the arms)
# ═════════════════════════════════════════════════════════════════════════════
def _chan_std(idx):
    """Per-channel std of the frozen f_en / seg_feat maps over (training patients, every
    subset): (1, C, 1, 1, 1) each. Uses the first 64 patients of idx (sorted): no labels, no
    random numbers."""
    sel = np.sort(np.asarray(idx))[:64]
    acc = {}
    for k in range(K):
        f_en, sf, _ = gather(sel, np.full(len(sel), k))
        for nm, x in (("en", f_en), ("sf", sf)):
            s1, s2, n = acc.get(nm, (0.0, 0.0, 0))
            acc[nm] = (s1 + x.sum((0, 2, 3, 4)), s2 + (x * x).sum((0, 2, 3, 4)),
                       n + x.numel() // x.shape[1])
    out = []
    for nm in ("en", "sf"):
        s1, s2, n = acc[nm]
        var = (s2 / n - (s1 / n) ** 2).clamp_min(1e-12)
        out.append(var.sqrt().view(1, -1, 1, 1, 1))
    return out


def _on_main(f_en, fn, c_main):
    """Apply fn to the fused-view channels only (views arms carry singleton views behind
    them; those stay untouched, so an absent sequence stays exactly zero)."""
    if f_en.shape[1] == c_main:
        return fn(f_en)
    return torch.cat([fn(f_en[:, :c_main]), f_en[:, c_main:]], 1)


def _stats(x):
    mu = x.mean((2, 3, 4), keepdim=True)
    sig = (x.var((2, 3, 4), keepdim=True) + 1e-6).sqrt()
    return mu, sig


def _dsu(x, p):
    """DSU (Li et al., ICLR 2022): channel mean / std of each sample re-drawn from a Gaussian
    whose variance is the batch variance of those statistics; applied with probability p."""
    if x.shape[0] < 2 or float(torch.rand(())) > p:
        return x
    mu, sig = _stats(x)
    s_mu = (mu.var(0, keepdim=True) + 1e-6).sqrt()
    s_sig = (sig.var(0, keepdim=True) + 1e-6).sqrt()
    return (x - mu) / sig * (sig + torch.randn_like(sig) * s_sig) + (mu + torch.randn_like(mu) * s_mu)


def _mixstyle(x, p, alpha=0.1):
    """MixStyle (Zhou et al., ICLR 2021): channel statistics mixed with another patient's."""
    if x.shape[0] < 2 or float(torch.rand(())) > p:
        return x
    mu, sig = _stats(x)
    lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0], 1, 1, 1, 1)).to(x.device)
    perm = torch.randperm(x.shape[0], device=x.device)
    return (x - mu) / sig * (lam * sig + (1 - lam) * sig[perm]) + (lam * mu + (1 - lam) * mu[perm])


def _frofa(x, s, std_c):
    """Frozen-feature augmentation (Bär et al., CVPR 2024), channel-wise: per patient and
    channel a random contrast factor 1 +- s and a brightness shift +- s x channel std."""
    B, C = x.shape[:2]
    mu = x.mean((2, 3, 4), keepdim=True)
    a = 1.0 + s * (2.0 * torch.rand(B, C, 1, 1, 1, device=x.device) - 1.0)
    b = s * std_c * (2.0 * torch.rand(B, C, 1, 1, 1, device=x.device) - 1.0)
    return (x - mu) * a + mu + b


def _ce_vec(logits, target, adj, smoothing):
    """Per-sample logit-adjusted CE (0 where unlabelled) and the labelled mask."""
    m = target >= 0
    ce = F.cross_entropy(logits + adj.view(1, -1), target.clamp_min(0), reduction="none",
                         label_smoothing=smoothing)
    return ce * m.float(), m.float()


def _kd_p(student_logits, teacher_p, T):
    """Distillation to teacher PROBABILITIES (mean of softened views), T^2-scaled."""
    return F.kl_div(F.log_softmax(student_logits / T, 1), teacher_p,
                    reduction="batchmean") * (T * T)


class _ISDA:
    """Online class-conditional feature covariance (Wang et al., NeurIPS 2019, EstimatorCV)."""

    def __init__(self, dim, n_cls, dev):
        self.mean = torch.zeros(n_cls, dim, device=dev)
        self.cov = torch.zeros(n_cls, dim, dim, device=dev)
        self.n = torch.zeros(n_cls, device=dev)

    @torch.no_grad()
    def update(self, f, yv):
        for c in range(self.mean.shape[0]):
            fc = f[yv == c]
            m = fc.shape[0]
            if m == 0:
                continue
            mu = fc.mean(0)
            cb = (fc - mu).T @ (fc - mu) / m
            w = m / float(self.n[c] + m)
            d = self.mean[c] - mu
            self.cov[c] = self.cov[c] * (1 - w) + cb * w + w * (1 - w) * torch.outer(d, d)
            self.mean[c] = self.mean[c] * (1 - w) + mu * w
            self.n[c] += m

    def sigma2(self, W):
        """(n_cls, n_cls): term[y, j] = (w_j - w_y)^T Sigma_y (w_j - w_y)."""
        n = W.shape[0]
        rows = []
        for yc in range(n):
            dW = W - W[yc:yc + 1]                                # (n, D)
            rows.append(((dW @ self.cov[yc]) * dW).sum(1))
        return torch.stack(rows, 0)


def train_arm(arm, tr, va, seed, epochs, stop=None, record=True, fold_tag=0,
              snap_epochs=(), on_snap=None):
    """For arm 'base' every operation and random draw equals train_deep() of
    run_pooled_locked_full.py. stop = train only the first `stop` epochs of the
    `epochs`-epoch cosine schedule (early stopping, the deployed protocol).
    snap_epochs / on_snap: on_snap(epoch, model) is called after those epochs with the
    model used for prediction (EMA copy if any); it draws no random numbers, so the
    snapshots equal separately trained, truncated runs.
    v1.5: the training options of the arm (arm['x']) are applied here; with none set, the
    operations and random draws are those of v1.4.1. --train-epochs caps the CV runs.
    Returns (model used for prediction, curve rows, {epoch: val probabilities})."""
    R = recipe(arm)
    X = arm_x(arm)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = build_head(arm, tasks, idh_mut=IDH_MUT).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=R["lr"], weight_decay=R["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = y                                         # training targets (v1.5 impute: a copy)
    if X.get("codel_impute") and {"idh", "codel"} <= set(y):
        yt = {t: v.copy() for t, v in y.items()}
        imp = (yt["codel"] < 0) & (y["idh"] == 1 - IDH_MUT)
        yt["codel"][imp] = 0
    adj = {t: logit_adjustment(yt[t][tr][yt[t][tr] >= 0], c["n"]) for t, c in tasks.items()}
    ema = ModelEMA(head, R["ema"]) if R["ema"] > 0 else None
    kd = R.get("kd", 0.0)
    if kd > 0 and ema is None:
        raise ValueError(f"arm {arm}: distillation needs the EMA teacher (recipe ema > 0)")
    n_ep = epochs if stop is None else int(stop)
    if stop is None and args.train_epochs:
        n_ep = min(n_ep, int(args.train_epochs))
    rows, vprobs = [], {}
    # ── v1.5 option set-up (nothing here runs for v1.4 arms) ──────────────────────
    views = _views(head)
    c_main = CH_MAIN
    kd_teacher = X.get("kd_teacher", "all4")
    if kd_teacher != "all4" and kd <= 0:
        raise ValueError(f"arm {arm}: kd_teacher {kd_teacher} needs the distillation recipe")
    need_std = any(X.get(k) for k in ("noise_in", "frofa"))
    std_en, std_sf = _chan_std(tr) if need_std else (None, None)
    pos_of = np.full(len(ids), -1)
    pos_of[np.asarray(tr)] = np.arange(len(tr))
    tab, kstar = None, {}
    elr_T = ({t: torch.zeros(len(ids), tasks[t]["n"], device=device) for t in TASKS}
             if X.get("elr") else None)
    isda = {} if X.get("isda") else None
    uw = getattr(head, "uw_logvar", None)
    sub_p = None
    if X.get("sub_w") == "full30":
        sub_p = np.full(K, 0.7 / (K - 1))
        sub_p[K_ALL4] = 0.3
    elif X.get("sub_w") == "all4":                 # v1.6 ablation noss: no subset sampling
        sub_p = np.zeros(K)
        sub_p[K_ALL4] = 1.0
    elif X.get("sub_w") == "size":
        sub_p = np.array([c.count("1") for c in COMBO_KEYS], float)
        sub_p /= sub_p.sum()
    elif X.get("sub_w"):
        raise ValueError(f"sub_w {X['sub_w']!r}")
    sub_mask = torch.as_tensor(SUBSET, device=device)
    special = any(X.get(k) for k in ("mixup", "isda")) or uw is not None

    for ep in range(n_ep):
        head.train()
        perm = rng.permutation(len(tr))
        run_sum, run_n = 0.0, 0
        hit = {t: [0, 0] for t in TASKS}
        w_kd = kd * min(1.0, (ep + 1) / max(R.get("kd_ramp", 1), 1)) if kd > 0 else 0.0
        if kd_teacher != "all4" and ep % max(int(X.get("kd_refresh", 1)), 1) == 0:
            L_, _ = predict(ema.module, tr)            # EMA head on every view of every patient
            tab = {t: torch.from_numpy(L_[t]).to(device) for t in TASKS}
            if kd_teacher == "best":                    # per task, the best single view (train fold)
                for t in TASKS:
                    mm = yt[t][tr] >= 0
                    pp = torch.softmax(tab[t], -1)[..., 1].cpu().numpy()[mm][:, K_SINGLE]
                    a_ = auc_cols(yt[t][tr][mm], pp)
                    kstar[t] = K_SINGLE[int(np.nanargmax(a_))] if np.isfinite(a_).any() else K_ALL4
        lam_isda = float(X.get("isda", 0.0)) * (ep + 1) / max(epochs, 1)
        for b0 in range(0, len(perm), C.BS):
            sel = tr[perm[b0:b0 + C.BS]]
            # train_deep's sample order: EGD members first, then UTSW members
            sel = np.concatenate([sel[sel < ne], sel[sel >= ne]]).astype(int)
            if sub_p is None:
                ck = rng.integers(0, len(ALL_COMBOS), size=len(sel))
            else:
                ck = rng.choice(K, size=len(sel), p=sub_p)
            f_en, sf, sp = gather(sel, ck, views)
            f_en_c, sf_c = f_en, sf                    # clean copies (noisy-student teacher)
            if X.get("noise_in"):
                s_ = float(X["noise_in"])
                f_en = _on_main(f_en, lambda v: v + s_ * std_en * torch.randn_like(v), c_main)
                sf = sf + s_ * std_sf * torch.randn_like(sf)
            if X.get("frofa"):
                s_ = float(X["frofa"])
                f_en = _on_main(f_en, lambda v: _frofa(v, s_, std_en), c_main)
                sf = _frofa(sf, s_, std_sf)
            if X.get("dsu"):
                f_en = _on_main(f_en, lambda v: _dsu(v, float(X["dsu"])), c_main)
                sf = _dsu(sf, float(X["dsu"]))
            if X.get("mixstyle"):
                f_en = _on_main(f_en, lambda v: _mixstyle(v, float(X["mixstyle"])), c_main)
                sf = _mixstyle(sf, float(X["mixstyle"]))
            if X.get("gdrop"):                         # Gaussian (multiplicative) channel noise
                s_ = float(X["gdrop"])
                f_en = f_en * (1.0 + s_ * torch.randn(f_en.shape[0], f_en.shape[1], 1, 1, 1,
                                                       device=f_en.device))
                sf = sf * (1.0 + s_ * torch.randn(sf.shape[0], sf.shape[1], 1, 1, 1, device=sf.device))
            elif R["in_drop"] > 0:          # channel dropout on the frozen maps
                f_en = F.dropout3d(f_en, R["in_drop"], training=True)
                sf = F.dropout3d(sf, R["in_drop"], training=True)
            delta = torch.tensor([ALL_COMBOS[k] for k in ck], dtype=torch.float32, device=device)
            mix = None
            if X.get("mixup") and len(sel) > 1:
                a_ = float(X["mixup"])
                lam = torch.distributions.Beta(a_, a_).sample((len(sel), 1)).to(device)
                mix = (torch.randperm(len(sel), device=device), lam)
            # teacher outputs (no gradient): computed once per step, also reused by SAM
            t_out = t_z = None
            if (w_kd > 0 and kd_teacher == "all4") or X.get("fkd"):
                fe1, sf1, sp1 = gather(sel, np.full(len(sel), K_ALL4), views)
                with torch.no_grad():
                    t_out, _ = ema.module(fe1, sf1, sp1, DELTA[K_ALL4].expand(len(sel), -1))
                    t_z = getattr(ema.module, "last_z", None)
            t_p = None
            if w_kd > 0 and kd_teacher != "all4":
                pos = torch.as_tensor(pos_of[sel], device=device)
                Tt = R["kd_T"]
                t_p = {}
                for t in TASKS:
                    pr = torch.softmax(tab[t][pos] / Tt, -1)              # (B, K, n)
                    if kd_teacher == "views":
                        t_p[t] = pr.mean(1)
                    elif kd_teacher == "uni":
                        t_p[t] = pr[:, K_SINGLE].mean(1)
                    elif kd_teacher == "sub":
                        msk = sub_mask[torch.as_tensor(ck, device=device)].float()
                        t_p[t] = (pr * msk[..., None]).sum(1) / msk.sum(1, keepdim=True)
                    elif kd_teacher == "best":
                        t_p[t] = pr[:, kstar[t]]
                    else:
                        raise ValueError(f"kd_teacher {kd_teacher!r}")
            t_nk = None
            if X.get("noisy_kd") and w_kd > 0:
                with torch.no_grad():
                    t_nk, _ = ema.module(f_en_c, sf_c, sp, delta)
            sup = None
            if X.get("mono"):
                ck2 = np.array([rng.choice(SUPERS[k]) if SUPERS[k] else k for k in ck])
                has = torch.as_tensor(ck2 != ck, device=device).float()
                fe2, sf2, sp2 = gather(sel, ck2, views)
                if R["in_drop"] > 0:
                    fe2 = F.dropout3d(fe2, R["in_drop"], training=True)
                    sf2 = F.dropout3d(sf2, R["in_drop"], training=True)
                d2 = torch.tensor([ALL_COMBOS[k] for k in ck2], dtype=torch.float32, device=device)
                sup = (fe2, sf2, sp2, d2, has)

            def compute():
                if mix is not None:
                    head._mix = mix
                out, pre = head(f_en, sf, sp, delta)
                if mix is not None:
                    head._mix = None
                ex = dict(extra=head.extra_loss, z=head.last_z, zt=dict(head.last_zt),
                          uni=head.uni_out) if hasattr(head, "last_zt") else {}
                loss, cnt = torch.zeros((), device=device), 0
                for t in TASKS:
                    tgt = torch.tensor(yt[t][sel], dtype=torch.long, device=device)
                    if not special:                     # v1.4.1 arithmetic, operation for operation
                        for o, w in ((out[t], 1.0), (pre.get(t) if pre else None, C.W_AUX)):
                            if o is None:
                                continue
                            l = la_ce(o, tgt, adj[t], R["ls"])
                            if l is not None:
                                loss = loss + w * l
                    else:
                        Lt = None
                        for o, w, main in ((out[t], 1.0, True),
                                           (pre.get(t) if pre else None, C.W_AUX, False)):
                            if o is None:
                                continue
                            if main and isda is not None and t in isda and lam_isda > 0:
                                W_ = head.heads[t][1].weight
                                term = isda[t].sigma2(W_)                     # (n, n)
                                o = o + 0.5 * lam_isda * term[tgt.clamp_min(0)]
                            if mix is not None:
                                pm, lm = mix
                                ca, ma = _ce_vec(o, tgt, adj[t], R["ls"])
                                cb, mb = _ce_vec(o, tgt[pm], adj[t], R["ls"])
                                wa, wb = lm[:, 0] * ma, (1 - lm[:, 0]) * mb
                                den = (wa + wb).sum()
                                l = (wa * ca + wb * cb).sum() / den if float(den) > 0 else None
                            else:
                                l = la_ce(o, tgt, adj[t], R["ls"])
                            if l is not None:
                                Lt = w * l if Lt is None else Lt + w * l
                        if Lt is not None:
                            loss = loss + (torch.exp(-uw[t]) * Lt + uw[t] if uw is not None else Lt)
                    cnt += 1
                if w_kd > 0 and kd_teacher == "all4":   # EMA head on the ALL4 view = teacher
                    if mix is None:
                        loss = loss + w_kd * sum(kd_loss(out[t], t_out[t], R["kd_T"]) for t in TASKS)
                    else:
                        pm, lm = mix
                        loss = loss + w_kd * sum(
                            _kd_p(out[t], lm * torch.softmax(t_out[t] / R["kd_T"], 1)
                                  + (1 - lm) * torch.softmax(t_out[t][pm] / R["kd_T"], 1), R["kd_T"])
                            for t in TASKS)
                if t_p is not None:
                    if mix is not None:
                        pm, lm = mix
                        t_pm = {t: lm * t_p[t] + (1 - lm) * t_p[t][pm] for t in TASKS}
                    else:
                        t_pm = t_p
                    loss = loss + w_kd * sum(_kd_p(out[t], t_pm[t], R["kd_T"]) for t in TASKS)
                if t_nk is not None:                    # noisy student: clean same-view teacher
                    loss = loss + float(X["noisy_kd"]) * (w_kd / kd) * sum(
                        kd_loss(out[t], t_nk[t], R["kd_T"]) for t in TASKS)
                if X.get("fkd") and ex.get("z") is not None and t_z is not None:
                    zs, zt_ = ex["z"], t_z
                    loss = loss + float(X["fkd"]) * F.mse_loss(F.layer_norm(zs, zs.shape[1:]),
                                                              F.layer_norm(zt_, zt_.shape[1:]))
                if X.get("bss") and ex.get("z") is not None and ex["z"].shape[0] > 1:
                    sv = torch.linalg.svdvals(ex["z"])
                    loss = loss + float(X["bss"]) * sv[-1].pow(2)
                if elr_T is not None:                   # early-learning regularisation
                    lam_e = float(X["elr"][0])
                    for t in TASKS:
                        p_ = torch.softmax(out[t], 1).clamp(1e-4, 1 - 1e-4)
                        tt = elr_T[t][torch.as_tensor(sel, device=device)]
                        loss = loss + lam_e * torch.log((1.0 - (tt * p_).sum(1)).clamp_min(1e-4)).mean()
                if X.get("uni_aux") and ex.get("uni") is not None:
                    av = delta[:, :4]
                    for t in TASKS:
                        tgt = torch.tensor(yt[t][sel], dtype=torch.long, device=device)
                        lo_ = ex["uni"][t]                                   # (B, 4, n)
                        ce, m_ = _ce_vec(lo_.reshape(-1, lo_.shape[-1]),
                                         tgt.repeat_interleave(4), adj[t], R["ls"])
                        wgt = m_ * av.reshape(-1)
                        if float(wgt.sum()) > 0:
                            loss = loss + float(X["uni_aux"]) * (ce * wgt).sum() / wgt.sum()
                if ex.get("extra") is not None:
                    loss = loss + ex["extra"]
                if sup is not None:                     # monotonicity hinge
                    fe2, sf2, sp2, d2, has = sup
                    out2, _ = head(fe2, sf2, sp2, d2)
                    for t in TASKS:
                        tgt = torch.tensor(yt[t][sel], dtype=torch.long, device=device)
                        c1, m1 = _ce_vec(out[t], tgt, adj[t], R["ls"])
                        c2, _ = _ce_vec(out2[t], tgt, adj[t], R["ls"])
                        wm = m1 * has
                        if float(wm.sum()) > 0:
                            loss = loss + float(X["mono"]) * (F.relu(c2 - c1.detach()) * wm).sum() / wm.sum()
                return loss, cnt, out, ex

            loss, cnt, out, ex = compute()
            if cnt == 0 or not loss.requires_grad:
                continue
            if record:                    # bookkeeping only
                run_sum += float((loss / cnt).detach())
                run_n += 1
                for t in TASKS:
                    yt_ = y[t][sel]
                    mm = yt_ >= 0
                    if mm.any():
                        pr_ = out[t].detach().argmax(1).cpu().numpy()
                        hit[t][0] += int((pr_[mm] == yt_[mm]).sum())
                        hit[t][1] += int(mm.sum())
            (loss / cnt).backward()
            if X.get("sam"):                           # sharpness-aware minimisation
                ps = [p for p in head.parameters() if p.grad is not None]
                with torch.no_grad():
                    gn_ = torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in ps)) + 1e-12
                    eps_ = [float(X["sam"]) * p.grad.detach() / gn_ for p in ps]
                    for p, e_ in zip(ps, eps_):
                        p.add_(e_)
                opt.zero_grad(set_to_none=True)
                loss2, cnt2, _, _ = compute()
                if cnt2 > 0 and loss2.requires_grad:
                    (loss2 / cnt2).backward()
                with torch.no_grad():
                    for p, e_ in zip(ps, eps_):
                        p.sub_(e_)
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(head)
            # v1.5 state updates after the step (ELR targets, ISDA covariances)
            if elr_T is not None:
                beta_e = float(X["elr"][1])
                si = torch.as_tensor(sel, device=device)
                with torch.no_grad():
                    for t in TASKS:
                        p_ = torch.softmax(out[t].detach(), 1).clamp(1e-4, 1 - 1e-4)
                        elr_T[t][si] = beta_e * elr_T[t][si] + (1 - beta_e) * p_ / p_.sum(1, keepdim=True)
            if isda is not None and ex.get("zt"):
                for t in TASKS:
                    tgt_np = yt[t][sel]
                    mm = tgt_np >= 0
                    if mm.any():
                        f_ = ex["zt"][t].detach()[torch.as_tensor(mm, device=device)]
                        if t not in isda:
                            isda[t] = _ISDA(f_.shape[1], tasks[t]["n"], device)
                        isda[t].update(f_, torch.as_tensor(tgt_np[mm], device=device))
        sched.step()
        if on_snap is not None and (ep + 1) in snap_epochs:
            on_snap(ep + 1, ema.module if ema is not None else head)
        if not record:
            continue
        e1 = ep + 1
        base = {"arm": arm, "seed": seed, "fold": fold_tag, "epoch": e1}
        rows.append({**base, "split": "train_running", "loss": run_sum / max(run_n, 1),
                     **{f"acc_{t}": hit[t][0] / max(hit[t][1], 1) for t in TASKS}})
        if e1 % max(args.eval_every, 1) == 0 or e1 == n_ep:
            model = ema.module if ema is not None else head
            tev = args.train_eval_every or args.eval_every
            if e1 % max(tev, 1) == 0 or e1 == n_ep:
                Ltr, Ptr = predict(model, tr)
                rows.append({**base, "split": "train", **split_metrics(Ltr, Ptr, tr, adj)})
            if va is not None:
                Lva, Pva = predict(model, va)
                rows.append({**base, "split": "val", **split_metrics(Lva, Pva, va, adj)})
                vprobs[e1] = {t: torch.softmax(torch.from_numpy(Lva[t]), -1)[..., 1].numpy()
                              .astype(np.float32) for t in TASKS}
                if args.loc_every > 0 and (e1 % args.loc_every == 0 or e1 == n_ep):
                    rows.append({**base, "split": "val_loc", **loc_metrics(model, va)})
    model = ema.module if ema is not None else head
    model.eval()
    return model, rows, vprobs


def run_dir(arm, seed):
    return os.path.join(args.out, "runs", f"{arm}__s{seed}")


_FOLD_MIN = []                                    # minutes of the folds trained by this process
try:
    DEVICE_TAG = (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu") + \
        ("" if MAMBA_OK else " (mamba fallback)")
except Exception:
    DEVICE_TAG = str(device)


def _trained_to(res):
    return int(res["meta"].get("trained_to") or max((r["epoch"] for r in res["rows"]), default=0))


def _harmonise(res):
    """v1.5: a saved run seen through --train-epochs (epochs after it dropped) and
    --eval-every (evaluated epochs off that grid dropped, except the last one), so runs
    trained to different horizons or evaluated more often are compared on the same epochs."""
    cap = _trained_to(res)
    if args.train_epochs:
        cap = min(cap, int(args.train_epochs))
    ev = max(args.eval_every, 1)

    def keep(e, split):
        return e <= cap and (split == "train_running" or e % ev == 0 or e == cap)

    rows = [r for r in res["rows"] if keep(r["epoch"], r.get("split"))]
    vp = {e: v for e, v in res["vprobs"].items() if keep(e, "val")}
    return rows, vp


def load_or_train(arm, seed, train_missing=True):
    """Per-fold results of one (arm, seed); trains the folds that are missing or
    stale (different arm definition, schedule or folds)."""
    d = run_dir(arm, seed)
    os.makedirs(d, exist_ok=True)
    ep_arm = arm_epochs(arm, args.epochs)
    h = arm_hash(arm, ep_arm)
    need = min(ep_arm, int(args.train_epochs)) if args.train_epochs else ep_arm
    rows, VPf, meta = [], {}, {}
    for f, (tr_d, va_d) in enumerate(folds):
        fp = os.path.join(d, f"fold{f}.pkl")
        res = None
        if os.path.exists(fp):
            try:
                with open(fp, "rb") as fh:
                    res = pickle.load(fh)
                res["meta"]["hash"]
            except Exception as e:                # truncated by a killed session
                log(f"  [corrupt] {arm} seed {seed} fold {f + 1}: {type(e).__name__} -> retrained")
                res = None
        if res is not None:
            if res["meta"]["hash"] != h or res["meta"]["dev_sha"] != DEV_SHA:
                log(f"  [stale] {arm} seed {seed} fold {f + 1}: saved with a different arm "
                    f"definition / schedule / folds -> retrained")
                res = None
            elif _trained_to(res) < need:
                log(f"  [short] {arm} seed {seed} fold {f + 1}: saved run ends at epoch "
                    f"{_trained_to(res)} < {need} -> retrained")
                res = None
            elif train_missing and args.loc_every > 0 and \
                    not any(r_.get("split") == "val_loc" for r_ in res["rows"]):
                log(f"  [loc] {arm} seed {seed} fold {f + 1}: saved without localisation "
                    f"metrics -> retrained with them (--loc-every {args.loc_every})")
                res = None
        if res is None:
            if not train_missing:
                return None
            est_h = 1.2 * _FOLD_MIN[-1] / 60 if _FOLD_MIN else 0.0   # last fold took this long
            if (time.time() - T0) / 3600 + est_h > args.time_limit_h:
                log(f"time limit: not starting {arm} seed {seed} fold {f + 1} (elapsed "
                    f"{(time.time() - T0) / 3600:.2f} h + ~{est_h:.2f} h for a fold > "
                    f"{args.time_limit_h} h). Save this version, attach its output and rerun with "
                    f"--resume-from <that folder>.")
                sys.exit(0)
            tf = time.time()
            model, r, vp = train_arm(arm, dev[tr_d], dev[va_d], seed, ep_arm,
                                     fold_tag=f + 1)
            res = {"rows": r, "vprobs": vp,
                   "meta": {"hash": h, "dev_sha": DEV_SHA, "arm": arm, "seed": seed,
                            "epochs": ep_arm, "trained_to": need, "params": count_params(model),
                            "minutes": (time.time() - tf) / 60, "device": DEVICE_TAG}}
            _FOLD_MIN.append((time.time() - tf) / 60)
            del model
            free()
            pickle.dump(res, open(fp + ".tmp", "wb"))
            os.replace(fp + ".tmp", fp)
            sec = time.time() - tf
            log(f"  {arm:<28} seed {seed} fold {f + 1}/5  {sec / 60:.1f} min "
                f"({sec / need:.1f} s/epoch incl. evaluation)")
        r_h, vp_h = _harmonise(res)
        rows += r_h
        VPf[f] = vp_h
        meta[f] = res["meta"]
    return rows, VPf, meta


# ═════════════════════════════════════════════════════════════════════════════
# 5. ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
def crit(df):
    """Per-row early-stopping criterion, to MINIMISE: validation loss, or minus the
    validation Mean-15 AUC averaged over the tasks (--es-metric)."""
    return df["loss"] if args.es_metric == "loss" else -df["auc15"]


def val_loss_table(cv, arm, seed):
    v = cv[(cv.arm == arm) & (cv.seed == seed) & (cv.split == "val")].copy()
    v["_crit"] = crit(v)
    return v.pivot_table(index="epoch", columns="fold", values="_crit")


def crit_curve(cv_val):
    """Criterion averaged over every fold (and seed) per epoch — the final head's stop."""
    v = cv_val.copy()
    v["_crit"] = crit(v)
    return v.groupby("epoch")["_crit"].mean()


def stop_epochs(cv, arm, seed, protocol):
    """{fold (1-based): stopping epoch}. 'es' is nested: fold k's epoch optimises
    the criterion (--es-metric) averaged over the OTHER folds."""
    tab = val_loss_table(cv, arm, seed)
    if protocol == "last":
        return {int(f): int(tab.index.max()) for f in tab.columns}
    return {int(f): int(tab.drop(columns=f).mean(1).idxmin()) for f in tab.columns}


def final_epoch(vl, protocol):
    """Stopping epoch of the final head: last epoch, or the optimum of the
    criterion curve averaged over every fold (and seed); vl is to be minimised."""
    return int(vl.index.max()) if protocol == "last" else int(vl.idxmin())


def oof_probs(VP, cv, arm, seed, protocol):
    ep = stop_epochs(cv, arm, seed, protocol)
    P = {t: np.full((len(dev), K), np.nan, np.float32) for t in TASKS}
    for f, (_, va_d) in enumerate(folds):
        vp = VP[(arm, seed)][f][ep[f + 1]]
        for t in TASKS:
            P[t][va_d] = vp[t]
    return P, ep


def oof_scores(P_list, t):
    """Pooled OOF AUCs of task t, averaged over seeds (per-seed AUCs, then mean)."""
    m = y[t][dev] >= 0
    yy = y[t][dev][m]
    A = np.array([auc_cols(yy, P[t][m]) for P in P_list])             # seeds x K
    a = np.nanmean(A, 0)
    ece = np.nanmean([expected_calibration_error(np.repeat(yy, K), P[t][m].reshape(-1))
                      for P in P_list])
    brier = np.nanmean([float(np.mean((P[t][m] - yy[:, None]) ** 2)) for P in P_list])
    return {"mean15": float(np.nanmean(a)), "all4": float(a[K_ALL4]),
            "with_t1ce": float(np.nanmean(a[WITH_T1CE])),
            "without_t1ce": float(np.nanmean(a[~WITH_T1CE])),
            "ece": float(ece), "brier": float(brier), "per_subset": a}


def seq_stats(a):
    """v1.5 sequence consistency of a per-subset AUC vector (K,): mean AUC over the 3- and
    4-sequence subsets ('rich'), sequence gain = mean AUC change when ONE sequence is added
    (28 subset -> superset pairs) and the share of those pairs where the AUC falls."""
    a = np.asarray(a, float)
    g = np.array([a[k2] - a[k] for k, k2 in SEQ_PAIRS])
    g = g[np.isfinite(g)]
    return {"rich": float(np.nanmean(a[RICH])),
            "sg": float(np.mean(g)) if len(g) else np.nan,
            "sg_neg": float(np.mean(g < 0)) if len(g) else np.nan}


def codel_mut_ix():
    """dev positions (dev order) of 1p/19q-labelled IDH-mutant patients."""
    if not {"idh", "codel"} <= set(y):
        return np.array([], int)
    return np.where((y["codel"][dev] >= 0) & (y["idh"][dev] == IDH_MUT))[0]


def auc4_list(t, P_list, ix):
    yy = y[t][dev][ix]
    if len(np.unique(yy)) < 2:
        return np.nan
    return float(np.mean([auc_cols(yy, P[t][ix][:, [K_ALL4]])[0] for P in P_list]))


BOOT = {}


def boot_draws(t):
    if t not in BOOT:
        m = np.where(y[t][dev] >= 0)[0]
        rng = np.random.default_rng(C.SEED)
        BOOT[t] = (m, [rng.choice(m, len(m), replace=True) for _ in range(args.n_boot)])
    return BOOT[t]


def mean15(t, P_list, ix):
    yy = y[t][dev][ix]
    if len(np.unique(yy)) < 2:
        return np.nan
    return float(np.mean([np.nanmean(auc_cols(yy, P[t][ix])) for P in P_list]))


def paired_delta(t, Pa, Pb):
    """Delta pooled-OOF Mean-15 AUC (a - b), paired patient bootstrap 95% CI."""
    m, draws = boot_draws(t)
    point = mean15(t, Pa, m) - mean15(t, Pb, m)
    ds = np.array([mean15(t, Pa, ix) - mean15(t, Pb, ix) for ix in draws])
    ds = ds[np.isfinite(ds)]
    if not len(ds):
        return point, np.nan, np.nan, np.nan
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))
    return point, float(lo), float(hi), float(max(p, 1.0 / (len(ds) + 1)))


def gaps_at_stop(cv, arm, seed, ep):
    """Mean over folds of train - val at each fold's stopping epoch."""
    c = cv[(cv.arm == arm) & (cv.seed == seed)]
    out = {}
    for f, e in ep.items():
        tr_ = c[(c.fold == f) & (c.epoch == e) & (c.split == "train")]
        va_ = c[(c.fold == f) & (c.epoch == e) & (c.split == "val")]
        if tr_.empty:                 # v1.5 --train-eval-every: nearest evaluated training epoch
            trf = c[(c.fold == f) & (c.split == "train")]
            if len(trf):
                tr_ = trf.loc[[(trf.epoch - e).abs().idxmin()]]
        if tr_.empty or va_.empty:
            continue
        tr_, va_ = tr_.iloc[0], va_.iloc[0]
        for t in TASKS:
            out.setdefault(f"gap_auc_{t}", []).append(tr_[f"auc15_{t}"] - va_[f"auc15_{t}"])
            out.setdefault(f"gap_bacc_{t}", []).append(tr_[f"bacc_{t}"] - va_[f"bacc_{t}"])
            out.setdefault(f"val_bacc_{t}", []).append(va_[f"bacc_{t}"])
            out.setdefault(f"train_auc_{t}", []).append(tr_[f"auc15_{t}"])
        out.setdefault("gap_loss", []).append(va_["loss"] - tr_["loss"])
        out.setdefault("val_loss", []).append(va_["loss"])
        out.setdefault("train_loss", []).append(tr_["loss"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def loc_at_stop(cv, arm, seed, ep):
    """Localisation metrics of each fold at its stopping epoch (the localisation
    evaluation nearest to it, earlier on ties), averaged over the folds."""
    c = cv[(cv.arm == arm) & (cv.seed == seed) & (cv.split == "val_loc")]
    if c.empty:
        return {}
    skip = {"arm", "seed", "fold", "epoch", "split"}
    cols = [k for k in c.columns if k not in skip and c[k].notna().any()]
    acc = {}
    for f, e in ep.items():
        cf = c[c.fold == f].sort_values("epoch")
        if cf.empty:
            continue
        row = cf.loc[(cf.epoch - e).abs().idxmin()]
        for k in cols:
            if pd.notna(row.get(k)):
                acc.setdefault(k, []).append(float(row[k]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def analyse(cv, VP, META, arms_done):
    """summary DataFrame (one row per arm x protocol) + OOF probabilities."""
    rows, OOF = [], {}
    for arm in arms_done:
        seeds = sorted({s for (a, s) in VP if a == arm})
        params = count_params(build_head(arm, tasks))
        minutes = float(np.mean([sum(m["minutes"] for m in META[(arm, s)].values())
                                 for s in seeds]))
        for proto in PROTOCOLS:
            Ps, eps, G_, LOC = [], [], [], []
            for s in seeds:
                P, ep = oof_probs(VP, cv, arm, s, proto)
                Ps.append(P)
                eps.append(np.mean(list(ep.values())))
                G_.append(gaps_at_stop(cv, arm, s, ep))
                LOC.append(loc_at_stop(cv, arm, s, ep))
                np.savez(os.path.join(args.out, "oof", f"{arm}__{proto}__s{s}.npz"),
                         dev_pids=np.array([ids[i] for i in dev]), dev_site=site[dev],
                         combos=np.array(COMBO_KEYS),
                         **{f"y_{t}": y[t][dev] for t in TASKS}, **P)
            OOF[(arm, proto)] = Ps
            # validation-loss curve averaged over every seed and fold of the arm
            cva = cv[(cv.arm == arm) & (cv.split == "val")]
            vl = cva.groupby("epoch").loss.mean()            # validation loss (diagnostics)
            r = {"arm": arm, "protocol": proto, "desc": get_arm(arm)["desc"], "params": params,
                 "schedule": arm_epochs(arm, args.epochs),
                 "seeds": len(seeds), "minutes": round(minutes, 1),
                 "stop_epoch_folds": round(float(np.mean(eps)), 1),
                 "final_head_epoch": final_epoch(crit_curve(cva), proto)}
            for t in TK:
                sc = oof_scores(Ps, t)
                for k_ in ("mean15", "all4", "with_t1ce", "without_t1ce", "ece", "brier"):
                    r[f"{t}_{k_}"] = sc[k_]
                ss = seq_stats(sc["per_subset"])                     # v1.5
                for k_ in ("rich", "sg", "sg_neg"):
                    r[f"{t}_{k_}"] = ss[k_]
                r[f"{t}_t1ce_pen"] = sc["without_t1ce"] - sc["with_t1ce"]
            ixm = codel_mut_ix()
            if len(ixm):
                r["codel_mut_mean15"] = mean15("codel", Ps, ixm)
                r["codel_mut_all4"] = auc4_list("codel", Ps, ixm)
            r["score"] = float(np.mean([r[f"{t}_mean15"] for t in TK]))
            # within-site pooled OOF Mean-15 AUC: a head that recognises the SITE (EGD vs
            # UTSW differ in label mix and in acquisition) scores higher pooled than within
            for t in TK:
                for sn, sv in (("egd", 0), ("utsw", 1)):
                    ix = np.where((site[dev] == sv) & (y[t][dev] >= 0))[0]
                    r[f"{t}_mean15_{sn}"] = mean15(t, Ps, ix) if len(ix) else np.nan
            lk = sorted({k for d_ in LOC for k in d_})
            for k in lk:
                r[f"loc_{k}"] = float(np.nanmean([d_.get(k, np.nan) for d_ in LOC]))
            gm = {k: float(np.mean([g[k] for g in G_ if k in g])) for k in G_[0]}
            for t in TK:
                r[f"{t}_gap_auc"] = gm.get(f"gap_auc_{t}", np.nan)
                r[f"{t}_gap_bacc"] = gm.get(f"gap_bacc_{t}", np.nan)
                r[f"{t}_val_bacc"] = gm.get(f"val_bacc_{t}", np.nan)
                r[f"{t}_train_auc"] = gm.get(f"train_auc_{t}", np.nan)
            r["gap_auc"] = float(np.mean([r[f"{t}_gap_auc"] for t in TK]))
            r["gap_bacc"] = float(np.mean([r[f"{t}_gap_bacc"] for t in TK]))
            r["gap_loss"] = gm.get("gap_loss", np.nan)
            e_stop = r["final_head_epoch"]
            r["val_loss_min_epoch"] = int(vl.idxmin())
            r["val_loss_rise_pct"] = float(100 * (vl.loc[min(e_stop, vl.index.max())] / vl.min() - 1))
            r["val_loss_still_falling"] = bool(vl.idxmin() == vl.index.max())
            rows.append(r)
    summ = pd.DataFrame(rows)
    ref_key = (args.ref_arm, args.ref_protocol)
    if ref_key in OOF:
        for i, r in summ.iterrows():
            for t in TK:
                if (r.arm, r.protocol) == ref_key:
                    d, lo, hi, p = 0.0, 0.0, 0.0, 1.0
                else:
                    d, lo, hi, p = paired_delta(t, OOF[(r.arm, r.protocol)], OOF[ref_key])
                summ.loc[i, f"{t}_delta"] = d
                summ.loc[i, f"{t}_delta_lo"] = lo
                summ.loc[i, f"{t}_delta_hi"] = hi
                summ.loc[i, f"{t}_delta_p"] = p
            summ.loc[i, "delta_mean"] = float(np.mean([summ.loc[i, f"{t}_delta"] for t in TK]))
        ref_gap = float(summ[(summ.arm == ref_key[0]) & (summ.protocol == ref_key[1])].gap_auc.iloc[0])
        summ["gap_reduction_pct"] = 100 * (1 - summ.gap_auc / ref_gap) if ref_gap > 0 else np.nan
    return summ, OOF


def select(summ):
    if "delta_mean" not in summ:
        return None, "reference arm missing"
    ok = (summ.delta_mean >= args.admit_mean) & \
         np.all([summ[f"{t}_delta"] >= args.admit_task for t in TK], axis=0)
    cand = summ[ok].copy()
    if args.select_by == "auc":
        cand = cand[cand.gap_auc <= args.max_gap]
        if cand.empty:
            return None, f"no admissible arm with gap <= {args.max_gap}"
        cand["proto_rank"] = (cand.protocol == "es").astype(int)
        best = cand.score.max()
        tied = cand[cand.score >= best - 0.002]
        pick = tied.sort_values(["gap_auc", "params", "proto_rank"]).iloc[0]
        rule = (f"admissible = mean delta >= {args.admit_mean} and every task delta >= "
                f"{args.admit_task} vs {args.ref_arm}@{args.ref_protocol} (pooled OOF Mean-15 AUC) "
                f"and mean train-val Mean-15 AUC gap <= {args.max_gap}; then highest mean AUC; "
                f"within 0.002 -> smaller gap, fewer parameters, 'last' before 'es'; "
                f"es criterion: validation {args.es_metric}")
        return pick, rule
    if args.select_by == "loc":
        col = f"loc_{args.loc_metric}"
        if col not in cand or cand[col].isna().all():
            return None, (f"no localisation metric {col} (run the cv stage with --loc-every 5) "
                          f"or no admissible arm")
        cand = cand[cand[col].notna()].copy()
        best = cand[col].max()
        tied = cand[cand[col] >= best - args.loc_tie].copy()
        tied["proto_rank"] = (tied.protocol == "es").astype(int)
        pick = tied.sort_values(["score", "params", "proto_rank"],
                                ascending=[False, True, True]).iloc[0]
        rule = (f"admissible = mean delta >= {args.admit_mean} and every task delta >= "
                f"{args.admit_task} vs {args.ref_arm}@{args.ref_protocol} (pooled OOF Mean-15 AUC); "
                f"then largest tumour share of the evidence ({args.loc_metric}, held-out folds at "
                f"the stopping epoch); within {args.loc_tie} -> higher mean AUC, fewer parameters, "
                f"'last' before 'es'; es criterion: validation {args.es_metric}")
        return pick, rule
    if args.select_by == "codel":
        cand = cand[cand.protocol == "es"]          # the protocol is fixed for this study
        if cand.empty or "codel_delta" not in cand:
            return None, "no admissible arm (check --admit-mean / --admit-task) or no 1p/19q task"
        best = cand.codel_delta.max()
        tied = cand[cand.codel_delta >= best - 0.005].copy()
        tied["proto_rank"] = (tied.protocol == "last").astype(int)
        pick = tied.sort_values(["codel_rich", "codel_sg", "params", "proto_rank"],
                                ascending=[False, False, True, True]).iloc[0]
        rule = (f"admissible = mean delta >= {args.admit_mean} and every task delta >= "
                f"{args.admit_task} vs {args.ref_arm}@{args.ref_protocol} (pooled OOF Mean-15 AUC); "
                f"then largest 1p/19q Mean-15 delta; within 0.005 -> higher 1p/19q AUC on the 3- "
                f"and 4-sequence subsets, higher 1p/19q sequence gain, fewer parameters; protocol "
                f"es only; es criterion: validation {args.es_metric}")
        return pick, rule
    if cand.empty:
        return None, "no admissible arm (check --admit-mean / --admit-task)"
    best_gap = cand.gap_auc.min()
    tied = cand[cand.gap_auc <= best_gap + args.gap_tie].copy()
    tied["proto_rank"] = (tied.protocol == "es").astype(int)
    pick = tied.sort_values(["score", "params", "proto_rank"],
                            ascending=[False, True, True]).iloc[0]
    rule = (f"admissible = mean delta >= {args.admit_mean} and every task delta >= "
            f"{args.admit_task} vs {args.ref_arm}@{args.ref_protocol} (pooled OOF Mean-15 AUC); "
            f"then smallest mean train-val Mean-15 AUC gap at the stopping epoch; gaps within "
            f"{args.gap_tie} -> higher mean AUC, fewer parameters, 'last' before 'es'; "
            f"es criterion: validation {args.es_metric}")
    return pick, rule


# ═════════════════════════════════════════════════════════════════════════════
# 6. FIGURES (style of the deep_curves_*.png of run_pooled_locked_full.py)
# ═════════════════════════════════════════════════════════════════════════════
C_TR, C_VA, C_RUN, C_REF = "#1F3A68", "#C0504D", "#8C95A6", "#5F6B80"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _clean(ax, epoch_axis=True):
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if epoch_axis:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_arm(cv, arm, seed, e_star, summ_row):
    plt = _plt()
    c = cv[(cv.arm == arm) & (cv.seed == seed)]
    rows_spec = [("loss", [("loss", "Total loss")] +
                  [(f"loss_{t}", f"{NAMES.get(t, t)} loss") for t in TK]),
                 ("Mean-15 AUC", [("auc15", "Mean over tasks: Mean-15 AUC")] +
                  [(f"auc15_{t}", f"{NAMES.get(t, t)} Mean-15 AUC") for t in TK]),
                 ("balanced accuracy", [("bacc", "Mean over tasks: bAcc")] +
                  [(f"bacc_{t}", f"{NAMES.get(t, t)} balanced accuracy") for t in TK])]
    ncol = 1 + len(TK)
    fig, axs = plt.subplots(3, ncol, figsize=(4.4 * ncol, 10.2), squeeze=False)
    for r, (ylab, panels) in enumerate(rows_spec):
        for j, (col, title) in enumerate(panels):
            ax = axs[r][j]
            for split, color, lab in (("train", C_TR, "train, eval mode"),
                                      ("val", C_VA, "validation")):
                d = c[(c.split == split)]
                if col not in d:
                    continue
                for f in sorted(d.fold.unique()):
                    g = d[d.fold == f]
                    ax.plot(g.epoch, g[col], color=color, alpha=0.25, lw=0.9)
                mu = d.groupby("epoch")[col].mean()
                ax.plot(mu.index, mu.values, color=color, lw=2.2, label=lab + " (mean of folds)")
            ax.axvline(e_star, color=C_REF, ls="--", lw=0.8)
            ax.set_title(title, fontsize=10.5, loc="left")
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylab)
            _clean(ax)
    axs[0][0].legend(fontsize=8, frameon=False)
    gap = summ_row
    fig.suptitle(f"{arm}: {get_arm(arm)['desc']}  ({int(gap['params']):,} parameters, seed {seed})\n"
                 f"dashed line = stopping epoch of the final head ({e_star}); at the stopping "
                 f"epoch train - validation Mean-15 AUC gap " +
                 ", ".join(f"{NAMES.get(t, t)} {gap[f'{t}_gap_auc']:+.3f}" for t in TK),
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"curves_{arm}.png"), dpi=140)
    plt.close(fig)


def plot_overview(cv, summ, arms_done):
    plt = _plt()
    n = len(arms_done)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    # 1) convergence: mean train vs validation loss per arm, shared y
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.4 * nrow), squeeze=False,
                            sharey=True)
    for i, arm in enumerate(arms_done):
        ax = axs[i // ncol][i % ncol]
        c = cv[cv.arm == arm]
        for split, color, lab in (("train", C_TR, "train"), ("val", C_VA, "validation")):
            mu = c[c.split == split].groupby("epoch").loss.mean()
            ax.plot(mu.index, mu.values, color=color, lw=2, label=lab)
        r = summ[(summ.arm == arm) & (summ.protocol == "es")].iloc[0]
        rl = summ[(summ.arm == arm) & (summ.protocol == "last")].iloc[0]
        ax.axvline(r.final_head_epoch, color=C_REF, ls="--", lw=0.8)
        ax.set_title(f"{arm}\nAUC gap {rl.gap_auc:+.3f} (last) / {r.gap_auc:+.3f} (es)",
                     fontsize=9.5, loc="left")
        ax.set_xlabel("epoch")
        _clean(ax)
    for j in range(n, nrow * ncol):
        axs[j // ncol][j % ncol].axis("off")
    axs[0][0].set_ylabel("loss (main head, LA-CE)")
    axs[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("Train vs validation loss per arm (mean of 5 folds; dashed = stopping epoch of "
                 "the final head); AUC gap = train - validation Mean-15 AUC, mean over tasks",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "overview_convergence.png"), dpi=140)
    plt.close(fig)
    # 2) trade-off: validation AUC vs gap, every arm x protocol, direct labels
    panels = [("score", "gap_auc", "Mean over tasks")] + \
             [(f"{t}_mean15", f"{t}_gap_auc", NAMES.get(t, t)) for t in TK]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4), squeeze=False)
    for ax, (ycol, xcol, title) in zip(axs[0], panels):
        for arm in summ.arm.unique():
            pts = {r.protocol: r for _, r in summ[summ.arm == arm].iterrows()}
            if "es" in pts and "last" in pts:     # last -> es: what early stopping changes
                ax.plot([pts["last"][xcol], pts["es"][xcol]], [pts["last"][ycol], pts["es"][ycol]],
                        color=C_TR, lw=0.8, alpha=0.6, zorder=2)
            for proto in ("es", "last"):          # hollow 'last' drawn on top of filled 'es'
                if proto not in pts:
                    continue
                r = pts[proto]
                ref = (arm, proto) == (args.ref_arm, args.ref_protocol)
                ax.scatter(r[xcol], r[ycol], s=80 if ref else 42, marker="*" if ref else "o",
                           facecolor=(C_VA if ref else (C_TR if proto == "es" else "white")),
                           edgecolor=C_VA if ref else C_TR, lw=1.3, zorder=4 if ref else 3)
            r = pts.get("es", pts.get("last"))      # one label per arm, at its 'es' point
            ax.annotate(arm, (r[xcol], r[ycol]), fontsize=6.8, xytext=(5, -3),
                        textcoords="offset points", color="#333333")
        rr = summ[(summ.arm == args.ref_arm) & (summ.protocol == args.ref_protocol)]
        if len(rr):
            ax.axhline(rr[ycol].iloc[0], color=C_REF, lw=0.7, ls=":")
            ax.axvline(rr[xcol].iloc[0], color=C_REF, lw=0.7, ls=":")
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlabel("train - validation Mean-15 AUC at the stopping epoch")
        ax.set_ylabel("pooled out-of-fold Mean-15 AUC")
        _clean(ax, epoch_axis=False)
    fig.suptitle(f"Validation AUC vs generalisation gap per arm: hollow = last epoch, filled = "
                 f"nested early stopping (line joins the two), star = {args.ref_arm}@"
                 f"{args.ref_protocol}; better = up and left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "overview_tradeoff.png"), dpi=140)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# 7. REPRODUCTION CHECKS AGAINST AN EARLIER --deep-cv RUN
# ═════════════════════════════════════════════════════════════════════════════
PAL = ["#1F3A68", "#C0504D", "#2E8B57", "#B26B00", "#6B4C9A", "#0F7B6C", "#8C95A6", "#D4A017"]
MARKS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def plot_loc(summ):
    """Mean Mean-15 AUC vs tumour share of the evidence, one point per arm (es)."""
    if "loc_occ_en" not in summ or summ.loc_occ_en.isna().all():
        return
    plt = _plt()
    es_ = summ[(summ.protocol == "es") & summ.loc_occ_en.notna()]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, col, ch, lab in ((axs[0], "loc_occ_en", "loc_chance4",
                              "f_en occlusion: tumour share of |Δ log-odds|"),
                             (axs[1], "loc_hires", "loc_chance8",
                              "HiResCAM at the explained map: tumour share")):
        if col not in es_:
            ax.axis("off")
            continue
        for j, (_, r) in enumerate(es_.iterrows()):
            ax.scatter(r.score, r[col], s=58, color=PAL[j % len(PAL)],
                       marker=MARKS[j % len(MARKS)], zorder=3, label=r.arm)
        if ch in es_:
            ax.axhline(float(es_[ch].mean()), color=C_REF, ls=":", lw=1)
            ax.text(ax.get_xlim()[0], float(es_[ch].mean()), " chance (uniform map)",
                    va="bottom", fontsize=7.5, color=C_REF)
        ax.set_xlabel("pooled OOF Mean-15 AUC, mean of tasks")
        ax.set_ylabel(lab)
        _clean(ax, epoch_axis=False)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=min(3, len(l_)), fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Accuracy vs where the evidence lies (held-out folds, each fold's stopping "
                 "epoch, protocol es)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.1 + 0.035 * ((len(l_) - 1) // 3), 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"loc_vs_auc.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _verdict(mx, mean):
    if mx < 1e-4:
        return "identical"
    if mean < 0.01:
        return "consistent: GPU training is not bit-deterministic"
    return "NOT reproduced - check that cohort, lock and caches are those of that run"


def check_reference(cv, OOF):
    ref_arm_seed = (args.ref_arm == "base") and (C.SEED in SEEDS)
    if not ref_arm_seed:
        return
    if args.ref_csv and os.path.exists(args.ref_csv):
        ref = pd.read_csv(args.ref_csv, dtype={"combo": str})
        ref["combo"] = ref.combo.str.zfill(4)
        ref = ref[ref.arm == "deep"][["task", "combo", "cv_auc"]]
        P = OOF[("base", "last")][SEEDS.index(C.SEED)]
        diffs = []
        for _, r in ref.iterrows():
            if r.task not in P or not np.isfinite(r.cv_auc):
                continue
            m = y[r.task][dev] >= 0
            a = fast_auc(y[r.task][dev][m], P[r.task][m, COMBO_KEYS.index(r.combo)])
            diffs.append(abs(a - r.cv_auc))
        if diffs:
            log(f"[check] base@last vs --ref-csv cv_auc: max |delta| {max(diffs):.4f}, mean "
                f"{np.mean(diffs):.4f} over {len(diffs)} task x subset cells "
                f"({_verdict(max(diffs), np.mean(diffs))})")
    if args.ref_curves and os.path.exists(args.ref_curves):
        rc = pd.read_csv(args.ref_curves)
        rc = rc[(rc.split == "val") & rc["head"].astype(str).str.startswith("fold")].copy()
        rc["fold"] = rc["head"].str.replace("fold", "").astype(int)
        mine = cv[(cv.arm == "base") & (cv.seed == C.SEED) & (cv.split == "val")]
        mm = rc.merge(mine[["fold", "epoch", "loss_aux"]], on=["fold", "epoch"])
        if len(mm):
            d = (mm["loss"] - mm["loss_aux"]).abs()
            log(f"[check] base validation curves vs --ref-curves: max |delta loss| {d.max():.4f}, "
                f"mean {d.mean():.4f} over {len(mm)} fold-epochs ({_verdict(d.max(), d.mean())})")


# ═════════════════════════════════════════════════════════════════════════════
# 8. REPORT
# ═════════════════════════════════════════════════════════════════════════════
def collect(arms, train_missing):
    rows, VP, META, done = [], {}, {}, []
    for arm in arms:
        ok = True
        for s in SEEDS:
            res = load_or_train(arm, s, train_missing=train_missing)
            if res is None:
                ok = False
                break
            r, vpf, meta = res
            rows += r
            VP[(arm, s)] = vpf
            META[(arm, s)] = meta
        if ok:
            done.append(arm)
            if train_missing:
                log(f"  {arm}: done")
        else:
            log(f"  {arm}: no saved results for every seed -> left out of the report")
    cv = pd.DataFrame(rows)
    return cv, VP, META, done


def report(cv, VP, META, arms_done):
    cv.to_csv(os.path.join(args.out, "curves_long.csv"), index=False)
    summ, OOF = analyse(cv, VP, META, arms_done)
    pick, rule = select(summ)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    check_reference(cv, OOF)
    try:
        for arm in arms_done:
            e_star = int(summ[(summ.arm == arm) & (summ.protocol == "es")].final_head_epoch.iloc[0])
            plot_arm(cv, arm, SEEDS[0], e_star,
                     summ[(summ.arm == arm) & (summ.protocol == "es")].iloc[0])
        plot_overview(cv, summ, arms_done)
        plot_loc(summ)
    except Exception as e:                      # figures must never cost the results
        log(f"[warn] plotting failed: {type(e).__name__}: {e}")

    lines = []
    P_ = lines.append
    P_("=" * 118)
    P_("  HEAD ARMS — pooled out-of-fold (dev only; lock not read)   "
       f"folds sha {DEV_SHA}, seeds {SEEDS}, schedule {args.epochs} epochs (arms *_e<N>: N); "
       f"es criterion: validation {args.es_metric}")
    P_("=" * 118)
    hdr = f"  {'arm@protocol':<30}{'params':>10}{'stop':>6}" + \
          "".join(f"{NAMES.get(t, t) + ' AUC':>12}" for t in TK) + f"{'mean':>7}" + \
          "".join(f"{'d ' + NAMES.get(t, t):>11}" for t in TK) + \
          f"{'gap AUC':>9}{'gap bAcc':>9}{'gap loss':>9}{'ECE':>6}"
    P_(hdr)
    P_("  " + "-" * (len(hdr) - 2))
    for _, r in summ.sort_values(["score"], ascending=False).iterrows():
        P_(f"  {r.arm + '@' + r.protocol:<30}{r.params:>10,}{r.stop_epoch_folds:>6.1f}" +
           "".join(f"{r[f'{t}_mean15']:>12.3f}" for t in TK) + f"{r.score:>7.3f}" +
           "".join(f"{r.get(f'{t}_delta', np.nan):>+11.3f}" for t in TK) +
           f"{r.gap_auc:>+9.3f}{r.gap_bacc:>+9.3f}{r.gap_loss:>+9.3f}"
           f"{np.mean([r[f'{t}_ece'] for t in TK]):>6.3f}")
    P_("")
    P_("  per task at the stopping epoch: train Mean-15 AUC / validation bAcc / train - val bAcc")
    for _, r in summ.iterrows():
        P_(f"  {r.arm + '@' + r.protocol:<30} " + "  ".join(
            f"{NAMES.get(t, t)} {r[f'{t}_train_auc']:.3f} / {r[f'{t}_val_bacc']:.3f} / "
            f"{r[f'{t}_gap_bacc']:+.3f}" for t in TK))
    P_("")
    P_(f"  95% CI of delta vs {args.ref_arm}@{args.ref_protocol} (paired patient bootstrap, "
       f"{args.n_boot} draws):")
    for _, r in summ.iterrows():
        if f"{TK[0]}_delta_lo" in r:
            P_(f"  {r.arm + '@' + r.protocol:<30} " + "  ".join(
                f"{NAMES.get(t, t)} {r[f'{t}_delta']:+.3f} [{r[f'{t}_delta_lo']:+.3f}, "
                f"{r[f'{t}_delta_hi']:+.3f}]" for t in TK))
    P_("")
    P_("  without-T1ce subsets (7) Mean AUC:  " + "  |  ".join(
        f"{r.arm}@{r.protocol} " + " ".join(f"{r[f'{t}_without_t1ce']:.3f}" for t in TK)
        for _, r in summ[summ.protocol == "es"].iterrows()))
    if "loc_occ_en" in summ and summ.loc_occ_en.notna().any():
        es_ = summ[summ.protocol == "es"]
        ch4 = float(np.nanmean(es_.get("loc_chance4", np.nan)))
        ch8 = float(np.nanmean(es_.get("loc_chance8", np.nan)))
        P_("")
        P_(f"  WHERE THE EVIDENCE LIES (held-out folds, each fold's stopping epoch, subsets "
           f"{','.join(COMBO_KEYS[k] for k in LOC_KS)}; tumour = frozen WT map; a uniform map "
           f"scores the chance level)")
        P_(f"  tumour share of: f_en occlusion (causal, 4^3, chance {ch4:.2f}) | |HiResCAM| and "
           f"Grad-CAM of the predicted class at the explained map (8^3, chance {ch8:.2f}) | "
           f"pointing game | attention inside / background")
        hdr2 = (f"  {'arm@protocol':<30}" + "".join(f"{'occ ' + NAMES.get(t, t):>11}" for t in TK)
                + f"{'occ':>7}{'HiRes':>7}{'GradCAM':>9}{'point':>7}{'att in/out':>12}")
        P_(hdr2)
        P_("  " + "-" * (len(hdr2) - 2))
        for _, r in summ.sort_values(["protocol", "loc_occ_en"], ascending=[True, False]).iterrows():
            if pd.isna(r.get("loc_occ_en")):
                continue
            att = (f"{r['loc_att_in']:.2f}/{r['loc_att_out']:.2f}"
                   if pd.notna(r.get("loc_att_in", np.nan)) else "-")
            P_(f"  {r.arm + '@' + r.protocol:<30}" +
               "".join(f"{r.get(f'loc_occ_en_{t}', np.nan):>11.3f}" for t in TK) +
               f"{r.loc_occ_en:>7.3f}{r.get('loc_hires', np.nan):>7.3f}"
               f"{r.get('loc_gradcam', np.nan):>9.3f}{r.get('loc_point', np.nan):>7.2f}{att:>12}")
    if f"{TK[0]}_sg" in summ:
        P_("")
        P_("  SEQUENCE CONSISTENCY (protocol es; pooled OOF): rich = mean AUC over the 3- and "
           "4-sequence subsets; SG = mean AUC change when ONE sequence is added (28 pairs), "
           "%neg = share of those pairs where the AUC falls; T1ce pen = without- minus "
           "with-T1ce mean AUC; 1p/19q mut = within IDH-mutant patients (Mean-15 / ALL4)")
        hdr3 = f"  {'arm@protocol':<30}" + "".join(
            f"{NAMES.get(t, t) + ' rich/ALL4/SG/%neg/T1cePen':>40}" for t in TK) + f"{'1p/19q mut':>16}"
        P_(hdr3)
        P_("  " + "-" * (len(hdr3) - 2))
        for _, r in summ[summ.protocol == "es"].sort_values("score", ascending=False).iterrows():
            P_(f"  {r.arm + '@es':<30}" + "".join(
                f"{r[f'{t}_rich']:>11.3f}{r[f'{t}_all4']:>7.3f}{r[f'{t}_sg']:>+8.3f}"
                f"{100 * r[f'{t}_sg_neg']:>6.0f}%{r[f'{t}_t1ce_pen']:>+8.3f}" for t in TK) +
               (f"{r.get('codel_mut_mean15', np.nan):>9.3f}/{r.get('codel_mut_all4', np.nan):.3f}"
                if "codel_mut_mean15" in r else ""))
    P_("")
    P_("  within-site pooled OOF Mean-15 AUC (EGD | UTSW) vs pooled — a pooled AUC above both "
       "within-site AUCs means part of it comes from telling the sites apart:")
    for _, r in summ[summ.protocol == "es"].iterrows():
        P_(f"  {r.arm + '@es':<30}" + "  ".join(
            f"{NAMES.get(t, t)} {r[f'{t}_mean15']:.3f} ({r.get(f'{t}_mean15_egd', np.nan):.3f} | "
            f"{r.get(f'{t}_mean15_utsw', np.nan):.3f})" for t in TK))
    falling = summ[summ.val_loss_still_falling & (summ.protocol == "last")].arm.tolist()
    if falling:
        P_(f"  [note] validation loss still falling at the last epoch for: {falling} -> a longer "
           f"schedule may help these arms (add them as <arm>_e150)")
    if pick is not None:
        sel = {"arm": pick.arm, "protocol": pick.protocol, "score": float(pick.score),
               "gap_auc": float(pick.gap_auc), "delta_mean": float(pick.delta_mean),
               "final_head_epoch": int(pick.final_head_epoch),
               "schedule_epochs": arm_epochs(pick.arm, args.epochs), "default_epochs": args.epochs,
               "es_metric": args.es_metric, "select_by": args.select_by,
               "params": int(pick.params), "seeds": SEEDS, "rule": rule,
               "loc_metric": args.loc_metric if args.select_by == "loc" else None,
               "loc_value": (float(pick.get(f"loc_{args.loc_metric}"))
                             if pd.notna(pick.get(f"loc_{args.loc_metric}", np.nan)) else None),
               "folds_sha": DEV_SHA,
               "ref": f"{args.ref_arm}@{args.ref_protocol}",
               "train_epochs": args.train_epochs, "eval_every": args.eval_every,
               "lock_command": f"python head_arms_study.py --stage lock --arm {pick.arm} "
                               f"--protocol {pick.protocol}"
                               + ("" if arm_epochs(pick.arm, args.epochs) != args.epochs
                                  else f" --epochs {args.epochs}")
                               + (f" --train-epochs {args.train_epochs} --eval-every "
                                  f"{args.eval_every}" if args.train_epochs else ""),
               "written": datetime.now().isoformat(timespec="seconds")}
        json.dump(sel, open(os.path.join(args.out, "selection.json"), "w"), indent=1)
        P_("")
        P_(f"  SELECTED: {pick.arm}@{pick.protocol}   mean Mean-15 AUC {pick.score:.3f} "
           f"(delta {pick.delta_mean:+.3f}), AUC gap {pick.gap_auc:+.3f} "
           f"({abs(pick.gap_reduction_pct):.0f}% "
           f"{'smaller' if pick.gap_reduction_pct >= 0 else 'larger'} than the reference), "
           f"final head stops at "
           f"epoch {int(pick.final_head_epoch)} of {arm_epochs(pick.arm, args.epochs)}")
        P_(f"  rule: {rule}")
        P_(f"  next (lock read once): {sel['lock_command']}")
    txt = "\n".join(lines)
    print("\n" + txt)
    open(os.path.join(args.out, "report.txt"), "w").write(txt + "\n")
    return summ, OOF


# ═════════════════════════════════════════════════════════════════════════════
# 9. LOCK STAGE — one arm, read once
# ═════════════════════════════════════════════════════════════════════════════
def boot_auc_ci(yy, pp, n_boot=2000, seed=0):
    """= boot_auc_ci of run_pooled_locked_full.py."""
    yy, pp = np.asarray(yy), np.asarray(pp)
    point = fast_auc(yy, pp) if len(np.unique(yy)) == 2 else float("nan")
    rng = np.random.default_rng(seed)
    n = len(yy)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(yy[i])) < 2:
            continue
        bs.append(fast_auc(yy[i], pp[i]))
    if bs:
        return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return point, float("nan"), float("nan")


def deep_records(primary, P_oof, label):
    """Deep-arm rows in the format of run_pooled_locked_full.py: CV metrics from the
    pooled OOF probabilities, threshold = Youden on them, lock metrics at it."""
    recs = []
    for t in TK:
        for k, ckey in enumerate(COMBO_KEYS):
            m = y[t][lock] >= 0
            yy = y[t][lock][m].astype(int)
            pp = primary[t][m, k]
            ok = (m.sum() >= 10) and (len(np.unique(yy)) == 2)
            mm = y[t][dev] >= 0
            yy_cv, pp_cv = y[t][dev][mm].astype(int), P_oof[t][mm, k]
            cv_auc, cv_lo, cv_hi = boot_auc_ci(yy_cv, pp_cv, args.lock_n_boot, C.SEED)
            thr = float(fit_thr(yy_cv, pp_cv))
            cv_met = full_metrics(yy_cv, pp_cv, thr)
            cv_acc = float(((pp_cv >= thr).astype(int) == yy_cv).mean())
            if ok:
                a, lo, hi = boot_auc_ci(yy, pp, args.lock_n_boot, C.SEED)
                met = full_metrics(yy, pp, thr)
                acc = float(((pp >= thr).astype(int) == yy).mean())
            else:
                a = lo = hi = acc = float("nan")
                met = {k_: float("nan") for k_ in ("bacc", "sens", "spec", "ppv", "npv", "f1")}
            recs.append({"task": t, "combo": ckey, "mods": MODS_LABEL[ckey], "arm": "deep",
                         "head_arm": label, "cv_n": int(mm.sum()),
                         "n_lock": int(m.sum()), "thr": thr, "cv_auc": cv_auc,
                         "cv_auc_lo": cv_lo, "cv_auc_hi": cv_hi, "cv_acc": cv_acc,
                         **{f"cv_{k_}": v for k_, v in cv_met.items()},
                         "lock_auc": a, "lock_auc_lo": lo, "lock_auc_hi": hi, "acc": acc,
                         **{k_: met.get(k_, np.nan) for k_ in
                            ("bacc", "sens", "spec", "ppv", "npv", "f1")},
                         "n_imputed": 0})
    return pd.DataFrame(recs)


def write_lock_extras(out_dir, seed_probs, P_oof, label):
    """v1.5.1: per-seed probabilities and, with >1 lock seed, the seed ensemble (mean
    probability) as deep_lock_probs_ens.csv + pooled_locked_deep_ens.csv."""
    def long(pr):
        return pd.DataFrame([{"pid": ids[i], "site": int(site[i]), "combo": c, "mods": MODS_LABEL[c],
                              "task": t, "y": int(y[t][i]), "prob": float(pr[t][j, k])}
                             for k, c in enumerate(COMBO_KEYS) for t in TASKS
                             for j, i in enumerate(lock)])
    for s_, pr in seed_probs:
        long(pr).to_csv(os.path.join(out_dir, f"deep_lock_probs_s{s_}.csv"), index=False)
    if len(seed_probs) > 1:
        ens = {t: np.mean([pr[t] for _, pr in seed_probs], 0) for t in TASKS}
        long(ens).to_csv(os.path.join(out_dir, "deep_lock_probs_ens.csv"), index=False)
        tab = deep_records(ens, P_oof, label + f" (ens {len(seed_probs)} seeds)")
        tab.to_csv(os.path.join(out_dir, "pooled_locked_deep_ens.csv"), index=False)
        print("  seed ensemble (" + f"{len(seed_probs)} final heads): " + "  ".join(
            f"{NAMES.get(t, t)} Mean-15 {tab[tab.task == t].lock_auc.mean():.3f}" for t in TK))


def stage_lock():
    sel = _SEL0
    arm = args.arm or (sel and sel["arm"])
    proto = args.protocol or (sel and sel["protocol"])
    if not arm or not proto:
        sys.exit("STOP: no --arm/--protocol given and no selection.json in --out (run the cv stage "
                 "first, or pass --resume-from <cv output>).")
    if not is_arm(arm):
        sys.exit(f"STOP: unknown arm {arm!r}")
    if sel and sel.get("es_metric", "loss") != args.es_metric and proto == "es":
        log(f"[!] --es-metric {args.es_metric} differs from the selection ({sel.get('es_metric', 'loss')})"
            f" -> using the selection's criterion")
        args.es_metric = sel.get("es_metric", "loss")
    ep_arm = arm_epochs(arm, args.epochs)
    exploratory = (not sel) or (arm, proto) != (sel["arm"], sel["protocol"])
    if exploratory:
        log(f"[!] {arm}@{proto} is not the arm selected by the pre-specified rule "
            f"({'no selection.json on file' if not sel else sel['arm'] + '@' + sel['protocol']}). "
            f"Its lock result is exploratory: report it as such, alongside the selected arm.")
    elif sel.get("folds_sha") not in (None, DEV_SHA):
        sys.exit("STOP: selection.json was made on different dev folds than this cohort.")
    if args.posthoc and args.posthoc != "none":          # v1.5
        if proto != "es":
            sys.exit("STOP: --posthoc configurations are defined on the 'es' protocol")
        stage_lock_posthoc(arm, sel, exploratory)
        return
    # CV results of this arm (stopping epoch + OOF thresholds)
    rows, VP = [], {}
    seeds_cv = []
    for s in SEEDS:
        res = load_or_train(arm, s, train_missing=False)
        if res is not None:
            rows += res[0]
            VP[(arm, s)] = res[1]
            seeds_cv.append(s)
    if not seeds_cv:
        sys.exit(f"STOP: no complete CV results of {arm} for seeds {SEEDS} in {args.out}/runs "
                 f"(same --epochs as the cv stage? --resume-from <cv output>?)")
    cv = pd.DataFrame(rows)
    e_stop = final_epoch(crit_curve(cv[cv.split == "val"]), proto)
    e_cv = e_stop
    if args.stop_epoch:
        log(f"[!] --stop-epoch {args.stop_epoch}: the final head is trained to epoch "
            f"{args.stop_epoch} (this CV's {proto} epoch is {e_cv}); thresholds still come from "
            f"this CV's out-of-fold predictions")
        e_stop = int(args.stop_epoch)
    P_oof, _ = oof_probs(VP, cv, arm, seeds_cv[0], proto)
    log(f"lock stage: {arm}@{proto}; final head trained on {len(dev)} dev patients for {e_stop} of "
        f"{ep_arm} epochs (CV seeds {seeds_cv}); thresholds from the pooled OOF predictions")
    out_dir = os.path.join(args.out, "lock", f"{arm}__{proto}")
    os.makedirs(out_dir, exist_ok=True)

    lock_seeds = [int(s) for s in args.lock_seeds.split(",") if s.strip()]
    per_seed, primary, seed_probs = [], None, []
    for s in lock_seeds:
        tf = time.time()
        model, rows_f, _ = train_arm(arm, dev, None, s, ep_arm, stop=e_stop, record=True,
                                     fold_tag=0)
        torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "arm": arm, "arm_cfg": get_arm(arm), "recipe": recipe(arm),
                    "protocol": proto, "epochs_trained": e_stop, "schedule_epochs": ep_arm,
                    "es_metric": args.es_metric,
                    "seed": s, "folds_sha": DEV_SHA, "tasks": tasks},
                   os.path.join(out_dir, f"final_head_s{s}.pt"))
        pd.DataFrame(rows_f).to_csv(os.path.join(out_dir, f"final_head_s{s}_train_curve.csv"),
                                    index=False)
        L, _ = predict(model, lock)
        probs = {t: torch.softmax(torch.from_numpy(L[t]), -1)[..., 1].numpy() for t in TASKS}
        del model
        free()
        log(f"  final head seed {s}: {(time.time() - tf) / 60:.1f} min")
        if primary is None:
            primary = probs
        seed_probs.append((s, probs))
        r = {"seed": s}
        for t in TK:
            m = y[t][lock] >= 0
            a = auc_cols(y[t][lock][m], probs[t][m])
            r[f"{t}_mean15"], r[f"{t}_all4"] = float(np.nanmean(a)), float(a[K_ALL4])
        per_seed.append(r)

    write_lock_extras(out_dir, seed_probs, P_oof, f"{arm}@{proto}")
    tab = deep_records(primary, P_oof, f"{arm}@{proto}")
    tab.to_csv(os.path.join(out_dir, "pooled_locked_deep.csv"), index=False)
    pd.DataFrame([{"pid": ids[i], "site": int(site[i]), "combo": c, "mods": MODS_LABEL[c],
                   "task": t, "y": int(y[t][i]), "prob": float(primary[t][j, k])}
                  for k, c in enumerate(COMBO_KEYS) for t in TASKS for j, i in enumerate(lock)]
                 ).to_csv(os.path.join(out_dir, "deep_lock_probs.csv"), index=False)

    print("\n" + "=" * 100)
    print(f"  LOCK — {arm}@{proto} ({'EXPLORATORY: not the selected arm' if exploratory else 'selected arm'})")
    print("=" * 100)
    for t in TK:
        s_ = tab[tab.task == t]
        a4 = s_[s_.combo == "1111"].iloc[0]
        print(f"  {NAMES.get(t, t):<7} Mean-15 lock AUC {s_.lock_auc.mean():.3f}   ALL4 {a4.lock_auc:.3f} "
              f"[{a4.lock_auc_lo:.3f}-{a4.lock_auc_hi:.3f}]   bAcc (Mean-15) {s_.bacc.mean() * 100:.1f}%   "
              f"CV Mean-15 {s_.cv_auc.mean():.3f}")
    if len(per_seed) > 1:
        ps = pd.DataFrame(per_seed)
        ps.to_csv(os.path.join(out_dir, "lock_auc_per_seed.csv"), index=False)
        print("  seed spread of the final head (lock Mean-15 / ALL4, mean ± sd over "
              f"{len(ps)} seeds): " + "  ".join(
                  f"{NAMES.get(t, t)} {ps[f'{t}_mean15'].mean():.3f}±{ps[f'{t}_mean15'].std():.3f} / "
                  f"{ps[f'{t}_all4'].mean():.3f}±{ps[f'{t}_all4'].std():.3f}" for t in TK))
    # side by side with the reported table
    if args.ref_table and os.path.exists(args.ref_table):
        ref = pd.read_csv(args.ref_table, dtype={"combo": str})
        ref["combo"] = ref.combo.str.zfill(4)
        ref = ref[ref.arm == "deep"]
        print("  reported deep arm (--ref-table): " + "  ".join(
            f"{NAMES.get(t, t)} Mean-15 {ref[ref.task == t].lock_auc.mean():.3f} / ALL4 "
            f"{ref[(ref.task == t) & (ref.combo == '1111')].lock_auc.iloc[0]:.3f}"
            for t in TK if (ref.task == t).any()))
    # paired lock test vs the reported head's per-patient probabilities
    if args.ref_lock_probs and os.path.exists(args.ref_lock_probs):
        rp = pd.read_csv(args.ref_lock_probs, dtype={"pid": str, "combo": str})
        rp["combo"] = rp.combo.str.zfill(4)
        out_rows = []
        rng_seed = C.SEED
        for t in TK:
            m = y[t][lock] >= 0
            pids = [ids[i] for i in lock[m]]
            R_ = rp[rp.task == t].pivot_table(index="pid", columns="combo", values="prob")
            if not set(pids) <= set(R_.index):
                print(f"  [warn] {t}: --ref-lock-probs lacks {len(set(pids) - set(R_.index))} lock "
                      f"patients -> paired test skipped")
                continue
            Mr = R_.loc[pids, COMBO_KEYS].values
            Mn = primary[t][m]
            yy = y[t][lock][m]
            for name, cols in (("Mean-15", slice(None)), ("ALL4", [K_ALL4])):
                def stat(ix):
                    return float(np.nanmean(auc_cols(yy[ix], Mn[ix][:, cols]))
                                 - np.nanmean(auc_cols(yy[ix], Mr[ix][:, cols])))
                full_ix = np.arange(len(yy))
                d0 = stat(full_ix)
                rng = np.random.default_rng(rng_seed)
                ds = []
                for _ in range(args.lock_n_boot):
                    ix = rng.integers(0, len(yy), len(yy))
                    if len(np.unique(yy[ix])) == 2:
                        ds.append(stat(ix))
                ds = np.array(ds)
                lo, hi = np.percentile(ds, [2.5, 97.5])
                p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))
                out_rows.append({"task": t, "metric": name, "new": float(np.nanmean(
                    auc_cols(yy, Mn[:, cols]))), "ref": float(np.nanmean(auc_cols(yy, Mr[:, cols]))),
                    "delta": d0, "lo": float(lo), "hi": float(hi), "p": float(p), "n": int(len(yy))})
        if out_rows:
            lv = pd.DataFrame(out_rows)
            lv.to_csv(os.path.join(out_dir, "lock_vs_ref.csv"), index=False)
            print(f"  paired lock bootstrap vs --ref-lock-probs ({args.lock_n_boot} draws):")
            for _, r in lv.iterrows():
                print(f"    {NAMES.get(r.task, r.task):<7} {r.metric:<8} new {r.new:.3f}  reported "
                      f"{r.ref:.3f}  delta {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  p={r.p:.3f}")
    json.dump({"arm": arm, "protocol": proto, "exploratory": exploratory,
               "epochs_trained": e_stop, "cv_stop_epoch": e_cv,
               "stop_epoch_pinned": bool(args.stop_epoch),
               "schedule_epochs": ep_arm, "es_metric": args.es_metric,
               "lock_seeds": lock_seeds,
               "cv_seeds": seeds_cv, "folds_sha": DEV_SHA, "n_dev": int(len(dev)),
               "n_lock": int(len(lock)), "written": datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    log(f"lock outputs -> {out_dir}")


# ═════════════════════════════════════════════════════════════════════════════
# 9b. SNAPSHOTS STAGE — one arm, several stopping epochs, one folder each
# ═════════════════════════════════════════════════════════════════════════════
GRID_ORDER = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
              "1110", "1101", "1011", "0111", "1111"]
GRID_METRICS = [("lock_auc", "AUC", 1, 3), ("bacc", "bAcc %", 100, 1), ("sens", "Sens %", 100, 1),
                ("spec", "Spec %", 100, 1), ("ppv", "PPV %", 100, 1), ("npv", "NPV %", 100, 1),
                ("f1", "F1 %", 100, 1)]


def figures_dev_sha():
    """Cohort fingerprint used by make_deep_figures.py to accept a saved head."""
    return hashlib.sha1(json.dumps({"dev": dev.tolist(), "tasks": {t: tasks[t]["col"]
                                                                   for t in tasks}}).encode()
                        ).hexdigest()[:12]


def save_fig_head(state, path, arm, epoch, seed):
    payload = {"sd": {k: v.detach().cpu().clone() for k, v in state.items()},
               "dev_sha": figures_dev_sha(), "seed": seed, "epoch": int(epoch), "arm": arm,
               "schedule_epochs": arm_epochs(arm, args.epochs),
               "tasks": {t: {"col": c["col"], "n": c["n"]} for t, c in tasks.items()}}
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


def plot_grid(tab, path, title):
    """Per-sequence results grid (rows = task x metric, columns = the 15 subsets
    + Mean15), in the layout of the slide grid, font-scaled."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    fsc = args.font_scale
    T = [t for t in TK if (tab.task == t).any()]
    n_rows = 4 + len(T) * len(GRID_METRICS)
    widths = [0.9, 1.2] + [1.0] * 15 + [1.2]
    xs = np.concatenate([[0], np.cumsum(widths)])
    fig_w = 0.62 * xs[-1] * (0.75 + 0.25 * fsc)
    fig_h = 0.30 * n_rows * (0.7 + 0.3 * fsc) + 0.9
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, xs[-1])
    ax.set_ylim(n_rows, 0)
    ax.axis("off")
    band, ink, navy = "#8EA9DB", "#1B1F2A", "#1F3A68"
    base = 7.0 * fsc

    def cell(col, row, text, fill=None, bold=False, color=ink, size=base, ha="center"):
        if fill:
            ax.add_patch(Rectangle((xs[col], row), widths[col], 1, facecolor=fill,
                                   edgecolor="black", lw=0.4))
        else:
            ax.add_patch(Rectangle((xs[col], row), widths[col], 1, facecolor="white",
                                   edgecolor="black", lw=0.4))
        x = xs[col] + (0.08 if ha == "left" else widths[col] / 2)
        ax.text(x, row + 0.55, text, ha=ha, va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=color)

    for r, mname in enumerate(["FLAIR", "T1ce", "T1", "T2"]):
        cell(0, r, "")
        cell(1, r, mname, bold=True, color=navy, ha="left")
        for j, c in enumerate(GRID_ORDER):
            cell(2 + j, r, "●" if c[r] == "1" else "○", color=navy, size=base * 0.9)
        cell(17, r, "Mean15" if r == 1 else "", bold=True, color=navy)
    row = 4
    for t in T:
        sub = tab[tab.task == t].set_index("combo")
        n = int(sub.n_lock.iloc[0])
        r0 = row
        for i, (k, lab, mul, d) in enumerate(GRID_METRICS):
            fill = band if i % 2 == 0 else None
            cell(0, row, "", fill=None)
            cell(1, row, lab, fill=fill, bold=True, ha="left")
            vals = [float(sub.loc[c, k]) * mul for c in GRID_ORDER]
            for j, v in enumerate(vals):
                cell(2 + j, row, f"{v:.{d}f}", fill=fill)
            cell(17, row, f"{np.nanmean(vals):.{d}f}", fill=fill, bold=True)
            row += 1
        ax.text(xs[0] + widths[0] / 2, (r0 + row) / 2,
                f"{ {'idh': 'IDH', 'codel': 'CODEL', 'grade': 'GRADE'}.get(t, t.upper())} (n={n})",
                rotation=90, ha="center", va="center",
                fontsize=base * 1.15, fontweight="bold", color=navy)
        ax.plot([0, xs[-1]], [r0, r0], color="black", lw=1.6)
    ax.plot([0, xs[-1]], [row, row], color="black", lw=1.6)
    ax.set_title(title, loc="left", fontsize=base * 1.25, fontweight="bold", color=navy)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarise(tab, P_oof):
    out = {}
    for t in TK:
        s_ = tab[tab.task == t].set_index("combo")
        a = s_.lock_auc.reindex(COMBO_KEYS).values.astype(float)
        out[t] = {"lock_mean15": float(np.nanmean(a)), "lock_all4": float(a[K_ALL4]),
                  "lock_with_t1ce": float(np.nanmean(a[WITH_T1CE])),
                  "lock_without_t1ce": float(np.nanmean(a[~WITH_T1CE])),
                  "lock_bacc_mean15": float(s_.bacc.mean()),
                  "cv_mean15": float(s_.cv_auc.mean())}
    return out


def stage_snapshots():
    arm = args.arm or (_SEL0 and _SEL0["arm"])
    if not arm or not is_arm(arm):
        sys.exit(f"STOP: --arm missing or unknown ({arm!r})")
    ep_arm = arm_epochs(arm, args.epochs)
    if _SEL0 and _SEL0.get("es_metric", "loss") != args.es_metric:
        args.es_metric = _SEL0.get("es_metric", "loss")     # same criterion as the CV run
    # stopping epoch of the final head = lock stage's rule (CV criterion curve, all seeds)
    rows = []
    for s in SEEDS:
        res = load_or_train(arm, s, train_missing=False)
        if res is not None:
            rows += res[0]
    e_es = None
    if rows:
        cv = pd.DataFrame(rows)
        e_es = final_epoch(crit_curve(cv[cv.split == "val"]), "es")
    if args.stop_epoch:
        e_es = int(args.stop_epoch)
    ck = None
    if args.head_ckpt:
        ck = torch.load(args.head_ckpt, map_location="cpu", weights_only=False)
        if ck.get("arm") != arm:
            sys.exit(f"STOP: --head-ckpt is a {ck.get('arm')} head, not {arm}")
        if e_es is not None and int(ck["epochs_trained"]) != e_es:
            log(f"[!] the checkpoint stopped at epoch {ck['epochs_trained']}, the CV curves give "
                f"{e_es}: using the checkpoint's epoch (it is the head of the published table)")
        e_es = int(ck["epochs_trained"])
    want = []
    for tok in args.snap_epochs.split(","):
        tok = tok.strip()
        if tok == "es":
            if e_es is None:
                sys.exit("STOP: 'es' needs the CV runs of the arm (--resume-from) or --head-ckpt")
            want.append(e_es)
        elif tok:
            want.append(int(tok))
    want = sorted(set(want))
    if max(want) > ep_arm:
        sys.exit(f"STOP: epoch {max(want)} is beyond the {ep_arm}-epoch schedule of {arm}")
    max_ep = max(want)
    seed = SEEDS[0]
    log(f"snapshots stage: {arm} ({ep_arm}-epoch schedule), seed {seed}; snapshots at epochs "
        f"{want} (early-stopping epoch {e_es}); 5 fold heads + 1 final head, each trained once "
        f"to epoch {max_ep}")
    root = args.snap_out
    D = {e: os.path.join(root, f"e{e}") for e in want}
    for d in D.values():
        os.makedirs(os.path.join(d, "deep_heads"), exist_ok=True)

    # ── fold heads: fixed-epoch out-of-fold predictions + heads for the figures
    P_oof = {e: {t: np.full((len(dev), K), np.nan, np.float32) for t in TASKS} for e in want}
    for f, (tr_d, va_d) in enumerate(folds):
        tf = time.time()

        def cb(e, model, f=f, va_d=va_d):
            L, _ = predict(model, dev[va_d])
            for t in TASKS:
                P_oof[e][t][va_d] = torch.softmax(torch.from_numpy(L[t]), -1)[..., 1].numpy()
            save_fig_head(model.state_dict(), os.path.join(D[e], "deep_heads", f"fold{f}.pt"),
                          arm, e, seed)
        train_arm(arm, dev[tr_d], None, seed, ep_arm, stop=max_ep, record=False,
                  snap_epochs=set(want), on_snap=cb)
        free()
        log(f"  fold head {f + 1}/5 trained to epoch {max_ep} ({(time.time() - tf) / 60:.1f} min)")

    # ── final head on all dev patients
    lock_P = {}

    def cbf(e, model):
        L, _ = predict(model, lock)
        lock_P[e] = {t: torch.softmax(torch.from_numpy(L[t]), -1)[..., 1].numpy() for t in TASKS}
        save_fig_head(model.state_dict(), os.path.join(D[e], "deep_heads", "final.pt"),
                      arm, e, seed)
    tf = time.time()
    train_arm(arm, dev, None, seed, ep_arm, stop=max_ep, record=False,
              snap_epochs=set(want), on_snap=cbf)
    free()
    log(f"  final head trained to epoch {max_ep} ({(time.time() - tf) / 60:.1f} min)")

    if ck is not None:                    # the published head replaces the retrained one at e_es
        h = build_head(arm, tasks).to(device)
        h.load_state_dict({k: v.to(device) for k, v in ck["state"].items()}, strict=True)
        h.eval()
        L, _ = predict(h, lock)
        pub = {t: torch.softmax(torch.from_numpy(L[t]), -1)[..., 1].numpy() for t in TASKS}
        dd = {t: float(np.nanmean(auc_cols(y[t][lock][y[t][lock] >= 0], pub[t][y[t][lock] >= 0]))
                       - np.nanmean(auc_cols(y[t][lock][y[t][lock] >= 0],
                                             lock_P[e_es][t][y[t][lock] >= 0]))) for t in TK}
        log("  reproduction: published head minus retrained head, lock Mean-15 AUC: " +
            "  ".join(f"{NAMES.get(t, t)} {v:+.3f}" for t, v in dd.items()) +
            "  (GPU training is not bit-deterministic; the figures use the published head)")
        os.replace(os.path.join(D[e_es], "deep_heads", "final.pt"),
                   os.path.join(D[e_es], "deep_heads", "final_retrained.pt.bak"))
        save_fig_head(h.state_dict(), os.path.join(D[e_es], "deep_heads", "final.pt"),
                      arm, e_es, seed)
        lock_P[e_es] = pub
        del h

    # ── per-epoch outputs
    comp = []
    for e in want:
        d = D[e]
        tab = deep_records(lock_P[e], P_oof[e], f"{arm}@e{e}")
        main_csv = os.path.join(d, "pooled_locked_deep.csv")
        if e == e_es and args.es_csv and os.path.exists(args.es_csv):
            es = pd.read_csv(args.es_csv, dtype={"combo": str})
            es["combo"] = es.combo.str.zfill(4)
            chk = es.merge(tab[["task", "combo", "lock_auc"]], on=["task", "combo"],
                           suffixes=("", "_here"))
            gap = float((chk.lock_auc - chk.lock_auc_here).abs().max())
            tab.to_csv(os.path.join(d, "pooled_locked_deep_fixed_epoch_oof.csv"), index=False)
            if gap < 1e-3:
                es.to_csv(main_csv, index=False)
                tab = es
                log(f"  e{e}: --es-csv reproduced (max |dAUC| {gap:.1e}); it is this folder's "
                    f"table (thresholds from the nested OOF predictions)")
            else:
                tab.to_csv(main_csv, index=False)
                log(f"  [!] e{e}: --es-csv differs from this head by up to {gap:.3f} AUC "
                    f"(no --head-ckpt?) -> the recomputed table is used")
        else:
            tab.to_csv(main_csv, index=False)
        pd.DataFrame([{"pid": ids[i], "site": int(site[i]), "combo": c, "mods": MODS_LABEL[c],
                       "task": t, "y": int(y[t][i]), "prob": float(lock_P[e][t][j, k])}
                      for k, c in enumerate(COMBO_KEYS) for t in TASKS
                      for j, i in enumerate(lock)]
                     ).to_csv(os.path.join(d, "deep_lock_probs.csv"), index=False)
        np.savez(os.path.join(d, "oof_probs_fixed_epoch.npz"),
                 dev_pids=np.array([ids[i] for i in dev]), **P_oof[e])
        tag = "early-stopping epoch (pre-specified head)" if e == e_es else "sensitivity snapshot"
        try:
            plot_grid(tab, os.path.join(d, "per_sequence_grid"),
                      f"{arm}, epoch {e} of {ep_arm} — {tag}; held-out lock (n = {len(lock)})")
        except Exception as ex:
            log(f"  [warn] grid figure failed: {type(ex).__name__}: {ex}")
        sm = summarise(tab, P_oof[e])
        json.dump({"arm": arm, "epoch": e, "schedule_epochs": ep_arm, "seed": seed,
                   "is_early_stopping_epoch": e == e_es, "published_head": bool(ck is not None
                                                                                and e == e_es),
                   "summary": sm}, open(os.path.join(d, "summary.json"), "w"), indent=1)
        for t, v in sm.items():
            comp.append({"epoch": e, "early_stopping_epoch": e == e_es, "task": t, **v})
        log(f"  e{e}: lock Mean-15 " + "  ".join(f"{NAMES.get(t, t)} {sm[t]['lock_mean15']:.3f}"
                                                  for t in TK) + f"  -> {d}")
    cp = pd.DataFrame(comp)
    cp.to_csv(os.path.join(root, "epoch_comparison.csv"), index=False)
    try:
        plt = _plt()
        fsc = args.font_scale
        fig, axs = plt.subplots(1, len(TK), figsize=(4.6 * len(TK), 3.9), squeeze=False)
        for ax, t in zip(axs[0], TK):
            c_ = cp[cp.task == t].sort_values("epoch")
            for col, lab, colr, ls in (("lock_mean15", "lock, Mean-15", C_VA, "-"),
                                       ("lock_without_t1ce", "lock, without T1ce", C_VA, ":"),
                                       ("cv_mean15", "dev OOF, Mean-15", C_TR, "-")):
                ax.plot(c_.epoch, c_[col], marker="o", color=colr, ls=ls, lw=2, label=lab)
            if e_es is not None:
                ax.axvline(e_es, color=C_REF, ls="--", lw=1)
            ax.set_title(NAMES.get(t, t), loc="left", fontsize=10 * fsc)
            ax.set_xlabel("stopping epoch", fontsize=9 * fsc)
            ax.set_ylabel("AUC", fontsize=9 * fsc)
            ax.tick_params(labelsize=8 * fsc)
            ax.set_xticks(want)
            _clean(ax, epoch_axis=False)
        axs[0][0].legend(fontsize=7 * fsc, frameon=False)
        fig.suptitle(f"{arm}: AUC by stopping epoch (dashed = pre-specified early-stopping "
                     f"epoch; the others are a sensitivity analysis)", fontsize=9 * fsc)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(root, f"epoch_comparison.{ext}"), dpi=300)
        plt.close(fig)
    except Exception as ex:
        log(f"[warn] epoch comparison figure failed: {type(ex).__name__}: {ex}")
    with open(os.path.join(root, "README.txt"), "w") as fh:
        fh.write(
            f"{arm}: snapshots of one training run per head (seed {seed}) on the {ep_arm}-epoch "
            f"schedule at epochs {want}.\n"
            f"e{e_es}/ is the early-stopping head (the one locked; "
            f"{'published checkpoint' if ck is not None else 'retrained'}). The other folders "
            f"are a SENSITIVITY analysis of the stopping epoch: they were not used to choose "
            f"the head and must not be, because they are scored on the lock.\n"
            f"Each folder: pooled_locked_deep.csv (deep-arm table), deep_lock_probs.csv "
            f"(per patient), oof_probs_fixed_epoch.npz, per_sequence_grid.png/pdf, "
            f"deep_heads/final.pt + fold0-4.pt (read by make_deep_figures.py).\n")
    log(f"snapshot outputs -> {root}")


# ═════════════════════════════════════════════════════════════════════════════
# 9c. POSTHOC STAGE (v1.5) — no training; every choice nested in the dev folds
# ═════════════════════════════════════════════════════════════════════════════
# name -> (stopping variant, sub-view combination, handcrafted stacking); pre-specified
POSTHOC = {
    "es": ("es", None, False),
    "es+submean": ("es", "mean", False),
    "es+subauc": ("es", "auc", False),
    "es_task": ("es_task", None, False),
    "es_ens": ("es_ens", None, False),
    "es+hc": ("es", None, True),
    "es_task_ens+subauc+hc": ("es_task_ens", "auc", True),
}
BETAS = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 200.0)
HC_EGD = [os.environ.get("EGD_STATS", "egd_stats_15.csv"),
          "./ft_ablation/phase2/baseline_features/handcrafted_pred_15.csv"]
HC_UTSW = [os.environ.get("UTSW_STATS", "utsw_stats_15.csv")]


def _lo(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def views_combine(P, lw=None):
    """P (n, K) probabilities -> (n, K): the prediction at subset k = weighted mean log-odds
    over every non-empty sub-subset of k (k itself included); lw (K,) log-weights, None =
    uniform. At test time this needs the frozen backbone run on each sub-subset."""
    L = _lo(P)
    out = np.empty(P.shape, np.float64)
    for k in range(K):
        ks = np.where(SUBSET[k])[0]
        if lw is None:
            w = np.full(len(ks), 1.0 / len(ks))
        else:
            w = np.exp(lw[ks] - lw[ks].max())
            w /= w.sum()
        out[:, k] = _sig(L[:, ks] @ w)
    return out


def _view_auc(P, yy):
    a = auc_cols(yy, P)
    return np.where(np.isfinite(a), a, 0.5)


def _mean15_rows(P, yy):
    return float(np.nanmean(auc_cols(yy, P))) if len(np.unique(yy)) == 2 else np.nan


def choose_beta(P_t, yv, fold_ids):
    """beta of the AUC-weighted sub-view combination by cross-validation over fold_ids
    (positions in dev order per fold): weights from the other folds, score = pooled Mean-15
    AUC of the held-out folds; ties -> smaller beta (closer to the uniform mean)."""
    best_b, best_s = 0.0, -np.inf
    for b in BETAS:
        pr = np.full(P_t.shape, np.nan)
        for g in range(len(fold_ids)):
            trg = np.concatenate([fold_ids[h] for h in range(len(fold_ids)) if h != g])
            m = yv[trg] >= 0
            pr[fold_ids[g]] = views_combine(P_t[fold_ids[g]], b * _view_auc(P_t[trg][m], yv[trg][m]))
        ix = np.concatenate(fold_ids)
        m = yv[ix] >= 0
        sc = _mean15_rows(pr[ix][m], yv[ix][m])
        if np.isfinite(sc) and sc > best_s + 1e-9:
            best_b, best_s = b, sc
    return best_b


def views_nested(P_t, t, mode):
    """Out-of-fold sub-view combination of task t: for outer fold f the view AUCs and beta
    come from the other four folds only."""
    if mode == "mean":
        return views_combine(P_t), [0.0] * len(folds)
    yv = y[t][dev]
    out = np.array(P_t, np.float64, copy=True)
    betas = []
    for f, (_, va_d) in enumerate(folds):
        oth = [folds[g][1] for g in range(len(folds)) if g != f]
        b = choose_beta(P_t, yv, oth)
        ix = np.concatenate(oth)
        m = yv[ix] >= 0
        out[va_d] = views_combine(P_t[va_d], b * _view_auc(P_t[ix][m], yv[ix][m]))
        betas.append(b)
    return out, betas


_HC = {}


def _read_hc_pair(pe, pu):
    """(N_all, K, F) statistics of the EGD file pe + the UTSW file pu in cohort order (NaN = absent), names.
    v1.6.3: factored out of load_hc (unchanged), so that the refit stage can also read the original files."""
    df = pd.concat([pd.read_csv(pe, dtype={"pid": str, "combo": str}),
                    pd.read_csv(pu, dtype={"pid": str, "combo": str})], ignore_index=True)
    df["combo"] = df.combo.astype(str).str.zfill(4)
    # imaging statistics only: age is not used in this paper (decision of 2026-10-28)
    cols = [c for c in df.columns if c not in ("pid", "combo") and not c.lower().startswith("age")
            and pd.api.types.is_numeric_dtype(df[c])]
    pos = {p: i for i, p in enumerate(ids)}
    df["_i"] = df.pid.map(pos)
    df["_k"] = df.combo.map({c: j for j, c in enumerate(COMBO_KEYS)})
    df = df[df._i.notna() & df._k.notna()]
    X = np.full((len(ids), K, len(cols)), np.nan)
    X[df._i.astype(int).values, df._k.astype(int).values] = df[cols].values.astype(float)
    return X, cols


_HC_SEQS = ("FLAIR", "T1ce", "T1", "T2")          # combo bits, in order


def _hc_owner(c):
    """Sequences a statistic reads: <SEQ>_* -> {SEQ}; ratio_<A>_<B> -> {A, B}; mask statistics -> none."""
    tok = c.split("_")
    if tok[0] in _HC_SEQS:
        return {tok[0]}
    if tok[0] == "ratio":
        return {t_ for t_ in tok[1:] if t_ in _HC_SEQS}
    return set()


def _hc_blinding(X, cols):
    """v1.6.3: per site, the share of (patient, subset) rows with statistics that hold a value for a
    statistic of a sequence ABSENT from the subset. 0 for both sites = blinded."""
    out = {}
    for s_, nm in ((0, "EGD"), (1, "UTSW")):
        ix = np.where(site == s_)[0]
        bad = tot = 0
        for k, ck in enumerate(COMBO_KEYS):
            absent = {_HC_SEQS[b] for b in range(4) if ck[b] == "0"}
            jj = [j for j, c in enumerate(cols) if _hc_owner(c) & absent]
            have = np.isfinite(X[ix, k]).any(1)
            tot += int(have.sum())
            if jj:
                bad += int((np.isfinite(X[ix, k][:, jj]).any(1) & have).sum())
        out[nm] = bad / max(tot, 1)
    return out


def _hc_enforce_blind(X, cols):
    """v1.6.4: NaN for every statistic of a sequence absent from the subset (decided by the subset code,
    not by the file). Returns X (changed in place) and the number of values blanked."""
    nb = 0
    for k, ck in enumerate(COMBO_KEYS):
        absent = {_HC_SEQS[b] for b in range(4) if ck[b] == "0"}
        jj = [j for j, c in enumerate(cols) if _hc_owner(c) & absent]
        if jj:
            nb += int(np.isfinite(X[:, k][:, jj]).sum())
            X[:, k, jj] = np.nan
    return X, nb


def _hc_paths():
    pe = args.hc_egd or next((p for p in HC_EGD if os.path.exists(p)), None)
    pu = args.hc_utsw or next((p for p in HC_UTSW if os.path.exists(p)), None)
    return pe, pu


def _hc_meta(X, cols):
    """v1.6.3: what the meta.json of a stacked result records about the statistics."""
    pe, pu = _hc_paths()
    bl = _hc_blinding(X, cols)
    return {"hc_files": {"egd": os.path.abspath(pe) if pe else None, "utsw": os.path.abspath(pu) if pu else None},
            "hc_sha": {"egd": _sha_file(pe) if pe and os.path.exists(pe) else None,
                       "utsw": _sha_file(pu) if pu and os.path.exists(pu) else None},
            "hc_columns": list(cols), "hc_absent_share": bl, "hc_values_blanked_by_guard": int(_HC.get("blanked", 0)),
            "hc_egd_blinded": bool(bl["EGD"] == 0 and bl["UTSW"] == 0 and _HC.get("blanked", 0) == 0)}


def load_hc():
    """(N_all, K, F) handcrafted per-subset statistics in cohort order (NaN = absent), names."""
    if "X" in _HC:
        return _HC["X"], _HC["cols"]
    pe = args.hc_egd or next((p for p in HC_EGD if os.path.exists(p)), None)
    pu = args.hc_utsw or next((p for p in HC_UTSW if os.path.exists(p)), None)
    if not pe or not pu or not os.path.exists(pe) or not os.path.exists(pu):
        _HC["X"], _HC["cols"] = None, None
        log(f"[warn] handcrafted stats not found (EGD {pe}, UTSW {pu}): hc configurations skipped")
        return None, None
    X, cols = _read_hc_pair(pe, pu)
    X, nb = _hc_enforce_blind(X, cols)
    _HC["blanked"] = nb
    if nb:
        log(f"[!] {nb} values of statistics of sequences ABSENT from their subset were in the files and have been "
            f"set to NaN (v1.6.4 guard): the files were not made by the blinded extractor")
    cov = np.isfinite(X).any(2).mean()
    n_none = int((~np.isfinite(X[dev]).any((1, 2))).sum())
    log(f"handcrafted stats: {os.path.basename(pe)} + {os.path.basename(pu)}, {len(cols)} columns, "
        f"{100 * cov:.0f}% of (patient, subset) cells present; dev patients without any stats "
        f"{n_none} (a 'missing' indicator enters the stacker; regenerate their stats for a fair test)")
    import re as _re
    lab_tok = {"idh", "codel", "1p19q", "grade", "who", "label", "labels", "y", "target", "mgmt", "os",
               "dead", "survival", "sex", "age", "dx", "diagnosis", "site", "cohort"}
    sus = [c for c in cols if set(_re.split(r"[^a-z0-9]+", c.lower())) & lab_tok]
    if sus:
        log(f"[!!] handcrafted columns that look like labels or clinical data: {sus}. They enter the "
            f"stacker; if any is not an image statistic, the stacked results are invalid.")
    e_has = np.isfinite(X[site == 0]).any((0, 1))
    u_has = np.isfinite(X[site == 1]).any((0, 1))
    one = [c for j, c in enumerate(cols) if e_has[j] != u_has[j]]
    if one:
        log(f"[!] columns present for one site only (EGD only: {[c for j, c in enumerate(cols) if e_has[j] and not u_has[j]]}; "
            f"UTSW only: {[c for j, c in enumerate(cols) if u_has[j] and not e_has[j]]}). In the stacker they act "
            f"as a site marker; an external cohort is treated like the site without them.")
    _HC["X"], _HC["cols"] = X, cols
    return X, cols


class Stacker:
    """Logistic stacking per task over (patient, subset) rows: [head log-odds, handcrafted
    stats z-scored on the training rows (absent = 0), subset code, |subset| / 4]; C = 0.5
    (pre-specified). use_head=False gives the handcrafted-only reference.
    v1.6 ablation switches (defaults = the stacker above): cols = indices of the statistics
    kept (None = all; [] = none, then the no-stats flag is dropped too); use_delta=False
    drops the subset code and |subset| / 4."""

    def __init__(self, use_head=True, cols=None, use_delta=True):
        self.use_head = use_head
        self.cols = None if cols is None else list(cols)
        self.use_delta = use_delta

    def _sel(self, H):
        return H if self.cols is None else H[..., self.cols]

    def _X(self, P, H):
        H = self._sel(H)
        n = P.shape[0]
        d = np.repeat(np.array(ALL_COMBOS, float)[None], n, 0)
        parts = [_lo(P)[..., None]] if self.use_head else []
        if H.shape[2]:
            miss = (~np.isfinite(H)).all(2, keepdims=True).astype(float)   # no stats for this row
            Hz = (H - self.mu) / self.sd
            Hz = np.where(np.isfinite(Hz), Hz, 0.0)
            parts += [Hz, miss]
        if self.use_delta:
            parts += [d, d.sum(2, keepdims=True) / 4.0]
        if not parts:
            raise ValueError("stacker without any input")
        return np.concatenate(parts, 2).reshape(n * K, -1)

    def fit(self, P, H, yy):
        from sklearn.linear_model import LogisticRegression
        Hs = self._sel(H)
        flat = Hs.reshape(Hs.shape[0] * Hs.shape[1], Hs.shape[2])
        self.mu = np.nanmean(flat, 0)
        self.sd = np.nanstd(flat, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        self.sd = np.where(np.isfinite(self.sd) & (self.sd > 1e-8), self.sd, 1.0)
        Xr = self._X(P, H)
        yr = np.repeat(yy, K)
        self.lr = LogisticRegression(C=0.5, max_iter=5000).fit(Xr, yr)
        return self

    def predict(self, P, H):
        return self.lr.predict_proba(self._X(P, H))[:, 1].reshape(P.shape[0], K)


def hc_nested(P_t, t, use_head=True, **spec):
    """spec (v1.6): Stacker switches cols / use_delta (ablation stage)."""
    X, _ = load_hc()
    if X is None:
        return None
    Hd = X[dev]
    yv = y[t][dev]
    out = np.full(P_t.shape, np.nan)
    for f, (_, va_d) in enumerate(folds):
        trp = np.concatenate([folds[g][1] for g in range(len(folds)) if g != f])
        trp = trp[yv[trp] >= 0]
        st = Stacker(use_head, **spec).fit(P_t[trp], Hd[trp], yv[trp])
        out[va_d] = st.predict(P_t[va_d], Hd[va_d])
    return out


def task_stop_epochs(cv, arm, seed, t):
    """{fold: epoch}: nested early stopping on task t's own validation criterion."""
    v = cv[(cv.arm == arm) & (cv.seed == seed) & (cv.split == "val")].copy()
    v["_c"] = v[f"loss_{t}"] if args.es_metric == "loss" else -v[f"auc15_{t}"]
    tab = v.pivot_table(index="epoch", columns="fold", values="_c")
    return {int(f): int(tab.drop(columns=f).mean(1).idxmin()) for f in tab.columns}


def oof_variant(VP, cv, arm, seed, proto):
    """Out-of-fold probabilities (dev order) of a stopping variant: es | es_task | es_ens |
    es_task_ens (ens = mean over the evaluated epochs within +-ens_window of the stop)."""
    ep_es = stop_epochs(cv, arm, seed, "es")
    ep_t = {t: task_stop_epochs(cv, arm, seed, t) for t in TASKS} if "task" in proto else None
    P = {t: np.full((len(dev), K), np.nan, np.float64) for t in TASKS}
    for f, (_, va_d) in enumerate(folds):
        vp = VP[(arm, seed)][f]
        evs = np.array(sorted(vp))
        for t in TASKS:
            e0 = (ep_t[t] if ep_t else ep_es)[f + 1]
            if "ens" in proto:
                es_ = evs[np.abs(evs - e0) <= args.ens_window]
                P[t][va_d] = np.mean([vp[int(e)][t] for e in es_], 0)
            else:
                P[t][va_d] = vp[e0][t]
    return P


def posthoc_oof(VP, cv, arm, seed, cfg):
    """Fully nested out-of-fold probabilities of one posthoc configuration (dict per task)."""
    proto, vmode, use_hc = POSTHOC[cfg]
    P = oof_variant(VP, cv, arm, seed, proto)
    for t in TASKS:
        if vmode:
            P[t], _ = views_nested(P[t], t, vmode)
        if use_hc:
            h = hc_nested(P[t], t)
            if h is None:
                return None
            P[t] = h
    return P


def _cfg_metrics(P_list, t):
    sc = oof_scores(P_list, t)
    ss = seq_stats(sc["per_subset"])
    return {"mean15": sc["mean15"], "all4": sc["all4"], "rich": ss["rich"], "sg": ss["sg"],
            "sg_neg": ss["sg_neg"], "t1ce_pen": sc["without_t1ce"] - sc["with_t1ce"],
            "ece": sc["ece"], "per_subset": sc["per_subset"]}


def stage_posthoc():
    out = os.path.join(args.out, "posthoc")
    os.makedirs(out, exist_ok=True)
    cv, VP, META, done = collect(ARM_LIST, train_missing=False)
    if args.ref_arm not in done:
        sys.exit(f"STOP: no saved runs of the reference arm {args.ref_arm} in {args.out}/runs")
    ref_key = (args.ref_arm, "es")
    RES, rows, per_sub = {}, [], []
    for arm in done:
        seeds = sorted({s for (a, s) in VP if a == arm})
        for cfg in POSTHOC:
            Ps = [posthoc_oof(VP, cv, arm, s, cfg) for s in seeds]
            if any(p is None for p in Ps):
                continue
            RES[(arm, cfg)] = Ps
    if load_hc()[0] is not None:                 # handcrafted-only reference (no head)
        Ps0 = []
        for s in sorted({s for (a, s) in VP if a == args.ref_arm}):
            Pr = oof_variant(VP, cv, args.ref_arm, s, "es")
            Ps0.append({t: hc_nested(Pr[t], t, use_head=False) for t in TASKS})
        RES[("handcrafted_only", "hc")] = Ps0
    ixm = codel_mut_ix()
    for (arm, cfg), Ps in RES.items():
        r = {"arm": arm, "config": cfg, "seeds": len(Ps)}
        for t in TK:
            m_ = _cfg_metrics(Ps, t)
            for k_ in ("mean15", "all4", "rich", "sg", "sg_neg", "t1ce_pen", "ece"):
                r[f"{t}_{k_}"] = m_[k_]
            for k, c in enumerate(COMBO_KEYS):
                per_sub.append({"arm": arm, "config": cfg, "task": t, "combo": c,
                                "mods": MODS_LABEL[c], "auc": float(m_["per_subset"][k])})
            if (arm, cfg) == ref_key:
                d, lo, hi, p = 0.0, 0.0, 0.0, 1.0
            else:
                d, lo, hi, p = paired_delta(t, Ps, RES[ref_key])
            r.update({f"{t}_delta": d, f"{t}_delta_lo": lo, f"{t}_delta_hi": hi, f"{t}_delta_p": p})
        if len(ixm):
            r["codel_mut_mean15"] = mean15("codel", Ps, ixm)
            r["codel_mut_all4"] = auc4_list("codel", Ps, ixm)
        r["score"] = float(np.mean([r[f"{t}_mean15"] for t in TK]))
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.DataFrame(per_sub).to_csv(os.path.join(out, "per_subset.csv"), index=False)

    # pre-specified pick: admissible (every task delta >= --admit-task) -> largest 1p/19q delta;
    # within 0.005 -> the simpler configuration (order of POSTHOC); the reference is a candidate
    order = {c: i for i, c in enumerate(POSTHOC)}
    cand = summ[(summ.arm != "handcrafted_only")].copy()
    ok = np.all([cand[f"{t}_delta"] >= args.admit_task for t in TK if t != "codel"], axis=0)
    cand = cand[ok]
    pick = None
    if len(cand) and "codel_delta" in cand:
        best = cand.codel_delta.max()
        tied = cand[cand.codel_delta >= best - 0.005].copy()
        tied["_o"] = tied.config.map(order)
        pick = tied.sort_values(["_o", "codel_rich"], ascending=[True, False]).iloc[0]

    L_ = []
    P_ = L_.append
    P_("=" * 118)
    P_(f"  POSTHOC — out-of-fold post-processing (dev only; lock not read); folds sha {DEV_SHA}; "
       f"reference {args.ref_arm}@es; every choice nested in the dev folds")
    P_("=" * 118)
    hdr = f"  {'arm / config':<46}" + "".join(f"{NAMES.get(t, t) + ' M15 / d':>18}" for t in TK) + \
          f"{'1p/19q rich':>12}{'SG':>8}{'%neg':>6}{'ALL4':>7}{'mut':>7}"
    P_(hdr)
    P_("  " + "-" * (len(hdr) - 2))
    for _, r in summ.sort_values("codel_mean15" if "codel_mean15" in summ else "score",
                                 ascending=False).iterrows():
        P_(f"  {r.arm + ' / ' + r.config:<46}" +
           "".join(f"{r[f'{t}_mean15']:>10.3f} {r[f'{t}_delta']:>+7.3f}" for t in TK) +
           (f"{r['codel_rich']:>12.3f}{r['codel_sg']:>+8.3f}{100 * r['codel_sg_neg']:>5.0f}%"
            f"{r['codel_all4']:>7.3f}{r.get('codel_mut_mean15', np.nan):>7.3f}"
            if "codel_rich" in r else ""))
    P_("")
    P_("  95% CI of the deltas (paired patient bootstrap) for the configurations of the reference arm:")
    for _, r in summ[summ.arm == args.ref_arm].iterrows():
        P_(f"  {r.config:<28}" + "  ".join(
            f"{NAMES.get(t, t)} {r[f'{t}_delta']:+.3f} [{r[f'{t}_delta_lo']:+.3f}, "
            f"{r[f'{t}_delta_hi']:+.3f}]" for t in TK))
    P_("")
    P_("  Notes: submean / subauc need the frozen backbone on every sub-subset of the available "
       "sequences at test time (up to 15 passes for ALL4); hc needs the handcrafted statistics "
       "of the predicted mask; es_task needs one snapshot per task (lock: --posthoc).")
    if pick is not None:
        sel = {"arm": pick.arm, "config": pick.config, "codel_delta": float(pick.codel_delta),
               "lock_command": f"python head_arms_study.py --stage lock --arm {pick.arm} "
                               f"--protocol es --posthoc {pick.config}"
                               + (f" --train-epochs {args.train_epochs} --eval-every "
                                  f"{args.eval_every}" if args.train_epochs else ""),
               "rule": f"every non-1p/19q task delta >= {args.admit_task} vs {args.ref_arm}@es; "
                       f"largest 1p/19q Mean-15 delta; within 0.005 the simpler configuration",
               "written": datetime.now().isoformat(timespec="seconds")}
        json.dump(sel, open(os.path.join(out, "selection.json"), "w"), indent=1)
        P_(f"  PICK: {pick.arm} / {pick.config}  (1p/19q Mean-15 delta {pick.codel_delta:+.3f})")
        P_(f"  next (lock read once, together with any trained change): {sel['lock_command']}")
    txt = "\n".join(L_)
    print("\n" + txt)
    open(os.path.join(out, "report.txt"), "w").write(txt + "\n")
    try:
        _posthoc_figure(pd.DataFrame(per_sub), out, pick)
    except Exception as e:                      # figures must never cost the results
        log(f"[warn] posthoc figure failed: {type(e).__name__}: {e}")
    log(f"posthoc outputs -> {out}")


def _posthoc_figure(ps, out, pick):
    """Per-subset 1p/19q AUC: reference es vs the picked configuration (grid order)."""
    plt = _plt()
    order = ["1000", "0100", "0010", "0001", "1100", "1010", "1001", "0110", "0101", "0011",
             "1110", "1101", "1011", "0111", "1111"]
    t = "codel" if "codel" in TASKS else TK[0]
    lines = [(args.ref_arm, "es", "reference (es)", C_REF)]
    if pick is not None and (pick.arm, pick.config) != (args.ref_arm, "es"):
        lines.append((pick.arm, pick.config, f"{pick.arm} / {pick.config}", C_VA))
    for cfg, col in (("es+submean", "#2E8B57"), ("es+subauc", "#B26B00")):
        if (args.ref_arm, cfg) not in [(a, c) for a, c, _, _ in lines]:
            lines.append((args.ref_arm, cfg, f"reference / {cfg}", col))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for a, c, lab, col in lines:
        d = ps[(ps.arm == a) & (ps.config == c) & (ps.task == t)].set_index("combo").reindex(order)
        if d.auc.notna().any():
            ax.plot(range(15), d.auc.values, marker="o", lw=1.6, color=col, label=lab)
    ax.set_xticks(range(15))
    ax.set_xticklabels([MODS_LABEL[c] for c in order], rotation=45, ha="right")
    ax.set_ylabel(f"pooled OOF AUC, {NAMES.get(t, t)}")
    ax.axvline(3.5, color="#cccccc", lw=0.8)
    ax.axvline(9.5, color="#cccccc", lw=0.8)
    ax.axvline(13.5, color="#cccccc", lw=0.8)
    _clean(ax, epoch_axis=False)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Per-subset AUC on the dev folds (out-of-fold): 1, 2, 3, 4 sequences left to right",
                 fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_subset_codel.png"), dpi=150)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# 9e. ABLATION STAGE (v1.6) — component ablation of the proposed model, per subset
# ═════════════════════════════════════════════════════════════════════════════
# Dev folds only (pooled out-of-fold, mean over --seeds; the lock is not read). Three tables:
#   main     the full model (deep head + statistics stacker) minus ONE component: every
#            trained ablation arm is stacked exactly like the full model; plus
#            "w/o handcrafted statistics" (the deep head alone) and "w/o deep head"
#            (statistics + subset code only)
#   deep     every arm WITHOUT the stacker (what each part does inside the deep head)
#   stacker  the full arm's deep head with stacker variants (which statistics matter)
# Columns: AUC at each of the 15 subsets, Mean-15, ALL4, mean with / without T1ce, mean
# of the four single-sequence subsets; deltas vs the full model with 95% paired patient-
# bootstrap CIs (same draws for every row). No multiple-comparison correction:
# the tables are descriptive.
ABL_ORDER = ["0001", "0100", "0010", "1000", "0101", "0110", "1010", "0011", "1001", "1100",
             "1110", "1011", "1101", "0111", "1111"]          # column order of the paper tables
ABL_SINGLE = np.array([c.count("1") == 1 for c in COMBO_KEYS])
ABL_SETS = {"mean15": np.ones(K, bool), "wo_t1ce": ~WITH_T1CE, "w_t1ce": WITH_T1CE,
            "single": ABL_SINGLE}
ABL_BASE_LABELS = {"x_impute": "w/o DCLS (3x3x3 conv fusion)", "c1_impute": "w/o DCLS (3x3x3 conv fusion)",
                   "x_dcls": "w/o codel label imputation", "c4_dcls": "w/o codel label imputation",
                   "early_reg_kd": "w/o imputation and DCLS (reference head)"}
SHAPE_COLS = ("mask_vox", "mask_frac", "et_frac", "et_present")


_SCHEDULE_RE = re.compile(r"^(?P<base>.+)_e(?P<ep>[0-9]+)$")


def _abl_base(a):
    m = _SCHEDULE_RE.match(a)
    return m["base"] if m else a


def _abl_label(a, full):
    fb, b = _abl_base(full), _abl_base(a)
    if a == full:
        return "Full model"
    if b.startswith(fb + "+"):
        tags = b[len(fb) + 1:].split("+")
        return "; ".join(H_MODS[t]["desc"] if t in H_MODS else t for t in tags)
    return ABL_BASE_LABELS.get(b, a)


class _AblBoot:
    """Per-subset AUC of a list of probability dicts {task: (n, K)} (mean of the per-list AUCs:
    seeds on the dev folds, one seed ensemble on the lock), at the point estimate and at every
    bootstrap draw. yv: {task: labels in the same row order}. The draws are shared by all rows
    (paired); on the dev folds they equal boot_draws()."""

    def __init__(self, yv, n_boot):
        self.yv, self.n_boot, self.cache, self.draws = yv, int(n_boot), {}, {}

    def _d(self, t):
        if t not in self.draws:
            m = np.where(self.yv[t] >= 0)[0]
            rng = np.random.default_rng(C.SEED)
            self.draws[t] = (m, [rng.choice(m, len(m), replace=True) for _ in range(self.n_boot)])
        return self.draws[t]

    def mats(self, key, P_list, t):
        if (key, t) not in self.cache:
            m, draws = self._d(t)
            yy0 = self.yv[t]
            pt = np.nanmean([auc_cols(yy0[m], P[t][m]) for P in P_list], 0)
            B = np.full((len(draws), K), np.nan)
            for i, ix in enumerate(draws):
                yy = yy0[ix]
                if len(np.unique(yy)) < 2:
                    continue
                B[i] = np.nanmean([auc_cols(yy, P[t][ix]) for P in P_list], 0)
            self.cache[(key, t)] = (pt, B)
        return self.cache[(key, t)]


def _abl_delta(pa, Ba, pb, Bb, sel):
    point = float(np.nanmean(pa[sel]) - np.nanmean(pb[sel]))
    ds = np.nanmean(Ba[:, sel], 1) - np.nanmean(Bb[:, sel], 1)
    ds = ds[np.isfinite(ds)]
    if not len(ds):
        return point, np.nan, np.nan, np.nan
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))
    return point, float(lo), float(hi), float(max(p, 1.0 / (len(ds) + 1)))


def _abl_stacker_specs(cols):
    """Stacker variants of the 'stacker' table: (label, Stacker switches)."""
    ET = [j for j, c in enumerate(cols) if re.search(r"_(etmean|comean|etdiff)$", c)
          or c in ("et_frac", "et_present")]
    RAT = [j for j, c in enumerate(cols) if c.startswith("ratio_")]
    SHP = [j for j, c in enumerate(cols) if c in SHAPE_COLS]
    allj = list(range(len(cols)))
    log(f"stacker groups: enhancing-tumour {[cols[j] for j in ET]}; ratios {[cols[j] for j in RAT]}; "
        f"shape {[cols[j] for j in SHP]}")
    return [
        ("w/o statistics (deep log-odds + subset code: recalibration only)", dict(cols=[])),
        ("w/o subset code in the stacker", dict(use_delta=False)),
        (f"w/o enhancing-tumour statistics ({len(ET)} columns)", dict(cols=[j for j in allj if j not in ET])),
        (f"w/o sequence ratios ({len(RAT)} columns)", dict(cols=[j for j in allj if j not in RAT])),
        (f"shape statistics only ({len(SHP)} columns)", dict(cols=SHP)),
        (f"intensity statistics only ({len(cols) - len(SHP)} columns)", dict(cols=[j for j in allj if j not in SHP])),
    ]


def _abl_site_note(X, cols):
    e_has = np.isfinite(X[site == 0]).any((0, 1))
    u_has = np.isfinite(X[site == 1]).any((0, 1))
    one = [c for j, c in enumerate(cols) if e_has[j] != u_has[j]]
    if one:
        log(f"[!] statistics present for one site only: {one}. Their weights are learned from that "
            f"site's patients only; say so next to the stacker table.")


def _abl_write(rows, BT, out, header, meta):
    """Tables, report and figures of one ablation (rows: (table, key, label, P_list, ref_key))."""
    plist = {r[1]: r[3] for r in rows}
    long_, summ = [], []
    log(f"ablation tables: {len(rows)} rows x {len(TK)} tasks, {BT.n_boot} paired bootstrap draws")
    for table, key, lab, Pl, ref in rows:
        for t in TK:
            pa, Ba = BT.mats(key, Pl, t)
            pb, Bb = BT.mats(ref, plist[ref], t)
            rec = {"table": table, "row": lab, "key": f"{key[0]}:{key[1]}", "task": t,
                   "n": int((BT.yv[t] >= 0).sum()), "pos": int((BT.yv[t] == 1).sum()),
                   "seeds": len(Pl), "all4": float(pa[K_ALL4])}
            for nm, sel in ABL_SETS.items():
                rec[nm] = float(np.nanmean(pa[sel]))
                d, lo, hi, p = (_abl_delta(pa, Ba, pb, Bb, sel) if key != ref else (0.0, 0.0, 0.0, 1.0))
                rec.update({f"d_{nm}": d, f"d_{nm}_lo": lo, f"d_{nm}_hi": hi, f"d_{nm}_p": p})
            summ.append(rec)
            for k, c in enumerate(COMBO_KEYS):
                sel = np.zeros(K, bool)
                sel[k] = True
                d, lo, hi, p = (_abl_delta(pa, Ba, pb, Bb, sel) if key != ref else (0.0, 0.0, 0.0, 1.0))
                long_.append({"table": table, "row": lab, "task": t, "combo": c, "mods": MODS_LABEL[c],
                              "auc": float(pa[k]), "delta": d, "delta_lo": lo, "delta_hi": hi, "p": p})
    S = pd.DataFrame(summ)
    Lg = pd.DataFrame(long_)
    S.to_csv(os.path.join(out, "ablation_summary.csv"), index=False)
    Lg.to_csv(os.path.join(out, "ablation_long.csv"), index=False)
    sheets = {}
    for table in ["main", "deep", "stacker"]:
        if not (S.table == table).any():
            continue
        for t in TK:
            w = Lg[(Lg.table == table) & (Lg.task == t)].pivot_table(
                index="row", columns="combo", values="auc", sort=False)[ABL_ORDER]
            w.columns = [MODS_LABEL[c] for c in ABL_ORDER]
            s_ = S[(S.table == table) & (S.task == t)].set_index("row").loc[w.index]
            w["Mean-15"] = s_["mean15"]
            w["d Mean-15"] = s_["d_mean15"]
            w["95% CI"] = [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(s_["d_mean15_lo"], s_["d_mean15_hi"])]
            w["p"] = s_["d_mean15_p"]
            w["w/ T1ce"] = s_["w_t1ce"]
            w["w/o T1ce"] = s_["wo_t1ce"]
            w["d w/o T1ce"] = s_["d_wo_t1ce"]
            w["single seq."] = s_["single"]
            w["d single"] = s_["d_single"]
            w = w.reset_index()
            w.round(4).to_csv(os.path.join(out, f"table_{table}_{t}.csv"), index=False)
            sheets[f"{table}_{NAMES.get(t, t).replace('/', '-')}"] = w
    try:
        with pd.ExcelWriter(os.path.join(out, "ablation_tables.xlsx")) as xw:
            for nm, w in sheets.items():
                w.round(4).to_excel(xw, sheet_name=nm[:31], index=False)
    except Exception as e:
        log(f"[warn] xlsx not written ({type(e).__name__}: {e}); the csv tables are complete")
    L_ = []
    P_ = L_.append
    P_("=" * 120)
    P_(header)
    P_("  Mean-15 AUC (delta vs the full model, 95% paired bootstrap CI); w/o T1ce = mean of the 7 "
       "subsets without T1ce")
    P_("=" * 120)
    for table, title in (("main", "MAIN: full model minus one component (stacked like the full model)"),
                         ("deep", "DEEP HEAD ONLY (no stacker)"),
                         ("stacker", "STACKER VARIANTS on the full model's deep head")):
        s_ = S[S.table == table]
        if s_.empty:
            continue
        P_("")
        P_(f"  {title}")
        P_(f"  {'row':<62}" + "".join(f"{NAMES.get(t, t):>27}" for t in TK))
        for col, sub in (("mean15", None), ("wo_t1ce", "  without T1ce (mean of 7 subsets)")):
            if sub:
                P_(f"  {sub}")
            for lab in s_.row.unique():
                line = f"  {lab[:61]:<62}"
                for t in TK:
                    r = s_[(s_.row == lab) & (s_.task == t)].iloc[0]
                    line += (f"   {r[col]:.3f} {r['d_' + col]:+.3f} [{r['d_' + col + '_lo']:+.3f},"
                             f"{r['d_' + col + '_hi']:+.3f}]")
                P_(line)
    P_("")
    P_("  Files: table_<main|deep|stacker>_<task>.csv (15 subsets in the paper's column order + summary "
       "columns), ablation_tables.xlsx, ablation_long.csv (per-subset AUC and delta with CI), "
       "ablation_summary.csv, ablation_delta_<table>.png")
    txt = "\n".join(L_)
    print("\n" + txt)
    open(os.path.join(out, "report.txt"), "w").write(txt + "\n")
    try:
        _ablation_figure(Lg, out)
    except Exception as e:
        log(f"[warn] ablation figure failed: {type(e).__name__}: {e}")
    json.dump({**meta, "written": datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"ablation outputs -> {out}")


def stage_ablation():
    out = args.abl_out or os.path.join(args.out, "ablation")
    os.makedirs(out, exist_ok=True)
    full = args.ref_arm
    cv, VP, META, done = collect(ARM_LIST, train_missing=False)
    if full not in done:
        sys.exit(f"STOP: the full model {full} has no complete runs for seeds {SEEDS} in {args.out}/runs")
    missing = [a for a in ARM_LIST if a not in done]
    if missing:
        log(f"[!] arms without complete runs (left out of the tables): {missing}")
    seeds_of = {a: sorted({s for (a_, s) in VP if a_ == a}) for a in done}
    deep = {a: [oof_variant(VP, cv, a, s, "es") for s in seeds_of[a]] for a in done}
    X, cols = load_hc()
    stacked = {}
    if X is not None:
        for a in done:
            stacked[a] = [{t: hc_nested(P[t], t) for t in TASKS} for P in deep[a]]
    else:
        log("[!] handcrafted statistics not found: only the deep-head table is written")
    rows = []
    others = [a for a in done if a != full]
    if stacked:
        hc0 = [{t: hc_nested(P[t], t, use_head=False) for t in TASKS} for P in deep[full]]
        rows.append(("main", ("S", full), "Full model (deep head + statistics stacker)", stacked[full], ("S", full)))
        rows.append(("main", ("D", full), "w/o handcrafted statistics (deep head only)", deep[full], ("S", full)))
        rows.append(("main", ("H", "hc_only"), "w/o deep head (statistics + subset code only)", hc0, ("S", full)))
        for a in others:
            rows.append(("main", ("S", a), _abl_label(a, full), stacked[a], ("S", full)))
    rows.append(("deep", ("D", full), "Full deep head (no stacker)", deep[full], ("D", full)))
    for a in others:
        rows.append(("deep", ("D", a), _abl_label(a, full), deep[a], ("D", full)))
    if stacked:
        _abl_site_note(X, cols)
        rows.append(("stacker", ("S", full), "Full stacker (deep log-odds + all statistics + subset code)",
                     stacked[full], ("S", full)))
        rows.append(("stacker", ("H", "hc_only"), "w/o deep log-odds (statistics + subset code)", hc0, ("S", full)))
        for i, (lab, sp) in enumerate(_abl_stacker_specs(cols)):
            Pl = [{t: hc_nested(P[t], t, **sp) for t in TASKS} for P in deep[full]]
            rows.append(("stacker", ("H", f"spec{i}"), lab, Pl, ("S", full)))
    BT = _AblBoot({t: y[t][dev] for t in TASKS}, args.n_boot)
    _abl_write(rows, BT, out,
               f"  COMPONENT ABLATION — dev folds, pooled out-of-fold, seeds {SEEDS}; folds sha {DEV_SHA}; "
               f"full model {full}@es (+hc)",
               {"evaluation": "dev out-of-fold", "full": full, "arms": done, "seeds": SEEDS, "dev_sha": DEV_SHA,
                "n_boot": args.n_boot, "stats_columns": cols})


def _lock_probs(fp):
    """deep_lock_probs*.csv (long) -> {task: (n_lock, K)} in lock order; None if missing."""
    if not os.path.exists(fp):
        return None
    d = pd.read_csv(fp, dtype={"pid": str, "combo": str})
    d["combo"] = d.combo.astype(str).str.zfill(4)
    pos = {ids[i]: j for j, i in enumerate(lock)}
    kk = {c: k for k, c in enumerate(COMBO_KEYS)}
    out = {}
    for t in TASKS:
        g = d[d.task == t]
        P = np.full((len(lock), K), np.nan)
        P[g.pid.map(pos).values.astype(int), g.combo.map(kk).values.astype(int)] = g.prob.values
        out[t] = P
    if any(np.isnan(out[t]).any() for t in TASKS):
        log(f"[!] {fp}: incomplete (patients / subsets missing)")
    return out


def stage_ablation_lock():
    """v1.6.1: the ablation tables on the lock (the held-out patients of every other table), from the
    lock folders written by --stage lock --protocol es --posthoc es+hc for each arm (seed ensemble of
    the final heads). Stacker variants and the statistics-only row are fitted on the dev out-of-fold
    predictions of the full arm (first CV seed), exactly as the lock stacker, then applied to each
    final head's lock probabilities and averaged. Every arm locked here is an exploratory lock read."""
    out = args.abl_out or os.path.join(args.out, "ablation_lock")
    os.makedirs(out, exist_ok=True)
    full = args.ref_arm

    def ldir(a):
        return os.path.join(args.out, "lock", f"{a}__es__es+hc")
    have = [a for a in ARM_LIST if os.path.exists(os.path.join(ldir(a), "deep_lock_probs_ens.csv"))]
    if full not in have:
        sys.exit(f"STOP: no lock folder of the full model ({ldir(full)}/deep_lock_probs_ens.csv). Run "
                 f"--stage lock --arm {full} --protocol es --posthoc es+hc --lock-seeds <3 seeds> first.")
    miss = [a for a in ARM_LIST if a not in have]
    if miss:
        log(f"[!] arms without a lock folder (left out): {miss}")
    stk = {a: _lock_probs(os.path.join(ldir(a), "deep_lock_probs_ens.csv")) for a in have}
    dp = {a: _lock_probs(os.path.join(ldir(a), "plain_es", "deep_lock_probs_ens.csv")) for a in have}
    # v1.6.2 refit: every arm's stacker is refitted here with the statistics given now, from that arm's own
    # dev out-of-fold predictions (first CV seed) and its per-seed final-head lock probabilities. The stacked
    # file stored in a lock folder used the statistics current when the arm was locked.
    X_r, _ = load_hc()
    if X_r is None:
        sys.exit("STOP: no statistics (--hc-egd/--hc-utsw): the stacked rows cannot be refitted")
    rr_r, VP_r, _, done_r = collect(have, train_missing=False)
    yd_r = {t: y[t][dev] for t in TASKS}
    for a in have:
        sf = sorted(glob.glob(os.path.join(ldir(a), "plain_es", "deep_lock_probs_s*.csv")))
        if a not in done_r or not sf:
            sys.exit(f"STOP: {a}: CV runs or per-seed lock probabilities missing; its stacker cannot be refitted")
        s_a = sorted({s for (a_, s) in VP_r if a_ == a})[0]
        P_a = oof_variant(VP_r, rr_r, a, s_a, "es")
        res = []
        for f_ in sf:
            P_l = _lock_probs(f_)
            o = {}
            for t in TASKS:
                m = yd_r[t] >= 0
                o[t] = Stacker().fit(P_a[t][m], X_r[dev][m], yd_r[t][m]).predict(P_l[t], X_r[lock])
            res.append(o)
        new = {t: np.mean([o[t] for o in res], 0) for t in TASKS}
        d = max(float(np.nanmax(np.abs(new[t] - stk[a][t]))) for t in TASKS)
        log(f"refit {a}: CV seed {s_a}, {len(sf)} lock seeds; stored vs refitted stacked lock max |diff| {d:.2e}"
            + ("" if d < 1e-6 else "  [stored file used other statistics: the refitted predictions are used]"))
        stk[a] = new
    rows, others = [], [a for a in have if a != full]
    rows.append(("main", ("S", full), "Full model (deep head + statistics stacker)", [stk[full]], ("S", full)))
    if dp[full] is not None:
        rows.append(("main", ("D", full), "w/o handcrafted statistics (deep head only)", [dp[full]], ("S", full)))
    X, cols = load_hc()
    seed_files = sorted(glob.glob(os.path.join(ldir(full), "plain_es", "deep_lock_probs_s*.csv")))
    hc_rows = []
    if X is not None and seed_files:
        rr, VP, _, done = collect([full], train_missing=False)
        if full in done:
            s0 = sorted({s for (a_, s) in VP if a_ == full})[0]
            P_cv = oof_variant(VP, rr, full, s0, "es")
            per_seed = [_lock_probs(f) for f in seed_files]
            yd = {t: y[t][dev] for t in TASKS}

            def fit_apply(**sp):
                res = []
                for P_l in per_seed:
                    o = {}
                    for t in TASKS:
                        m = yd[t] >= 0
                        st = Stacker(**sp).fit(P_cv[t][m], X[dev][m], yd[t][m])
                        o[t] = st.predict(P_l[t], X[lock])
                    res.append(o)
                return {t: np.mean([o[t] for o in res], 0) for t in TASKS}
            chk = fit_apply()
            dmax = max(float(np.nanmax(np.abs(chk[t] - stk[full][t]))) for t in TASKS)
            log(f"check: stacker refitted here vs the stored lock ensemble of {full}: max |diff| {dmax:.2e}"
                + ("" if dmax < 1e-6 else "  [!] differs: the CV runs or statistics are not those of the lock run"))
            hc0 = fit_apply(use_head=False)
            rows.append(("main", ("H", "hc_only"), "w/o deep head (statistics + subset code only)", [hc0], ("S", full)))
            _abl_site_note(X, cols)
            hc_rows.append(("stacker", ("S", full), "Full stacker (deep log-odds + all statistics + subset code)",
                            [stk[full]], ("S", full)))
            hc_rows.append(("stacker", ("H", "hc_only"), "w/o deep log-odds (statistics + subset code)",
                            [hc0], ("S", full)))
            for i, (lab, sp) in enumerate(_abl_stacker_specs(cols)):
                hc_rows.append(("stacker", ("H", f"spec{i}"), lab, [fit_apply(**sp)], ("S", full)))
        else:
            log("[!] no CV runs of the full arm here: the statistics-only row and the stacker table are skipped")
    else:
        log("[!] statistics or per-seed lock probabilities missing: statistics-only row and stacker table skipped")
    for a in others:
        rows.append(("main", ("S", a), _abl_label(a, full), [stk[a]], ("S", full)))
    if dp[full] is not None:
        rows.append(("deep", ("D", full), "Full deep head (no stacker)", [dp[full]], ("D", full)))
        for a in others:
            if dp[a] is not None:
                rows.append(("deep", ("D", a), _abl_label(a, full), [dp[a]], ("D", full)))
    rows += hc_rows
    BT = _AblBoot({t: y[t][lock] for t in TASKS}, args.lock_n_boot)
    _abl_write(rows, BT, out,
               f"  COMPONENT ABLATION ON THE LOCK — {len(lock)} held-out patients, seed ensemble of the final "
               f"heads; full model {full}@es (+hc). Exploratory lock reads: {len(have)} arms",
               {"evaluation": "lock (held-out)", "full": full, "arms": have, "n_lock": int(len(lock)),
                "n_boot": args.lock_n_boot, "stats_columns": cols,
                **(_hc_meta(X, cols) if X is not None else {})})


def _ablation_figure(Lg, out):
    """Delta AUC vs the full model at every subset (rows = ablations), one panel per task."""
    plt = _plt()
    for table in Lg.table.unique():
        d = Lg[Lg.table == table]
        labs = [r for r in d.row.unique()]
        labs = [r for r in labs if not (d[(d.row == r)].delta.abs() < 1e-12).all()]
        if not labs:
            continue
        fig, axes = plt.subplots(1, len(TK), figsize=(6.2 * len(TK), 0.42 * len(labs) + 1.8), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, t in zip(axes, TK):
            M = np.array([[d[(d.row == r) & (d.task == t) & (d.combo == c)].delta.iloc[0]
                           for c in ABL_ORDER] for r in labs])
            v = max(0.05, float(np.nanmax(np.abs(M))))
            im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
            ax.set_xticks(range(15))
            ax.set_xticklabels([MODS_LABEL[c] for c in ABL_ORDER], rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(len(labs)))
            ax.set_yticklabels([r[:48] for r in labs], fontsize=8)
            ax.set_title(f"{NAMES.get(t, t)}: AUC change vs full model", fontsize=10, loc="left")
            fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"ablation_delta_{table}.png"), dpi=150)
        plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# 9f. FIGURE DATA (v1.6.2) — everything stacked_figures.py needs for one stacked model
# ═════════════════════════════════════════════════════════════════════════════
# From saved results only (no training, CPU): the lock folder of the arm (--stage lock --protocol es
# --posthoc es+hc), its CV runs, the dev statistics and, optionally, the external folder written by
# --stage external (--ext-hc). Output <out>/figdata/<arm>__es+hc/:
#   lock_predictions.csv / external_predictions.csv  per patient x subset x task: y, stacked and deep
#       probability (seed ensembles), thresholds (dev Youden, as in the tables)
#   stacker_lock.npz / stacker_external.npz  exact additive decomposition of the stacker's log-odds:
#       logit = base + sum_j w_j (x_j - mean_j), x = [deep log-odds (mean of the final heads),
#       z-scored statistics (absent = 0), no-statistics flag, subset code (4), |subset| / 4],
#       mean_j over the stacker's training rows (dev) -> contribution of every feature (linear SHAP)
#   stacker_coef.npz  coefficients + --fig-coef-boot refits on dev patient bootstraps (95% CIs)
#   deep_xai/  the first lock seed's final head as deep_heads/final.pt + its pooled_locked_deep.csv:
#       the input of make_deep_figures.py (--out-dir deep_xai --skip-cv): Grad-CAM family, occlusion,
#       IG, deletion of the deep head. The stacker is linear in the head's log-odds (weight w_deep),
#       so these maps are the maps of the stacked model's deep contribution, scaled by w_deep.
STACK_FLAG_NAME = "no statistics (flag)"
DELTA_NAMES = ["subset code: FLAIR", "subset code: T1ce", "subset code: T1", "subset code: T2",
               "subset size |delta|/4"]


def _fig_long_probs(fp, pos, key="pid"):
    d = pd.read_csv(fp, dtype={key: str, "combo": str})
    d["combo"] = d.combo.astype(str).str.zfill(4)
    kk = {c: k for k, c in enumerate(COMBO_KEYS)}
    out, ys = {}, {}
    for t in TASKS:
        g = d[d.task == t]
        if g.empty:
            continue
        P = np.full((len(pos), K), np.nan)
        Y = np.full(len(pos), -1)
        i = g[key].map(pos)
        ok = i.notna()
        P[i[ok].astype(int).values, g.combo[ok].map(kk).astype(int).values] = g.prob[ok].values
        Y[i[ok].astype(int).values] = g.y[ok].values
        out[t], ys[t] = P, Y
    return out, ys


def _fig_thr(fp, col="thr"):
    d = pd.read_csv(fp, dtype={"combo": str})
    d["combo"] = d.combo.astype(str).str.zfill(4)
    return {t: d[d.task == t].set_index("combo")[col].reindex(COMBO_KEYS).values.astype(float)
            for t in d.task.unique()}


def _fig_decompose(st, P_cv_t, Hd, yd_t, P_seeds, Hx):
    """Additive decomposition of the stacker's log-odds for the rows (patients x subsets) of one
    cohort; P_seeds: the final heads' probabilities on that cohort (list of (n, K))."""
    m = yd_t >= 0
    Xtr = st._X(P_cv_t[m], Hd[m])
    xbar, sdx = Xtr.mean(0), Xtr.std(0)
    w, b = st.lr.coef_[0].astype(float), float(st.lr.intercept_[0])
    Xs = [st._X(P, Hx) for P in P_seeds]
    Xm = np.mean(Xs, 0)                                   # only the deep column differs between heads
    contrib = (w * (Xm - xbar)).reshape(Hx.shape[0], K, -1)
    base = b + float(w @ xbar)
    p_ens = np.mean([1 / (1 + np.exp(-(X @ w + b))) for X in Xs], 0).reshape(Hx.shape[0], K)
    return dict(w=w, b=b, xbar=xbar, sdx=sdx, contrib=contrib, base=base,
                logit_mean=base + contrib.sum(2), p_ens=p_ens)


def stage_figdata():
    arm = args.arm or args.ref_arm
    ld = os.path.join(args.out, "lock", f"{arm}__es__es+hc")
    pdir = os.path.join(ld, "plain_es")
    need = [os.path.join(ld, "deep_lock_probs_ens.csv"), os.path.join(ld, "pooled_locked_deep_ens.csv"),
            os.path.join(pdir, "deep_lock_probs_ens.csv"), os.path.join(pdir, "pooled_locked_deep_ens.csv")]
    miss = [p for p in need if not os.path.exists(p)]
    if miss:
        sys.exit(f"STOP: {miss[0]} is missing: run --stage lock --arm {arm} --protocol es --posthoc es+hc "
                 f"--lock-seeds <3 seeds> first (or copy the lock folder of the lock screen)")
    out = os.path.join(args.fig_out or os.path.join(args.out, "figdata"), f"{arm}__es+hc")
    os.makedirs(out, exist_ok=True)
    X, cols = load_hc()
    if X is None:
        sys.exit("STOP: the dev handcrafted statistics are needed (--hc-egd / --hc-utsw)")
    rr, VP, _, done = collect([arm], train_missing=False)
    if arm not in done:
        sys.exit(f"STOP: no complete CV runs of {arm} for seeds {SEEDS} in {args.out}/runs (the stacker is "
                 f"refitted from them exactly as at lock time)")
    s0 = sorted({s for (a_, s) in VP if a_ == arm})[0]
    P_cv = oof_variant(VP, rr, arm, s0, "es")
    yd = {t: y[t][dev] for t in TASKS}
    stk = {t: Stacker(True).fit(P_cv[t][yd[t] >= 0], X[dev][yd[t] >= 0], yd[t][yd[t] >= 0]) for t in TASKS}
    names = ["deep head log-odds"] + list(cols) + [STACK_FLAG_NAME] + DELTA_NAMES
    assert len(names) == stk[TASKS[0]].lr.coef_.shape[1], (len(names), stk[TASKS[0]].lr.coef_.shape)

    # ── lock: predictions, thresholds, decomposition
    pos = {ids[i]: j for j, i in enumerate(lock)}
    P_st, Y_l = _fig_long_probs(os.path.join(ld, "deep_lock_probs_ens.csv"), pos)
    P_dp, _ = _fig_long_probs(os.path.join(pdir, "deep_lock_probs_ens.csv"), pos)
    th_s = _fig_thr(os.path.join(ld, "pooled_locked_deep_ens.csv"))
    th_d = _fig_thr(os.path.join(pdir, "pooled_locked_deep_ens.csv"))
    seed_files = sorted(glob.glob(os.path.join(pdir, "deep_lock_probs_s*.csv")))
    per_seed = [_fig_long_probs(f, pos)[0] for f in seed_files]
    recs, npz = [], {}
    for t in TASKS:
        for j, i in enumerate(lock):
            for k, c in enumerate(COMBO_KEYS):
                recs.append({"pid": ids[i], "site": int(site[i]), "task": t, "combo": c, "mods": MODS_LABEL[c],
                             "y": int(y[t][i]), "p_stacked": P_st[t][j, k], "p_deep": P_dp[t][j, k],
                             "thr_stacked": th_s[t][k], "thr_deep": th_d[t][k]})
        if per_seed:
            dc = _fig_decompose(stk[t], P_cv[t], X[dev], yd[t], [p[t] for p in per_seed], X[lock])
            dmax = float(np.nanmax(np.abs(dc["p_ens"] - P_st[t])))
            log(f"figdata {t}: stacker refitted vs stored lock ensemble max |diff| {dmax:.1e}"
                + ("" if dmax < 1e-6 else "  [!] differs: CV runs / statistics are not those of the lock run"))
            for k_, v in dc.items():
                npz[f"{t}__{k_}"] = v
            npz[f"{t}__y"] = y[t][lock]
    pd.DataFrame(recs).to_csv(os.path.join(out, "lock_predictions.csv"), index=False)
    np.savez_compressed(os.path.join(out, "stacker_lock.npz"), names=np.array(names), combos=np.array(COMBO_KEYS),
                        pids=np.array([ids[i] for i in lock]), **npz)

    # ── coefficients with dev patient-bootstrap CIs
    rng = np.random.default_rng(C.SEED)
    cz = {"names": np.array(names)}
    for t in TASKS:
        m = np.where(yd[t] >= 0)[0]
        W = []
        for _ in range(int(args.fig_coef_boot)):
            ix = rng.choice(m, len(m), replace=True)
            if len(np.unique(yd[t][ix])) < 2:
                continue
            W.append(Stacker(True).fit(P_cv[t][ix], X[dev][ix], yd[t][ix]).lr.coef_[0])
        Xtr = stk[t]._X(P_cv[t][m], X[dev][m])
        cz[f"{t}__w"], cz[f"{t}__b"] = stk[t].lr.coef_[0], stk[t].lr.intercept_[0]
        cz[f"{t}__sdx"], cz[f"{t}__w_boot"] = Xtr.std(0), np.array(W)
    np.savez_compressed(os.path.join(out, "stacker_coef.npz"), **cz)
    log(f"figdata: coefficients + {args.fig_coef_boot} bootstrap refits per task; "
        + ", ".join(f"{NAMES.get(t, t)} w_deep {cz[f'{t}__w'][0]:+.3f}" for t in TASKS))
    if any(cz[f"{t}__w"][0] <= 0 for t in TASKS):
        log("[!] a deep-head weight <= 0: the deep XAI maps then explain the OPPOSITE of the stacked decision")

    # ── external (UCSF), if its folder exists
    xd = args.fig_external or os.path.join(pdir, "external_ucsf")
    if os.path.exists(os.path.join(xd, "hc", "external_probs_ens.csv")):
        dx_ = pd.read_csv(os.path.join(xd, "external_probs_ens.csv"), dtype={"pid": str})
        ids_x = list(dict.fromkeys(dx_.pid.tolist()))
        posx = {p: i for i, p in enumerate(ids_x)}
        Pxs, Yx = _fig_long_probs(os.path.join(xd, "hc", "external_probs_ens.csv"), posx)
        Pxd, _ = _fig_long_probs(os.path.join(xd, "external_probs_ens.csv"), posx)
        txs = _fig_thr(os.path.join(xd, "hc", "external_metrics.csv"))
        txd = _fig_thr(os.path.join(xd, "external_metrics.csv"))
        recs = [{"pid": p, "task": t, "combo": c, "mods": MODS_LABEL[c], "y": int(Yx[t][i]),
                 "p_stacked": Pxs[t][i, k], "p_deep": Pxd[t][i, k], "thr_stacked": txs[t][k], "thr_deep": txd[t][k]}
                for t in Pxs for i, p in enumerate(ids_x) for k, c in enumerate(COMBO_KEYS)]
        pd.DataFrame(recs).to_csv(os.path.join(out, "external_predictions.csv"), index=False)
        log(f"figdata: external predictions of {len(ids_x)} patients from {xd}")
        xs_files = sorted(glob.glob(os.path.join(xd, "external_probs_s*.csv")))
        if args.ext_hc and xs_files:
            dx = pd.read_csv(args.ext_hc, dtype={"pid": str, "patient_id": str, "combo": str})
            idc = "pid" if "pid" in dx.columns else "patient_id"
            dx["combo"] = dx.combo.astype(str).str.zfill(4)
            for c in cols:
                if c not in dx.columns:
                    dx[c] = np.nan
            dx["_i"], dx["_k"] = dx[idc].map(posx), dx.combo.map({c: j for j, c in enumerate(COMBO_KEYS)})
            dx = dx[dx._i.notna() & dx._k.notna()]
            Xx = np.full((len(ids_x), K, len(cols)), np.nan)
            Xx[dx._i.astype(int).values, dx._k.astype(int).values] = dx[cols].apply(pd.to_numeric, errors="coerce").values
            Xx, _nbx = _hc_enforce_blind(Xx, cols)
            if _nbx:
                log(f"[!] external statistics: {_nbx} values of sequences absent from their subset set to NaN (v1.6.4 guard)")
            per_x = [_fig_long_probs(f, posx)[0] for f in xs_files]
            npx = {}
            for t in Pxs:
                dc = _fig_decompose(stk[t], P_cv[t], X[dev], yd[t], [p[t] for p in per_x], Xx)
                dmax = float(np.nanmax(np.abs(dc["p_ens"] - Pxs[t])))
                log(f"figdata external {t}: stacker vs stored external ensemble max |diff| {dmax:.1e}"
                    + ("" if dmax < 1e-6 else "  [!] differs: different statistics file or heads"))
                for k_, v in dc.items():
                    npx[f"{t}__{k_}"] = v
                npx[f"{t}__y"] = Yx[t]
            np.savez_compressed(os.path.join(out, "stacker_external.npz"), names=np.array(names),
                                combos=np.array(COMBO_KEYS), pids=np.array(ids_x), **npx)
        else:
            log("[!] external stacker decomposition skipped (needs --ext-hc <external stats csv> and "
                "external_probs_s*.csv)")
    else:
        log(f"no external folder with hc/ results at {xd}: lock figures only")

    # ── deep XAI input for make_deep_figures.py
    cks = sorted(glob.glob(os.path.join(pdir, "final_head_s*.pt")))
    if cks:
        first = [c for c in cks if c.endswith(f"_s{SEEDS[0]}.pt")] or cks
        ck = torch.load(first[0], map_location="cpu", weights_only=False)
        xo = os.path.join(out, "deep_xai")
        os.makedirs(os.path.join(xo, "deep_heads"), exist_ok=True)
        save_fig_head(ck["state"], os.path.join(xo, "deep_heads", "final.pt"), ck["arm"],
                      ck.get("epochs_trained", 0), ck.get("seed"))
        shutil.copy(os.path.join(pdir, "pooled_locked_deep.csv"), os.path.join(xo, "pooled_locked_deep.csv"))
        log(f"deep XAI input: {xo} (head seed {ck.get('seed')}, epoch {ck.get('epochs_trained')}): "
            f"python make_deep_figures.py --out-dir {xo} --csv {xo}/pooled_locked_deep.csv --head-arm {arm} "
            f"--skip-cv --only cam,montage,meancam,xaiq,xaisub")
    else:
        log(f"[!] no final_head_s*.pt in {pdir}: deep XAI input not written")
    json.dump({"arm": arm, "model": f"{arm}@es+hc", "cv_seed_of_stacker": int(s0), "lock_seeds": len(seed_files),
               "n_lock": int(len(lock)), "boot_seed": int(C.SEED), "lock_n_boot": int(args.lock_n_boot),
               "coef_boot": int(args.fig_coef_boot), "stats_columns": list(cols), "folds_sha": DEV_SHA,
               **_hc_meta(X, cols),
               "label_note": "positive class = label 1 (IDH-mutant, 1p/19q-codeleted, grade_bin_brats 1 = grade 2-3)",
               "written": datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    log(f"figure data -> {out}")


# ═════════════════════════════════════════════════════════════════════════════
# 9g. STACKER REFIT (v1.6.3) — other handcrafted statistics, the same final heads, no training
# ═════════════════════════════════════════════════════════════════════════════
# For every arm of --arms, from saved results only (CPU):
#   - the lock folder of --stage lock --protocol es --posthoc es+hc (in --refit-from): the final heads'
#     per-seed lock probabilities (plain_es/deep_lock_probs_s<seed>.csv) and the stored stacked ensemble;
#   - the CV runs (runs/<arm>__s<seed>, linked into <out>/runs): the dev out-of-fold head probabilities
#     of the first CV seed, from which the stacker is fitted exactly as at lock time;
#   - optionally the saved external probabilities (plain_es/external_ucsf/external_probs_s<seed>.csv)
#     and the external statistics (--ext-hc).
# Check first: the stacker refitted with the ORIGINAL statistics (--refit-old-egd + the UTSW file) must
# reproduce the stored stacked lock (and external) ensemble; otherwise the CV runs, seeds or arguments
# differ from the lock run and the stage stops (--refit-force writes anyway).
# Then the stacker is refitted with the statistics now loaded (--hc-egd / --hc-utsw), which must be
# blinded (--allow-unblinded overrides), and applied to every final head; thresholds come from the nested
# stacked dev OOF of the same statistics. Nothing is trained, nothing is fitted on held-out or external
# patients. Output in <out>/lock/<arm>__es__es+hc/ (files of the lock stage; plain_es/ = links to the
# unchanged deep-head files; plain_es/external_ucsf/hc/ = the refitted external stacked model),
# stacker_inputs.npz (everything robust_analysis.py needs) and <out>/refit/refit_summary.csv.

def _refit_seed_files(d, pattern):
    """[(seed, file)] of d/pattern, ordered as --lock-seeds, then by seed."""
    sd = {}
    for f in glob.glob(os.path.join(d, pattern)):
        m_ = re.search(r"_s(\d+)\.csv$", f)
        if m_:
            sd[int(m_.group(1))] = f
    order = [int(v) for v in str(args.lock_seeds).split(",") if v.strip()]
    ks = [s_ for s_ in order if s_ in sd] + sorted(s_ for s_ in sd if s_ not in order)
    return [(s_, sd[s_]) for s_ in ks]


def _refit_link(src, dst):
    if os.path.lexists(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)


def _refit_link_runs(arm, roots):
    """Make <out>/runs/<arm>__s<seed> point at the first saved output that holds all 5 folds."""
    for s_ in SEEDS:
        dst = os.path.join(args.out, "runs", f"{arm}__s{s_}")
        if len(glob.glob(os.path.join(dst, "fold*.pkl"))) >= len(folds):
            continue
        for root in roots:
            src = os.path.join(root, "runs", f"{arm}__s{s_}")
            if len(glob.glob(os.path.join(src, "fold*.pkl"))) < len(folds):
                continue
            if os.path.islink(dst):
                os.unlink(dst)
            if os.path.isdir(dst):
                for fp in glob.glob(os.path.join(src, "fold*.pkl")):
                    _refit_link(fp, os.path.join(dst, os.path.basename(fp)))
            else:
                _refit_link(src, dst)
            break


def _refit_find(roots, arm, sub, pattern):
    for root in roots:
        ld_ = os.path.join(root, "lock", f"{arm}__es__es+hc")
        mp_ = os.path.join(ld_, "meta.json")
        if os.path.exists(mp_) and json.load(open(mp_)).get("refit"):
            continue                                   # an earlier refit is never a source
        d = os.path.join(ld_, sub)
        if _refit_seed_files(d, pattern):
            return os.path.dirname(d.rstrip("/")) if sub == "plain_es" else d
    return None


def _refit_ext_stats(path, ids_x, cols, X_all):
    """External statistics (n_x, K, F) in the column order of the dev statistics; a column the external file
    lacks is NaN only if every UTSW dev patient lacks it too (as in --stage external)."""
    dx = pd.read_csv(path, dtype={"pid": str, "patient_id": str, "combo": str})
    idc = "pid" if "pid" in dx.columns else "patient_id"
    dx["combo"] = dx.combo.astype(str).str.zfill(4)
    miss_c = [c for c in cols if c not in dx.columns]
    if miss_c:
        ud = dev[site[dev] == 1]
        hard = [c for c in miss_c if np.isfinite(X_all[ud][:, :, cols.index(c)]).any()]
        if hard:
            sys.exit(f"STOP: {path} lacks {len(hard)} statistics the stacker uses, e.g. {hard[:6]}")
        for c in miss_c:
            dx[c] = np.nan
    pos = {p: i for i, p in enumerate(ids_x)}
    dx["_i"], dx["_k"] = dx[idc].map(pos), dx.combo.map({c: j for j, c in enumerate(COMBO_KEYS)})
    dx = dx[dx._i.notna() & dx._k.notna()]
    Xx = np.full((len(ids_x), K, len(cols)), np.nan)
    Xx[dx._i.astype(int).values, dx._k.astype(int).values] = dx[cols].apply(pd.to_numeric, errors="coerce").values
    Xx, _nbx = _hc_enforce_blind(Xx, cols)
    if _nbx:
        log(f"[!] external statistics: {_nbx} values of sequences absent from their subset set to NaN (v1.6.4 guard)")
    return Xx


def _refit_fit(P_cv, Xd):
    """The lock-time stacker, one per task: dev OOF head probabilities + dev statistics (rows of dev)."""
    out = {}
    for t in TASKS:
        m = y[t][dev] >= 0
        out[t] = Stacker(True).fit(P_cv[t][m], Xd[m], y[t][dev][m])
    return out


def _refit_apply(stk, per_seed, Xr):
    """[(seed, {task: (n, K)})] of every final head, stacked."""
    return [(s_, {t: (stk[t].predict(pr[t], Xr) if t in pr else np.full_like(next(iter(pr.values())), np.nan))
                  for t in TASKS}) for s_, pr in per_seed]


def _refit_ens(seed_probs):
    return {t: np.mean([pr[t] for _, pr in seed_probs], 0) for t in TASKS}


def _refit_maxdiff(a, b):
    v = [float(np.nanmax(np.abs(a[t] - b[t]))) for t in a if t in b and np.isfinite(b[t]).any()]
    return max(v) if v else float("nan")


def _refit_m15(P, yy_of):
    out = {}
    for t in TK:
        if t not in P:
            continue
        yy = yy_of(t)
        m = yy >= 0
        if m.sum() < 10 or len(np.unique(yy[m])) < 2:
            continue
        a = auc_cols(yy[m], P[t][m])
        out[t] = (float(np.nanmean(a)), float(a[K_ALL4]))
    return out


def stage_refit():
    roots = [os.path.abspath(r) for r in (args.refit_from or "").split(",") if r.strip()]
    if not roots:
        sys.exit("STOP: --refit-from <saved output>[,<saved output>...] is needed (folders with lock/ and runs/)")
    if os.path.abspath(args.out) in roots:
        sys.exit("STOP: --out must be a new folder, not one of --refit-from (the original results are kept)")
    for r in roots:
        if not os.path.isdir(os.path.join(r, "lock")) and not os.path.isdir(os.path.join(r, "runs")):
            log(f"[!] --refit-from {r}: neither lock/ nor runs/ inside (is the dataset attached?)")
    X, cols = load_hc()
    if X is None:
        sys.exit("STOP: the statistics to refit with were not found (--hc-egd / --hc-utsw)")
    pe, pu = _hc_paths()
    bl = _hc_blinding(X, cols)
    log(f"statistics to refit with: {pe} + {pu}: {len(cols)} columns; values for absent sequences in the files: "
        f"{_HC.get('blanked', 0)} (0 = blinded files)")
    if (_HC.get("blanked", 0) > 0 or bl["EGD"] > 0 or bl["UTSW"] > 0) and not args.allow_unblinded:
        sys.exit("STOP: these statistics hold values for sequences absent from the subset. Regenerate them with the "
                 "blinded extractor (handcrafted_15_ucsf.py) or pass --allow-unblinded (never for the paper).")
    one = [c for j, c in enumerate(cols) if np.isfinite(X[site == 0][..., j]).any() != np.isfinite(X[site == 1][..., j]).any()]
    if one:
        log(f"[!] statistics present for one site only: {one}")
    pe_old = args.refit_old_egd or next((p for p in HC_EGD if os.path.exists(p)), None)
    X_old = cols_old = None
    if pe_old and os.path.exists(pe_old) and os.path.abspath(pe_old) != os.path.abspath(pe):
        X_old, cols_old = _read_hc_pair(pe_old, pu)
        log(f"reproduction check with the original statistics: {pe_old} + {pu} ({len(cols_old)} columns)")
    else:
        log("[!] no original statistics for the reproduction check (--refit-old-egd): it is skipped")
    if args.ext_hc and not os.path.exists(args.ext_hc):
        sys.exit(f"STOP: --ext-hc {args.ext_hc} not found")
    os.makedirs(os.path.join(args.out, "refit"), exist_ok=True)
    summ, failed = [], []
    for arm in ARM_LIST:
        _refit_link_runs(arm, roots)
        ld_src = _refit_find(roots, arm, "plain_es", "deep_lock_probs_s*.csv")
        if ld_src is None:
            log(f"[!] {arm}: no lock folder with plain_es/deep_lock_probs_s*.csv in --refit-from: skipped")
            continue
        rr, VP, _, done = collect([arm], train_missing=False)
        if arm not in done:
            log(f"[!] {arm}: CV runs incomplete for seeds {SEEDS} (runs/ of --refit-from): skipped")
            continue
        seeds_cv = [s_ for s_ in SEEDS if (arm, s_) in VP]
        s0 = seeds_cv[0]
        P_cv = oof_variant(VP, rr, arm, s0, "es")
        pdir_src = os.path.join(ld_src, "plain_es")
        plain = [(s_, _lock_probs(f)) for s_, f in _refit_seed_files(pdir_src, "deep_lock_probs_s*.csv")]
        deep_ens = _refit_ens(plain)
        stored = _lock_probs(os.path.join(ld_src, "deep_lock_probs_ens.csv"))
        root_l = os.path.dirname(os.path.dirname(ld_src))          # the saved output holding this lock folder
        xd_src = _refit_find([root_l] + [r for r in roots if r != root_l], arm,   # same final heads first
                             os.path.join("plain_es", "external_ucsf"), "external_probs_s*.csv")
        ext = None
        if xd_src and os.path.abspath(os.path.dirname(xd_src)) != os.path.abspath(pdir_src):
            other = [(s_, _lock_probs(f)) for s_, f in _refit_seed_files(os.path.dirname(xd_src), "deep_lock_probs_s*.csv")]
            if not other:
                log(f"[!] {arm}: external folder {xd_src} is not next to the lock folder used and has no lock "
                    f"probabilities to show that it comes from the same final heads; used anyway")
            elif len(other) != len(plain) or any(s1 != s2 or _refit_maxdiff(p1, p2) > 1e-9
                                                 for (s1, p1), (s2, p2) in zip(plain, other)):
                log(f"[!] {arm}: external folder {xd_src} belongs to OTHER final heads (its lock probabilities differ "
                    f"from {pdir_src}): external refit skipped")
                xd_src = None
        if xd_src:
            fe = os.path.join(xd_src, "external_probs_ens.csv")
            ids_x = list(dict.fromkeys(pd.read_csv(fe, dtype={"pid": str}).pid.tolist()))
            posx = {p: i for i, p in enumerate(ids_x)}
            Pd_x, Y_x = _fig_long_probs(fe, posx)
            per_x = [(s_, _fig_long_probs(f, posx)[0]) for s_, f in _refit_seed_files(xd_src, "external_probs_s*.csv")]
            st_x = os.path.join(xd_src, "hc", "external_probs_ens.csv")
            ext = dict(ids=ids_x, pos=posx, Y=Y_x, deep=Pd_x, per=per_x,
                       stored=_fig_long_probs(st_x, posx)[0] if os.path.exists(st_x) else None)
        # 1. reproduction with the original statistics
        chk = {}
        if X_old is not None and stored is not None:
            stk_o = _refit_fit(P_cv, X_old[dev])
            chk["lock_max_abs_diff"] = _refit_maxdiff(_refit_ens(_refit_apply(stk_o, plain, X_old[lock])), stored)
            if ext is not None and ext["stored"] is not None and args.ext_hc:
                Xx_o = _refit_ext_stats(args.ext_hc, ext["ids"], cols_old, X_old)
                chk["external_max_abs_diff"] = _refit_maxdiff(_refit_ens(_refit_apply(stk_o, ext["per"], Xx_o)),
                                                              ext["stored"])
        ok = all(v < 1e-6 for v in chk.values()) if chk else None
        log(f"{arm}: reproduction of the stored stacked ensembles with the original statistics: "
            + (", ".join(f"{k} {v:.1e}" for k, v in chk.items()) if chk else "not checked")
            + ("" if ok in (True, None) else "  [!] DIFFERS: the CV runs, seeds or study arguments are not those "
               "of the lock run (same --seeds, --train-epochs, --eval-every, --train-eval-every as then)"))
        if ok is False and not args.refit_force:
            failed.append(arm)
            continue
        # 2. refit with the statistics now loaded
        stk = _refit_fit(P_cv, X[dev])
        seed_probs = _refit_apply(stk, plain, X[lock])
        ens = _refit_ens(seed_probs)
        P_thr = posthoc_oof(VP, rr, arm, s0, "es+hc")
        out_dir = os.path.join(args.out, "lock", f"{arm}__es__es+hc")
        mp = os.path.join(out_dir, "meta.json")
        if os.path.exists(mp) and not json.load(open(mp)).get("refit"):
            sys.exit(f"STOP: {out_dir} holds an original lock result; refit into a new --out")
        os.makedirs(out_dir, exist_ok=True)
        label = f"{arm}@es+es+hc"
        write_lock_extras(out_dir, seed_probs, P_thr, label)
        primary = seed_probs[0][1]
        deep_records(primary, P_thr, label).to_csv(os.path.join(out_dir, "pooled_locked_deep.csv"), index=False)
        pd.DataFrame([{"pid": ids[i], "site": int(site[i]), "combo": c, "mods": MODS_LABEL[c],
                       "task": t, "y": int(y[t][i]), "prob": float(primary[t][j, k])}
                      for k, c in enumerate(COMBO_KEYS) for t in TASKS for j, i in enumerate(lock)]
                     ).to_csv(os.path.join(out_dir, "deep_lock_probs.csv"), index=False)
        ps = []
        for s_, pr in seed_probs:
            r_ = {"seed": s_}
            for t in TK:
                m = y[t][lock] >= 0
                a = auc_cols(y[t][lock][m], pr[t][m])
                r_[f"{t}_mean15"], r_[f"{t}_all4"] = float(np.nanmean(a)), float(a[K_ALL4])
            ps.append(r_)
        pd.DataFrame(ps).to_csv(os.path.join(out_dir, "lock_auc_per_seed.csv"), index=False)
        pdst = os.path.join(out_dir, "plain_es")
        os.makedirs(pdst, exist_ok=True)
        for fn in os.listdir(pdir_src):
            if os.path.isfile(os.path.join(pdir_src, fn)):
                _refit_link(os.path.join(pdir_src, fn), os.path.join(pdst, fn))
        if os.path.exists(os.path.join(ld_src, "meta.json")):
            shutil.copy(os.path.join(ld_src, "meta.json"), os.path.join(out_dir, "source_meta.json"))
        thr_d = _fig_thr(os.path.join(pdir_src, "pooled_locked_deep_ens.csv")) \
            if os.path.exists(os.path.join(pdir_src, "pooled_locked_deep_ens.csv")) else {}
        thr_s = {}
        for t in TASKS:
            mm = y[t][dev] >= 0
            thr_s[t] = np.array([float(fit_thr(y[t][dev][mm].astype(int), P_thr[t][mm, k])) for k in range(K)])
        npz = dict(cols=np.array(cols), combos=np.array(COMBO_KEYS), tasks=np.array(TASKS), arm=np.array(arm),
                   delta=np.array(ALL_COMBOS, float),
                   dev_ids=np.array([ids[i] for i in dev]), dev_site=site[dev], dev_X=X[dev],
                   lock_ids=np.array([ids[i] for i in lock]), lock_site=site[lock], lock_X=X[lock],
                   lock_seeds=np.array([s_ for s_, _ in plain]), cv_seed=np.array(s0))
        for t in TASKS:
            npz[f"dev_y__{t}"], npz[f"dev_P__{t}"] = y[t][dev], P_cv[t]
            npz[f"lock_y__{t}"] = y[t][lock]
            npz[f"lock_P__{t}"] = np.stack([pr[t] for _, pr in plain])
            npz[f"lock_stacked__{t}"] = ens[t]
            npz[f"thr_stacked__{t}"] = thr_s[t]
            if t in thr_d:
                npz[f"thr_deep__{t}"] = thr_d[t]
        rec = {"arm": arm, "cv_seed": s0, "lock_seeds": len(plain), **{f"check_{k}": v for k, v in chk.items()}}
        for nm, P_ in (("deep", deep_ens), ("stored_stacked", stored), ("refit_stacked", ens)):
            if P_ is None:
                continue
            for t, (m15, a4) in _refit_m15(P_, lambda t: y[t][lock]).items():
                rec[f"lock_{nm}_{t}_mean15"], rec[f"lock_{nm}_{t}_all4"] = m15, a4
        # 3. external cohort
        if ext is not None and args.ext_hc:
            Xx = _refit_ext_stats(args.ext_hc, ext["ids"], cols, X)
            st_x = _refit_apply(stk, ext["per"], Xx)
            y_x = {t: ext["Y"][t] for t in TASKS if t in ext["Y"]}
            xdst = os.path.join(pdst, "external_ucsf")
            os.makedirs(xdst, exist_ok=True)
            for fn in os.listdir(xd_src):
                if os.path.isfile(os.path.join(xd_src, fn)):
                    _refit_link(os.path.join(xd_src, fn), os.path.join(xdst, fn))
            hdir = os.path.join(xdst, "hc")
            _write_external(hdir, st_x, P_thr, ext["ids"], y_x, f"{arm}@es+hc",
                            {"arm": arm, "model": "stacked: deep head + handcrafted stats (es+hc), refit v1.6.3",
                             "refit": True, "source_external": xd_src, "ext_hc": os.path.abspath(args.ext_hc),
                             "ext_hc_sha": _sha_file(args.ext_hc), **_hc_meta(X, cols),
                             "thresholds": "Youden on the nested stacked dev OOF (es+hc), as on the lock",
                             "stacker": f"fitted on dev OOF head probabilities (CV seed {s0}) + dev stats, C = 0.5; "
                                        f"nothing fitted on the external cohort",
                             "written": datetime.now().isoformat(timespec="seconds")})
            Xd4, Xx4 = X[dev][:, K_ALL4], Xx[:, K_ALL4]
            sh = []
            for j, c in enumerate(cols):
                a_, b_ = Xd4[:, j][np.isfinite(Xd4[:, j])], Xx4[:, j][np.isfinite(Xx4[:, j])]
                if len(a_) > 1 and len(b_) > 1:
                    sh.append({"stat": c, "dev_mean": float(a_.mean()), "dev_sd": float(a_.std()),
                               "ext_mean": float(b_.mean()), "ext_sd": float(b_.std()),
                               "smd": float((b_.mean() - a_.mean()) / a_.std()) if a_.std() > 1e-9 else float("nan")})
            pd.DataFrame(sh).sort_values("smd", key=np.abs, ascending=False).to_csv(
                os.path.join(hdir, "stats_shift.csv"), index=False)
            ens_x = _refit_ens(st_x)
            npz.update(ext_ids=np.array(ext["ids"]), ext_X=Xx, ext_seeds=np.array([s_ for s_, _ in ext["per"]]))
            for t in y_x:
                npz[f"ext_y__{t}"] = y_x[t]
                npz[f"ext_P__{t}"] = np.stack([pr[t] for _, pr in ext["per"]])
                npz[f"ext_stacked__{t}"] = ens_x[t]
            for nm, P_ in (("deep", ext["deep"]), ("stored_stacked", ext["stored"]), ("refit_stacked", ens_x)):
                if P_ is None:
                    continue
                for t, (m15, a4) in _refit_m15(P_, lambda t: ext["Y"].get(t, np.full(len(ext["ids"]), -1))).items():
                    rec[f"ext_{nm}_{t}_mean15"], rec[f"ext_{nm}_{t}_all4"] = m15, a4
        elif xd_src and not args.ext_hc:
            log(f"[!] {arm}: external probabilities found ({xd_src}) but no --ext-hc: external refit skipped")
        np.savez_compressed(os.path.join(out_dir, "stacker_inputs.npz"), **npz)
        json.dump({"arm": arm, "protocol": "es", "posthoc": "es+hc", "refit": True, "refit_version": "v1.6.3",
                   "source_lock": ld_src, "source_external": xd_src, **_hc_meta(X, cols),
                   "original_hc_egd": os.path.abspath(pe_old) if X_old is not None else None,
                   "reproduction_check": chk, "cv_seed_of_stacker": int(s0), "cv_seeds": seeds_cv,
                   "lock_seeds": [int(s_) for s_, _ in plain], "folds_sha": DEV_SHA, "n_dev": int(len(dev)),
                   "n_lock": int(len(lock)), "written": datetime.now().isoformat(timespec="seconds")},
                  open(mp, "w"), indent=1)
        summ.append(rec)
        log(f"{arm}: refit -> {out_dir}")
    if not summ:
        sys.exit("STOP: nothing was refitted" + (f" (reproduction check failed: {failed})" if failed else ""))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(args.out, "refit", "refit_summary.csv"), index=False)
    print("\n" + "=" * 110)
    print("  STACKER REFIT — Mean-15 AUC (ALL4), seed ensemble of the final heads; deep = no stacker")
    print("=" * 110)
    for _, r in S.iterrows():
        print(f"  {r.arm}")
        for coh in ("lock", "ext"):
            line = []
            for t in TK:
                ks = [f"{coh}_{nm}_{t}_mean15" for nm in ("deep", "stored_stacked", "refit_stacked")]
                if not all(k in r and pd.notna(r[k]) for k in (ks[0], ks[2])):
                    continue
                st = f"{r[ks[1]]:.3f}" if ks[1] in r and pd.notna(r[ks[1]]) else "  -  "
                line.append(f"{NAMES.get(t, t)} deep {r[ks[0]]:.3f} | before {st} | refit {r[ks[2]]:.3f} "
                            f"({r[ks[2].replace('mean15', 'all4')]:.3f})")
            if line:
                print(f"    {'held-out' if coh == 'lock' else 'external'}: " + ";  ".join(line))
    if failed:
        print(f"\n  [!] NOT refitted (reproduction check failed): {failed}")
    log(f"refit summary -> {os.path.join(args.out, 'refit', 'refit_summary.csv')}")


def stage_lock_posthoc(arm, sel, exploratory):
    """Lock evaluation of one arm with a posthoc configuration (args.posthoc): the final head
    is trained to the last epoch any task needs, with snapshots; the sub-view weights, beta and
    the stacker come from the dev out-of-fold predictions only."""
    cfg = args.posthoc
    if cfg not in POSTHOC:
        sys.exit(f"STOP: --posthoc {cfg!r}; choose from {', '.join(POSTHOC)}")
    proto, vmode, use_hc = POSTHOC[cfg]
    ep_arm = arm_epochs(arm, args.epochs)
    rows, VP, seeds_cv = [], {}, []
    for s in SEEDS:
        res = load_or_train(arm, s, train_missing=False)
        if res is not None:
            rows += res[0]
            VP[(arm, s)] = res[1]
            seeds_cv.append(s)
    if not seeds_cv:
        sys.exit(f"STOP: no complete CV results of {arm} for seeds {SEEDS} in {args.out}/runs")
    cv = pd.DataFrame(rows)
    cva = cv[cv.split == "val"]
    evs = sorted(int(e) for e in cva.epoch.unique())
    if "task" in proto:
        e_t = {}
        for t in TASKS:
            v = cva.copy()
            v["_c"] = v[f"loss_{t}"] if args.es_metric == "loss" else -v[f"auc15_{t}"]
            e_t[t] = int(v.groupby("epoch")["_c"].mean().idxmin())
    else:
        e0 = final_epoch(crit_curve(cva), "es")
        e_t = {t: e0 for t in TASKS}
    win = {t: ([e for e in evs if abs(e - e_t[t]) <= args.ens_window] if "ens" in proto
               else [e_t[t]]) for t in TASKS}
    need = sorted({e for v in win.values() for e in v})
    log(f"lock stage (posthoc {cfg}): {arm}; final-head epochs per task {e_t}; snapshots {need}")
    # out-of-fold predictions of the same configuration (thresholds; stacker / view weights)
    P_cv = oof_variant(VP, cv, arm, seeds_cv[0], proto)
    P_thr = posthoc_oof(VP, cv, arm, seeds_cv[0], cfg)
    if P_thr is None:
        sys.exit("STOP: the configuration needs the handcrafted stats (--hc-egd / --hc-utsw)")
    P_cv_v = {t: (views_nested(P_cv[t], t, vmode)[0] if vmode else P_cv[t]) for t in TASKS}
    yd = {t: y[t][dev] for t in TASKS}
    all_folds = [va for _, va in folds]
    out_dir = os.path.join(args.out, "lock", f"{arm}__es__{cfg}")
    os.makedirs(out_dir, exist_ok=True)
    X_hc = load_hc()[0] if use_hc else None
    primary, per_seed, seed_probs = None, [], []
    plain = cfg == "es+hc"                 # v1.5.1: the plain es result of the same heads
    plain_probs, plain_seed = [], []
    for s in [int(v) for v in args.lock_seeds.split(",") if v.strip()]:
        snaps = {}

        def cb(e, model):
            L, _ = predict(model, lock)
            snaps[e] = {t: torch.softmax(torch.from_numpy(L[t]), -1)[..., 1].numpy() for t in TASKS}
        tf = time.time()
        model_f, _, _ = train_arm(arm, dev, None, s, ep_arm, stop=max(need), record=False,
                                  snap_epochs=set(need), on_snap=cb)
        probs = {}
        if plain:
            pdir_ = os.path.join(out_dir, "plain_es")
            os.makedirs(pdir_, exist_ok=True)
            torch.save({"state": {k: v.detach().cpu() for k, v in model_f.state_dict().items()},
                        "arm": arm, "arm_cfg": get_arm(arm), "recipe": recipe(arm),
                        "protocol": "es", "epochs_trained": int(max(need)), "schedule_epochs": ep_arm,
                        "es_metric": args.es_metric, "seed": s, "folds_sha": DEV_SHA, "tasks": tasks},
                       os.path.join(pdir_, f"final_head_s{s}.pt"))
        del model_f
        free()
        if plain:
            pp = {t: snaps[e_t[t]][t] for t in TASKS}
            plain_probs.append((s, pp))
            r0_ = {"seed": s}
            for t in TK:
                m = y[t][lock] >= 0
                a = auc_cols(y[t][lock][m], pp[t][m])
                r0_[f"{t}_mean15"], r0_[f"{t}_all4"] = float(np.nanmean(a)), float(a[K_ALL4])
            plain_seed.append(r0_)
        for t in TASKS:
            pt = np.mean([snaps[e][t] for e in win[t]], 0)
            if vmode == "mean":
                pt = views_combine(pt)
            elif vmode == "auc":
                b = choose_beta(P_cv[t], yd[t], all_folds)
                m = yd[t] >= 0
                pt = views_combine(pt, b * _view_auc(P_cv[t][m], yd[t][m]))
            if use_hc:
                m = yd[t] >= 0
                st = Stacker(True).fit(P_cv_v[t][m], X_hc[dev][m], yd[t][m])
                pt = st.predict(pt, X_hc[lock])
            probs[t] = pt
        log(f"  final head seed {s}: {(time.time() - tf) / 60:.1f} min")
        if primary is None:
            primary = probs
        seed_probs.append((s, probs))
        r = {"seed": s}
        for t in TK:
            m = y[t][lock] >= 0
            a = auc_cols(y[t][lock][m], probs[t][m])
            r[f"{t}_mean15"], r[f"{t}_all4"] = float(np.nanmean(a)), float(a[K_ALL4])
        per_seed.append(r)
    write_lock_extras(out_dir, seed_probs, P_thr, f"{arm}@es+{cfg}")
    if plain:                                         # v1.5.1
        pdir = os.path.join(out_dir, "plain_es")
        os.makedirs(pdir, exist_ok=True)
        P_plain, _ = oof_probs(VP, cv, arm, seeds_cv[0], "es")   # thresholds as in stage_lock
        print(f"  plain es (same final heads, no stacking) -> {pdir}")
        write_lock_extras(pdir, plain_probs, P_plain, f"{arm}@es")
        deep_records(plain_probs[0][1], P_plain, f"{arm}@es").to_csv(
            os.path.join(pdir, "pooled_locked_deep.csv"), index=False)
        pd.DataFrame([{"pid": ids[i], "site": int(site[i]), "combo": c, "mods": MODS_LABEL[c],
                       "task": t, "y": int(y[t][i]), "prob": float(plain_probs[0][1][t][j, k])}
                      for k, c in enumerate(COMBO_KEYS) for t in TASKS for j, i in enumerate(lock)]
                     ).to_csv(os.path.join(pdir, "deep_lock_probs.csv"), index=False)
        if len(plain_seed) > 1:
            pd.DataFrame(plain_seed).to_csv(os.path.join(pdir, "lock_auc_per_seed.csv"), index=False)
    tab = deep_records(primary, P_thr, f"{arm}@es+{cfg}")
    tab.to_csv(os.path.join(out_dir, "pooled_locked_deep.csv"), index=False)
    pd.DataFrame([{"pid": ids[i], "site": int(site[i]), "combo": c, "mods": MODS_LABEL[c],
                   "task": t, "y": int(y[t][i]), "prob": float(primary[t][j, k])}
                  for k, c in enumerate(COMBO_KEYS) for t in TASKS for j, i in enumerate(lock)]
                 ).to_csv(os.path.join(out_dir, "deep_lock_probs.csv"), index=False)
    if len(per_seed) > 1:
        pd.DataFrame(per_seed).to_csv(os.path.join(out_dir, "lock_auc_per_seed.csv"), index=False)
    print("\n" + "=" * 100)
    print(f"  LOCK — {arm}@es + posthoc {cfg} "
          f"({'EXPLORATORY: not the selected arm' if exploratory else 'selected arm'})")
    print("=" * 100)
    for t in TK:
        s_ = tab[tab.task == t]
        a4 = s_[s_.combo == "1111"].iloc[0]
        print(f"  {NAMES.get(t, t):<7} Mean-15 lock AUC {s_.lock_auc.mean():.3f}   ALL4 {a4.lock_auc:.3f} "
              f"[{a4.lock_auc_lo:.3f}-{a4.lock_auc_hi:.3f}]   bAcc (Mean-15) {s_.bacc.mean() * 100:.1f}%   "
              f"CV Mean-15 {s_.cv_auc.mean():.3f}")
    json.dump({"arm": arm, "protocol": "es", "posthoc": cfg, "exploratory": exploratory,
               "epochs_per_task": e_t, "snapshots": need, "schedule_epochs": ep_arm,
               "es_metric": args.es_metric, "lock_seeds": args.lock_seeds, "cv_seeds": seeds_cv,
               "folds_sha": DEV_SHA, "n_dev": int(len(dev)), "n_lock": int(len(lock)),
               "written": datetime.now().isoformat(timespec="seconds")},
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    log(f"lock outputs -> {out_dir}")


def stage_external():
    """v1.5.1: the frozen final heads of one lock folder on an external cohort (UCSF-PDGM).
    Nothing is fitted on the external cohort: thresholds = Youden on this arm's dev out-of-fold
    predictions (as on the lock); probabilities = mean over the final heads (seed ensemble), plus
    every head on its own.
    v1.5.2: --ext-hc <stats csv of the external cohort> also evaluates the stacked model (es+hc):
    the stacker is fitted exactly as at lock time (dev out-of-fold head probabilities of the first
    CV seed + dev handcrafted stats, C = 0.5) and applied to every final head's external
    probabilities with the external stats; thresholds from the nested stacked dev OOF. Output in
    <ext-out>/hc/. The external stats must come from the same extractor (same columns)."""
    global G, cdev
    import glob
    src = args.ext_from
    cks = sorted(glob.glob(os.path.join(src or "", "final_head_s*.pt")))
    if not cks:
        sys.exit(f"STOP: no final_head_s*.pt in {src} (--ext-from: a lock folder; for an es+hc "
                 f"folder use its plain_es/ subfolder)")
    ck0 = torch.load(cks[0], map_location="cpu", weights_only=False)
    arm = ck0["arm"]
    if ck0.get("folds_sha") not in (None, DEV_SHA):
        sys.exit(f"STOP: {cks[0]} was trained on other dev folds ({ck0.get('folds_sha')} vs {DEV_SHA})")
    rows, VP, seeds_cv = [], {}, []
    for s_ in SEEDS:
        res = load_or_train(arm, s_, train_missing=False)
        if res is not None:
            rows += res[0]
            VP[(arm, s_)] = res[1]
            seeds_cv.append(s_)
    if not seeds_cv:
        sys.exit(f"STOP: no CV results of {arm} for seeds {SEEDS} (thresholds come from them; "
                 f"--resume-from <cv output>)")
    cv = pd.DataFrame(rows)
    P_oof, _ = oof_probs(VP, cv, arm, seeds_cv[0], "es")
    ids_x = [str(p) for p in json.load(open(args.ucsf_ids))]
    lab_x = (pd.read_csv(os.path.join(args.ucsf_dir, "labels.csv"), dtype={"patient_id": str})
             .set_index("patient_id").loc[ids_x])
    col_x = {t: tasks[t]["col"] for t in TASKS}
    if args.codel_col and "codel" in col_x:
        col_x["codel"] = args.codel_col
    y_x = {t: pd.to_numeric(lab_x[c], errors="coerce").fillna(-1).values.astype(int)
           for t, c in col_x.items() if c in lab_x.columns}
    for t in TASKS:
        if t not in y_x:
            log(f"[!] external labels.csv has no column {col_x[t]!r}: task {t} skipped")
    cache_x = load_cache(args.ucsf_cache, ids_x)
    if cache_x["f_en"].shape[0] != len(ids_x):
        sys.exit(f"STOP: external cache holds {cache_x['f_en'].shape[0]} patients, ids {len(ids_x)}")
    out_dir = args.ext_out or os.path.join(src, "external_ucsf")
    os.makedirs(out_dir, exist_ok=True)
    log(f"external stage: {arm} ({len(cks)} final heads from {src}) on {len(ids_x)} patients; "
        f"labelled " + ", ".join(f"{t} {int((v >= 0).sum())} (pos {int((v == 1).sum())})"
                                 for t, v in y_x.items()))
    G_keep, c_keep = G, cdev
    G = {k: torch.from_numpy(np.asarray(cache_x[k])) for k in KEYS}
    cdev = torch.device("cpu")
    seed_probs = []
    try:
        for p in cks:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if ck["arm"] != arm:
                sys.exit(f"STOP: {p} holds arm {ck['arm']}, {cks[0]} holds {arm}")
            h = build_head(arm, tasks, idh_mut=IDH_MUT).to(device)
            h.load_state_dict({k: v.to(device) for k, v in ck["state"].items()}, strict=True)
            L, _ = predict(h, np.arange(len(ids_x)))
            seed_probs.append((int(ck["seed"]),
                               {t: torch.softmax(torch.from_numpy(L[t]), -1)[..., 1].numpy() for t in TASKS}))
            del h
            free()
    finally:
        G, cdev = G_keep, c_keep
    out_meta = {"arm": arm, "source": os.path.abspath(src), "heads": [os.path.basename(c) for c in cks],
                "epochs_trained": ck0.get("epochs_trained"), "folds_sha": DEV_SHA,
                "ucsf_ids": os.path.abspath(args.ucsf_ids), "ucsf_cache": os.path.abspath(args.ucsf_cache),
                "label_cols": col_x, "written": datetime.now().isoformat(timespec="seconds")}
    _write_external(out_dir, seed_probs, P_oof, ids_x, y_x, f"{arm}@es",
                    dict(out_meta, model="deep head (plain es)",
                         thresholds="Youden on dev OOF (es), as on the lock"))
    if not args.ext_hc:
        return
    # ---- v1.5.2: the stacked model (es+hc) on the external cohort
    X_hc, cols = load_hc()
    if X_hc is None:
        sys.exit("STOP: --ext-hc needs the dev handcrafted stats too (--hc-egd / --hc-utsw)")
    dx = pd.read_csv(args.ext_hc, dtype={"pid": str, "patient_id": str, "combo": str})
    idc = "pid" if "pid" in dx.columns else "patient_id"
    dx["combo"] = dx.combo.astype(str).str.zfill(4)
    miss_c = [c for c in cols if c not in dx.columns]
    if miss_c:
        ud = dev[site[dev] == 1]
        nan_u = [c for c in miss_c if not np.isfinite(X_hc[ud][:, :, cols.index(c)]).any()]
        hard = [c for c in miss_c if c not in nan_u]
        if hard:
            sys.exit(f"STOP: {args.ext_hc} lacks {len(hard)} of the {len(cols)} stats columns the stacker was "
                     f"trained on, e.g. {hard[:6]}: build it with the same extractor as the dev stats")
        log(f"[!] {nan_u}: not in the external stats and absent for every UTSW dev patient too -> NaN for the "
            f"external cohort, exactly as for the UTSW rows in training")
        for c in nan_u:
            dx[c] = np.nan
    pos = {p: i for i, p in enumerate(ids_x)}
    dx["_i"], dx["_k"] = dx[idc].map(pos), dx.combo.map({c: j for j, c in enumerate(COMBO_KEYS)})
    dx = dx[dx._i.notna() & dx._k.notna()]
    Xx = np.full((len(ids_x), K, len(cols)), np.nan)
    Xx[dx._i.astype(int).values, dx._k.astype(int).values] = dx[cols].apply(pd.to_numeric, errors="coerce").values
    Xx, _nbx = _hc_enforce_blind(Xx, cols)
    if _nbx:
        log(f"[!] external statistics: {_nbx} values of sequences absent from their subset set to NaN (v1.6.4 guard)")
    cov = float(np.isfinite(Xx).any(2).mean())
    n_none = int((~np.isfinite(Xx).any((1, 2))).sum())
    log(f"external stats: {os.path.basename(args.ext_hc)}, {len(cols)} columns, {100 * cov:.0f}% of (patient, "
        f"subset) cells present; patients without any stats {n_none}")
    # distribution shift of every statistic (all four sequences), standardised by the dev spread
    Xd4, Xx4 = X_hc[dev][:, K_ALL4], Xx[:, K_ALL4]
    sh = []
    for j, c in enumerate(cols):
        a, b = Xd4[:, j][np.isfinite(Xd4[:, j])], Xx4[:, j][np.isfinite(Xx4[:, j])]
        if len(a) > 1 and len(b) > 1:
            sh.append({"stat": c, "dev_mean": float(a.mean()), "dev_sd": float(a.std()),
                       "ext_mean": float(b.mean()), "ext_sd": float(b.std()),
                       "smd": float((b.mean() - a.mean()) / a.std()) if a.std() > 1e-9 else float("nan")})
    SH = pd.DataFrame(sh).sort_values("smd", key=np.abs, ascending=False)
    hdir = os.path.join(out_dir, "hc")
    os.makedirs(hdir, exist_ok=True)
    SH.to_csv(os.path.join(hdir, "stats_shift.csv"), index=False)
    big = SH[SH.smd.abs() > 0.5]
    log(f"stats shift (ALL4, external vs dev, standardised mean difference): {len(big)} of {len(SH)} with "
        f"|SMD| > 0.5" + (": " + ", ".join(f"{r.stat} {r.smd:+.2f}" for r in big.head(8).itertuples())
                          if len(big) else ""))
    P_cv = oof_variant(VP, cv, arm, seeds_cv[0], "es")
    P_thr = posthoc_oof(VP, cv, arm, seeds_cv[0], "es+hc")
    stk = {}
    for t in TASKS:
        yd_ = y[t][dev]
        m = yd_ >= 0
        stk[t] = Stacker(True).fit(P_cv[t][m], X_hc[dev][m], yd_[m])
    st_probs = [(s_, {t: stk[t].predict(pr[t], Xx) for t in TASKS}) for s_, pr in seed_probs]
    _write_external(hdir, st_probs, P_thr, ids_x, y_x, f"{arm}@es+hc",
                    dict(out_meta, model="stacked: deep head + handcrafted stats (es+hc)",
                         ext_hc=os.path.abspath(args.ext_hc), ext_hc_sha=_sha_file(args.ext_hc),
                         thresholds="Youden on the nested stacked dev OOF (es+hc), as on the lock",
                         stacker="fitted on dev OOF head probabilities (CV seed "
                                 f"{seeds_cv[0]}) + dev stats, C = 0.5; nothing fitted on the external cohort"))


def _sha_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _write_external(out_dir, seed_probs, P_thr, ids_x, y_x, label, meta):
    """Seed-ensemble metrics, per-seed AUCs and probabilities of one external evaluation."""
    os.makedirs(out_dir, exist_ok=True)
    ens = {t: np.mean([pr[t] for _, pr in seed_probs], 0) for t in TASKS}
    recs, per_seed = [], []
    for t in [t for t in TK if t in y_x]:
        m = y_x[t] >= 0
        yy = y_x[t][m]
        mm = y[t][dev] >= 0
        for k, ckey in enumerate(COMBO_KEYS):
            pp = ens[t][m, k]
            thr = float(fit_thr(y[t][dev][mm].astype(int), P_thr[t][mm, k]))
            if len(np.unique(yy)) == 2:
                a, lo, hi = boot_auc_ci(yy, pp, args.lock_n_boot, C.SEED)
                met = full_metrics(yy, pp, thr)
            else:
                a = lo = hi = float("nan")
                met = {}
            recs.append({"task": t, "combo": ckey, "mods": MODS_LABEL[ckey], "head_arm": label,
                         "n": int(m.sum()), "n_pos": int((yy == 1).sum()), "thr": thr,
                         "auc": a, "auc_lo": lo, "auc_hi": hi,
                         **{k_: met.get(k_, np.nan) for k_ in ("acc", "bacc", "sens", "spec", "ppv",
                                                                "npv", "f1")},
                         "mean_prob": float(pp.mean()), "prevalence": float(yy.mean())})
        for s_, pr in seed_probs:
            per_seed.append({"seed": s_, "task": t,
                             "mean15": float(np.nanmean(auc_cols(yy, pr[t][m]))),
                             "all4": float(auc_cols(yy, pr[t][m])[K_ALL4])})
    tab = pd.DataFrame(recs)
    tab.to_csv(os.path.join(out_dir, "external_metrics.csv"), index=False)
    pd.DataFrame(per_seed).to_csv(os.path.join(out_dir, "external_auc_per_seed.csv"), index=False)

    def long(pr):
        return pd.DataFrame([{"pid": ids_x[i], "combo": c, "mods": MODS_LABEL[c], "task": t,
                              "y": int(y_x[t][i]), "prob": float(pr[t][i, k])}
                             for k, c in enumerate(COMBO_KEYS) for t in y_x for i in range(len(ids_x))])
    long(ens).to_csv(os.path.join(out_dir, "external_probs_ens.csv"), index=False)
    for s_, pr in seed_probs:
        long(pr).to_csv(os.path.join(out_dir, f"external_probs_s{s_}.csv"), index=False)
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print("\n" + "=" * 100)
    print(f"  EXTERNAL — {label}, seed ensemble of {len(seed_probs)} final heads; nothing fitted on this cohort")
    print("=" * 100)
    wt = np.array(["1" == c[1] for c in COMBO_KEYS])
    for t in [t for t in TK if t in y_x]:
        s_ = tab[tab.task == t]
        a = s_.auc.values
        a4 = s_[s_.combo == "1111"].iloc[0]
        print(f"  {NAMES.get(t, t):<7} n {int(a4.n)} (pos {int(a4.n_pos)})  Mean-15 {np.nanmean(a):.3f}  "
              f"ALL4 {a4.auc:.3f} [{a4.auc_lo:.3f}-{a4.auc_hi:.3f}]  with T1ce {np.nanmean(a[wt]):.3f}  "
              f"without {np.nanmean(a[~wt]):.3f}" + ("   [minority < 25: exploratory]"
                                                       if min(a4.n_pos, a4.n - a4.n_pos) < 25 else ""))
    log(f"external outputs -> {out_dir}")


# ═════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ═════════════════════════════════════════════════════════════════════════════
if args.stage == "lock":
    stage_lock()
    sys.exit(0)
if args.stage == "external":
    stage_external()
    sys.exit(0)
if args.stage == "snapshots":
    stage_snapshots()
    sys.exit(0)
if args.stage == "refit":
    stage_refit()
    sys.exit(0)

log(f"stage {args.stage}: arms {ARM_LIST}; seeds {SEEDS}; default schedule {args.epochs} epochs "
    f"(arms *_e<N>: N); es criterion {args.es_metric}; selection by {args.select_by}; "
    f"evaluation every {args.eval_every} epoch(s)")
with torch.no_grad():
    for a in ARM_LIST:
        torch.manual_seed(0)
        log(f"   {a:<28} {count_params(build_head(a, tasks)):>10,} parameters  "
            f"recipe {get_arm(a)['recipe']:<7} {arm_epochs(a, args.epochs):>4} ep  {get_arm(a)['desc']}")
if args.stage == "posthoc":
    stage_posthoc()
    sys.exit(0)
if args.stage == "ablation":
    stage_ablation()
    sys.exit(0)
if args.stage == "ablation_lock":
    stage_ablation_lock()
    sys.exit(0)
if args.stage == "figdata":
    stage_figdata()
    sys.exit(0)
cv, VP, META, done = collect(ARM_LIST, train_missing=(args.stage == "cv"))
if args.no_report:
    log(f"--no-report: {len(done)} of {len(ARM_LIST)} arms complete; run --stage report for the tables")
    sys.exit(0)
if not done:
    sys.exit("STOP: no arm has complete results.")
if args.ref_arm not in done:
    log(f"[warn] reference arm {args.ref_arm} incomplete: deltas and the selection are skipped")
report(cv, VP, META, done)
log("finished")
