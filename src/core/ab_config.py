"""
═══════════════════════════════════════════════════════════════════════════════
ab_config.py — single source of truth for the MMTSeg fine-tuning x MCFL ablation
═══════════════════════════════════════════════════════════════════════════════

Every downstream script imports this module and nothing else for configuration,
so a run is fully described by this file plus the split JSON it produces.

READ THE THREE DECISIONS BELOW BEFORE RUNNING ANYTHING. They are the parts a
reviewer will attack, not the hyperparameters.
═══════════════════════════════════════════════════════════════════════════════
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR  = os.environ.get("EGD_PRE", "EGD_MMTSeg_Preprocessed")
BASE_CKPT = os.environ.get("BACKBONE_CKPT", "latest.pt")   # the 1,000-epoch backbone WITH L_MFD (reported)

WORK_DIR   = os.environ.get("EGD_WORK", "ft_ablation")
SPLIT_PATH = os.path.join(WORK_DIR, "split.json")
CKPT_DIR   = os.path.join(WORK_DIR, "checkpoints")
CACHE_ROOT = os.path.join(WORK_DIR, "caches")
RESULT_DIR = os.path.join(WORK_DIR, "results")
LOG_DIR    = os.path.join(WORK_DIR, "logs")

SEED = 42


# ═════════════════════════════════════════════════════════════════════════════
# DECISION 1 — LEAKAGE POLICY.  This is the single most important switch here.
# ═════════════════════════════════════════════════════════════════════════════
# Fine-tuning the backbone on EGD and then cross-validating classification on
# EGD means the feature extractor has already adapted to the images it is later
# scored on. The molecular LABELS never touch the backbone (fine-tuning is
# whole-tumour segmentation only), so this is not label leakage -- but it is
# transductive feature adaptation, and it inflates the estimate relative to a
# genuinely unseen cohort. Three policies, in decreasing order of defensibility:
#
#   "disjoint"     A fixed adaptation pool is carved out of EGD and used ONLY
#                  for backbone fine-tuning. It never appears in any
#                  classification fold. Zero contamination, one feature cache
#                  per backbone. DEFAULT.
#
#   "fold_nested"  The support set is drawn from each CV training fold, so the
#                  backbone is refit per fold. Also leakage-free and keeps the
#                  full cohort for classification, but costs N_FOLDS x the
#                  fine-tuning AND N_FOLDS x the feature cache per fraction.
#                  Budget ~5x. Use for a camera-ready confirmation run.
#
#   "transductive" Fine-tune on the whole cohort, cross-validate on the whole
#                  cohort. Cheapest and what most papers silently do. Only use
#                  it if you state it explicitly in the manuscript.
ADAPT_POLICY = "disjoint"

# Adaptation-pool sizing (ADAPT_POLICY == "disjoint" only).
POOL_TARGET = 90           # patients moved out of the classification cohort.
                           # Bigger pool = more adaptation data but fewer
                           # patients left to classify; ab_common prints the
                           # exact per-task cost when the split is built.
FT_VAL_N    = 10           # of those, held out from every support set and used
                           # for fine-tuning model selection (best-Dice ckpt)

# How the pool is chosen.
#   "label_poor_first"  Prefer patients with the FEWEST usable molecular labels.
#                       EGD's molecular labels are sparse (codel n=166/374), so
#                       this buys a large adaptation pool at almost no cost in
#                       classification power. CAVEAT: molecular-testing
#                       indication correlates with tumour type, so the pool is
#                       not a random sample of image appearance. Disclose it,
#                       and run "random_stratified" once as a sensitivity check.
#   "random_stratified" Random, stratified on the same strata as the CV folds.
POOL_SELECTION = "label_poor_first"


# ═════════════════════════════════════════════════════════════════════════════
# DECISION 2 — WHICH PARAMETERS THE FINE-TUNING IS ALLOWED TO MOVE.
# ═════════════════════════════════════════════════════════════════════════════
# The radiomics head consumes three cached tensors:
#     f_en      = CMF output           <- encoders + UFE + CMF
#     seg_feat  = seg_dec.up5 output   <- the above + seg_dec
#     seg_pred  = seg_dec.head_final   <- the above + seg_dec
#
# With USE_MCFL=False (your best configuration) f_en is the dominant input.
# So FT_MODE="decoder" -- the safe default in the original few-shot code --
# would leave f_en BIT-IDENTICAL to zero-shot and the ablation would measure
# almost nothing. Any mode that does not touch {norm, ufe, cmf, encoder} is
# rejected by an assertion in ab_finetune.set_trainable().
#
# Composable tokens, joined with "+":
#   norm     InstanceNorm3d affine params everywhere (incl. inside enc_m) --
#            cheapest way to move f_en; ~tens of thousands of params.
#   decoder  seg_dec
#   cmf      cross-modal fusion
#   ufe      per-modality Mamba-Transformer enhancement
#   encoder  enc_m (all four modality encoders) -- heaviest
#   full     everything trainable
FT_MODE = "norm+decoder"

# Alternative modes worth ablating once the main sweep is done:
FT_MODE_VARIANTS = ["norm", "norm+decoder", "norm+decoder+cmf"]


# ═════════════════════════════════════════════════════════════════════════════
# DECISION 3 — EQUAL OPTIMISATION BUDGET ACROSS FRACTIONS.
# ═════════════════════════════════════════════════════════════════════════════
# If every fraction runs the same number of EPOCHS, the 100% run takes 10x more
# gradient steps than the 10% run and the ablation confounds "more data" with
# "more optimisation". Budgeting in STEPS isolates data quantity, which is what
# the ablation claims to measure. Keep "steps" unless you have a reason.
FT_BUDGET_MODE = "steps"        # "steps" | "epochs"
FT_STEPS       = 600            # optimiser steps (after accumulation)
FT_EPOCHS      = 25             # only used when FT_BUDGET_MODE == "epochs"

FRACTIONS = [0.0, 0.10, 0.30, 0.50, 1.00]   # 0.0 == zero-shot anchor
# Repeats capture support-SAMPLING variance, which dominates at small
# fractions. Cost is linear in the total: each repeat is one fine-tune + one
# feature cache + len(MCFL_SETTINGS) CV runs.
FT_REPEATS = {0.10: 2, 0.30: 2, 0.50: 1, 1.00: 1}

FT_LR       = 1e-4
FT_WD       = 1e-5
FT_ACCUM    = 2            # gradient accumulation; batch is 1 volume
FT_WARMUP   = 50           # linear warmup steps before cosine decay
FT_CLIP     = 1.0
FT_AMP      = True
FT_GRAD_CKPT = True        # gradient checkpointing on the encoders. Required
                           # when FT_MODE touches encoder params on 8GB; costs
                           # ~30% time, saves several GB.
FT_EVAL_EVERY = 100        # steps between validation Dice evaluations
FT_EVAL_COMBOS = ["1111", "0100", "1000"]   # full / T1ce-only / FLAIR-only


# ── Radiomics CV (architecture kept identical to rsmtmamba_radiomics.py) ─────
MCFL_SETTINGS = [False, True]     # the second ablation axis
CACHE_RES = 8
D_MODEL   = 128
N_FOLDS   = 5
EPOCHS    = 120
LR        = 3e-4
WD        = 1e-4
BS        = 16
DROPOUT   = 0.3
TAU       = 1.0
W_AUX     = 0.25
INNER_VAL = 0.2
N_BOOTSTRAP = 1000
MCFL_LR_MULT = 3.0        # MCFL's parameters start at near-zero
                          # contribution via a LayerScale-style gate (see
                          # rsmtmamba_radiomics.RadiomicsHead.mcfl_gate) and
                          # need a head start to catch up within the shared
                          # 120-epoch schedule. Applies only when a variant
                          # actually has MCFL on; MCFL-off runs are entirely
                          # unaffected by this knob.


# ── Cache behaviour ──────────────────────────────────────────────────────────
CACHE_AMP = False          # True halves cache-build time but makes the numbers
                           # not bit-comparable with your existing fp32 run.
                           # Leave False so the 0% anchor reproduces exactly.
KEEP_CACHES = False        # delete a fine-tuned backbone's cache after its CV
                           # runs finish. The 0% cache is ALWAYS retained (the
                           # feature-drift audit needs it).
VERIFY_FAST_CACHE = True   # on the first cache build, assert the fast path
                           # matches the literal per-subset path


# ── Optional extra stages ────────────────────────────────────────────────────
SEG_QUERY_N = 30           # patients for the post-hoc 15-subset Dice eval
RUN_CONFOUND_AUDIT = True  # scanner / age / sex only baseline per task


# ── Primary endpoint & calibration (report stage, no extra GPU time) ─────────
# The per-(task, fraction) breakdown with Holm correction across every cell
# is exploratory: 15 simultaneous tests dilutes power and a claim built by
# reading the best-looking cell off that table is exactly what Holm exists
# to guard against. PRIMARY_ENDPOINT_TASKS defines the ONE pre-specified
# comparison -- pooled across these tasks, MCFL-on vs off, at the zero-shot
# backbone -- that should carry the headline claim; the per-cell table stays
# in the report as secondary/exploratory context only.
PRIMARY_ENDPOINT_TASKS = ["idh", "codel", "grade"]
CALIBRATION_N_BINS = 10


# ── Robustness sub-study: repeated head-training seeds at a fixed backbone ───
# Cheap relative to the fraction sweep: no backbone fine-tuning and no cache
# rebuild beyond the first (features only depend on the backbone, not on the
# head-training seed), so this is where statistical power should be bought
# once the fraction sweep has told you which backbone(s) are worth a closer
# look. Run with `--stage robustness`.
ROBUSTNESS_TAGS = ["f000_r0", "f010_r0"]              # cached-backbone tags to re-run;
                                           # append the sweep's best
                                           # fraction/repeat tag once
                                           # `report` has told you which one
# 5 independent head-training seeds per (tag, mcfl) cell. Deliberately
# excludes SEED (42): run_cv derives everything (weight init, minibatch
# order, inner threshold split) purely from the `seed` argument given
# identical cache/folds/tasks_cfg, so seed=42 would reproduce the tag's own
# original run bit-for-bit -- a wasted CV pass, not a new draw. Guarded by
# an assertion in stage_robustness in case this list is edited later.
ROBUSTNESS_HEAD_SEEDS = [142, 242, 342, 442, 542]


for _d in (WORK_DIR, CKPT_DIR, CACHE_ROOT, RESULT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)
