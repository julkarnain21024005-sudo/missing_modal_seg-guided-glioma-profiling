"""
═══════════════════════════════════════════════════════════════════════════════
van der Voort et al. PS-Net — faithful re-implementation (PyTorch), trained and
evaluated on OUR pooled EGD + UTSW cohort with OUR locked test set (same 140
patients, same 15 sequence subsets as MMTSeg + RadiomicsHead, GMMAS, RISEN and
Wu et al.), plus an external test on UCSF-PDGM paired with our model.

Paper : van der Voort SR, Incekara F, Wijnenga MMJ, et al. "Combined molecular
        subtyping, grading, and segmentation of glioma using multi-task deep
        learning." Neuro-Oncology 2023;25(2):279-289. doi 10.1093/neuonc/noac166
        (preprint arXiv 2010.04425)
Code  : github.com/Svdvoort/PrognosAIs_glioma (Scripts/custom_definitions.py =
        PSNET_3D, Data/config_prognosais_model.yaml = every hyperparameter) and
        the PrognosAIs package 0.2.7 it runs on (U-Net blocks, losses,
        augmentation, class weights).
The published TRAINED model is scored separately by vdv_published.py (their
Docker, as released). It must not be scored on EGD: their Erasmus MC training
data is the Erasmus Glioma Database.
═══════════════════════════════════════════════════════════════════════════════

RUN ON KAGGLE (GPU T4), next to ab_config.py / ab_common.py /
mmtseg_multitask_heads.py — exactly like run_pooled_locked_full.py, GMMAS, Wu

  Session 1 — training + internal (lock) evaluation
    !python vdv_reimpl.py --benchmark                 # s/step, GPU memory, hours
    !python vdv_reimpl.py --ours-csv <pooled_results_full>/pooled_locked_all_subsets.csv
        [--ours-probs <pooled_results_full>/deep_lock_probs.csv]   # paired ΔAUC
        [--val-ids <gmmas_v3>/val_ids.json]          # same 61 validation patients
    The paper arm can need up to ~150 epochs; the run stops cleanly at
    --time-limit-h (11.3 h). Save the version, attach /kaggle/working/vdv_out as a
    dataset and rerun the SAME command with --resume-from /kaggle/input/<it>/vdv_out
    (the all4_md arm then continues in the next session).

  Session 2 — external test on UCSF-PDGM (no EGD/UTSW data, no ab_* modules)
    !python vdv_reimpl.py --stages external --resume-from /kaggle/input/<run>/vdv_out \
        --external-dir /kaggle/input/<ucsf>/UCSF_MMTSeg_Preprocessed \
        --ours-ext-pred /kaggle/input/<ours ucsf>/ucsf_predictions.csv \
        [--published-pred <vdv_published output>/published_ucsf_predictions.csv]
    Sensitivity: rerun with --codel-col codel_1p19q_dx (files get a suffix).

  Anywhere (CPU) — paired lock comparison from saved probability files
    python vdv_reimpl.py --stages compare --resume-from <vdv_out> --ours-probs deep_lock_probs.csv

  Self-test (CPU, synthetic, a few minutes):  python vdv_reimpl.py --selftest

WHAT IS FAITHFUL — [P] paper, [C] released code/config (PrognosAIs 0.2.7)
  Network  PS-Net [C custom_definitions.PSNET_3D, config]: 3D U-Net, depth 5,
           32 base filters (32-64-128-256-512), 3×3×3 convs + ReLU with bias;
           level 0: one conv, then a 9×9×9 stride-3 conv instead of pooling; levels
           1-3: two convs, zero-pad odd sizes, 2×2×2 max-pool; batch norm after each
           level; dropout 0.25 after every level; decoder: nearest up-sampling + 2×2×2
           conv (level 0: 9×9×9 stride-3 transposed conv), crop, concatenate, two
           convs; 1×1×1 conv + softmax (2 classes) = tumour mask. Classification:
           global MAX pool of the dropout output of all 9 levels (1,472 features for
           32 filters) → dropout → per task Dense 512 ReLU → Dense → softmax.
           Keras defaults kept: Glorot-uniform kernels, zero biases, BN momentum
           0.99 / eps 1e-3, TF "same" padding (asymmetric where Keras pads so).
  Input    the whole scan, all four sequences [P][C]; full volume, no patches.
  Loss     masked categorical cross-entropy per task with class weights
           N / (n_classes · n_class) from the training labels [C LabelParser], a
           label-less sample contributes 0 [C]; foreground Dice loss for the mask
           (0 when no tumour) [C]; task weights = N_train / N_labelled — this rule
           reproduces the released weights from the paper's label counts (IDH
           1,508/666 = 2.26, released 2.26; 1p/19q 3.43 vs 3.38; grade 1.28 vs 1.33);
           mask weight 1 [C]; L2 1e-5 on the 3×3×3 and up-sampling convs [C].
  Optim.   AdamW lr 1e-5, decoupled weight decay 1e-5 per step (TF-Addons
           semantics, not scaled by the learning rate) [C]; Adam eps 1e-7 (Keras);
           effective batch 8 (1 per GPU × 8 GPUs) [P]; mixed precision [C];
           ReduceLROnPlateau on the training loss (×0.25, patience 5, min 1e-11) [C];
           at most 150 epochs, AverageEarlyStopping on the training loss (mean of the
           last epochs, patience 7, min_delta 1e-3, best weights restored) [P][C];
           every epoch shows each training patient twice (augmentation factor 2) [C].
  Augment  p 0.35 each [C]: brightness ±0.2, contrast ×0.85-1.15 around the channel
           mean, random crop of 0-20 voxels per dimension refilled with zeros [P],
           rotation ±30° about each axis (cubic → trilinear here; mask nearest) [C];
           same geometry for image and mask.

CONFLICTS / CHOICES (disclose)
  • Crop: PrognosAIs 0.2.7 slices a block of crop_size (= 20³ voxels) and pads it
    back — 35 % of training samples would become a 20³ cube in an empty volume. The
    paper describes "0-20 voxels per dimension"; that is implemented.
  • Grade: the published head has 3 classes (II/III/IV); our cohorts and every
    compared model use WHO 2-3 vs 4, so the head has 2 classes here.
  • Effective batch 8 by gradient accumulation (micro-batch --micro-batch); the
    authors' SyncBN pooled statistics over 8 GPUs, here BN sees one micro-batch.
  • Images: our shared 128³ builds (1 mm, brain z-score, centre crop/pad of the
    brain box) — not their ICBM-2009a registration (152×182×145, N4, HD-BET,
    background = minimum). Every compared method reads the same arrays.
  • Mask target: the reference whole-tumour mask (their T2w-hyperintense region).
    Missing task labels handled as theirs (masked); every dev patient has a mask.
  • Model choice: PRIMARY = their rule (final weights after AverageEarlyStopping,
    restored best-loss weights if it stopped). Sensitivity "_bestval" = best internal-
    validation moving average (as for Wu et al.). Thresholds: validation Youden.

MISSING SEQUENCES (the published model needs all four)
  arm paper    PRIMARY — published design, trained on complete data; a missing
               sequence is zero-filled at test time (= brain mean after z-scoring).
  arm all4_md  ADAPTATION (not in the paper): random 1-of-15 sequence subset per
               training sample (our recipe). Labelled "not in the paper".
  Pre-specified primary comparison: vdv_paper vs ours, lock, 15 subsets.

OUTPUT (--out, default /kaggle/working/vdv_out)
  <arm>/final.pt, bestval.pt, last.pt, history.csv, run_config.json
  vdv_lock_all_subsets.csv, vdv_summary.csv (+ WT Dice), vdv_lock_dice.csv,
  vdv_probs_<arm>_lock.csv, vdv_val_probs.csv, thresholds.json, vdv_vs_ours.csv,
  vdv_paired_vs_ours_lock.csv; external: vdv_<ext>_metrics.csv, _summary.csv,
  _dice.csv, _predictions.csv, _contrasts.csv (ours − PS-Net, PS-Net − age_only,
  re-trained − published).
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_VERSION = "vdv_reimpl 1.0 (2026-11-06)"

ap = argparse.ArgumentParser(description="van der Voort et al. 2023 PS-Net re-implementation")
# ── data (Kaggle defaults = the paths of run_pooled_locked_full.py / GMMAS / Wu) ──
ap.add_argument("--egd-dir", default=None, help="EGD 128³ build; default ab_config.DATA_DIR")
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
ap.add_argument("--expect-lock-n", type=int, default=140)
ap.add_argument("--val-ids", default=None,
                help="JSON list of internal-validation ids (e.g. GMMAS val_ids.json); default: "
                     "rebuilt with the GMMAS procedure and seed (same patients)")
ap.add_argument("--val-frac", type=float, default=0.15)
ap.add_argument("--cache", default="auto", choices=["auto", "ram", "lazy"],
                help="ram = all volumes in memory as float16 (~19 MB each); lazy = read each "
                     "npz when used (a reader thread prepares the next micro-batch); auto = "
                     "ram if it needs < 50 %% of the available memory and not under WSL")
# ── run control ──────────────────────────────────────────────────────────────
ap.add_argument("--out", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "vdv_out"))
ap.add_argument("--resume-from", default=None)
ap.add_argument("--stages", default="train,eval", help="train, eval, compare, external")
ap.add_argument("--arms", default="paper,all4_md",
                help="paper (published design, primary), all4_md (adaptation)")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--time-limit-h", type=float, default=11.3)
ap.add_argument("--eval-min-h", type=float, default=0.5)
ap.add_argument("--max-epochs-session", type=int, default=0,
                help="stop after this many epochs in this session, as at the time limit")
# ── training: [P] paper / [C] config_prognosais_model.yaml ──────────────────
ap.add_argument("--max-epochs", type=int, default=150, help="[P][C] N_epoch")
ap.add_argument("--lr", type=float, default=1e-5, help="[C] AdamW learning_rate")
ap.add_argument("--weight-decay", type=float, default=1e-5, help="[C] AdamW weight_decay")
ap.add_argument("--l2", type=float, default=1e-5, help="[C] l2_norm")
ap.add_argument("--dropout", type=float, default=0.25, help="[C]")
ap.add_argument("--filters", type=int, default=32, help="[C] number_of_filters")
ap.add_argument("--dense-units", type=int, default=512, help="[C] dense_units")
ap.add_argument("--eff-batch", type=int, default=8, help="[P] 1 per GPU × 8 GPUs")
ap.add_argument("--micro-batch", type=int, default=2,
                help="volumes per forward pass; gradients accumulated to --eff-batch")
ap.add_argument("--aug-factor", type=int, default=2, help="[C] augmentation_factor")
ap.add_argument("--loss-weights", default="rule", choices=["rule", "paper", "none"],
                help="rule = N_train / N_labelled per task (reproduces the released weights); "
                     "paper = the released constants 2.26 / 3.38 / 1.33")
ap.add_argument("--no-class-weights", action="store_true")
ap.add_argument("--es-patience", type=int, default=7, help="[C] AverageEarlyStopping")
ap.add_argument("--es-min-delta", type=float, default=1e-3)
ap.add_argument("--lr-patience", type=int, default=5, help="[C] ReduceLROnPlateau")
ap.add_argument("--lr-factor", type=float, default=0.25)
ap.add_argument("--min-lr", type=float, default=1e-11)
# ── augmentation [C] augmentation_settings ───────────────────────────────────
ap.add_argument("--aug-p", type=float, default=0.35)
ap.add_argument("--brightness", type=float, default=0.2)
ap.add_argument("--contrast", default="0.85,1.15")
ap.add_argument("--crop-max", type=int, default=20)
ap.add_argument("--rot-deg", type=float, default=30.0)
ap.add_argument("--no-aug", action="store_true")
ap.add_argument("--md-p", type=float, default=1.0,
                help="all4_md: probability that a training sample gets a random sequence subset")
# ── sensitivity checkpoint (best validation) ─────────────────────────────────
ap.add_argument("--val-every", type=int, default=0, help="0 = 1 for paper, 5 for all4_md")
ap.add_argument("--ma-alpha", type=float, default=0.9)
# ── evaluation ───────────────────────────────────────────────────────────────
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--eval-batch", type=int, default=2)
ap.add_argument("--ours-csv", default=None)
ap.add_argument("--ours-probs", default=None)
# ── external ─────────────────────────────────────────────────────────────────
ap.add_argument("--external-dir", default=None)
ap.add_argument("--ext-name", default="ucsf")
ap.add_argument("--codel-col", default=None)
ap.add_argument("--ours-ext-pred", default=None)
ap.add_argument("--published-pred", default=None,
                help="vdv_published.py output (patient_id, task, prob) for the same cohort")
ap.add_argument("--kept-min", type=float, default=0.95)
# ── misc ─────────────────────────────────────────────────────────────────────
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--benchmark", action="store_true")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--synthetic", action="store_true", help="(testing) synthetic cohort, keep --out")
args = ap.parse_args()

SYNTH_V = 36
if args.selftest or args.synthetic:
    if args.selftest:
        args.out = os.path.join(os.getcwd(), "vdv_selftest_out")
        shutil.rmtree(args.out, ignore_errors=True)
        args.stages = "train,eval,external"
        args.arms = "paper,all4_md"
    args.selftest = True
    args.filters, args.dense_units = 4, 16
    args.max_epochs, args.eff_batch, args.micro_batch = 8, 4, 2
    args.n_boot, args.expect_lock_n, args.workers = 60, 0, 2
    args.val_frac, args.crop_max = 0.3, 4
    args.es_patience, args.lr_patience = 1, 1

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda" and not args.no_amp
if DEV.type == "cuda":
    torch.backends.cudnn.benchmark = True
T0 = time.time()
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]
ARM_LIST = [a.strip() for a in args.arms.split(",") if a.strip()]
SESSION = {"epochs": 0}

MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]
SHORT = ["F", "Tc", "T1", "T2"]
ALL_COMBOS = [tuple(int(i in c) for i in range(4))
              for r in range(1, 5) for c in itertools.combinations(range(4), r)]
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
MODS_LABEL = {k: ("ALL4" if k == "1111" else
                  "+".join(SHORT[i] for i in range(4) if k[i] == "1")) for k in COMBO_KEYS}
DROP_ONE = ["1110", "1101", "1011", "0111"]
WITH_T1CE = [k for k in COMBO_KEYS if k[1] == "1"]
WITHOUT_T1CE = [k for k in COMBO_KEYS if k[1] == "0"]
TASK_ORDER = ("idh", "codel", "grade")
PAPER_LOSS_W = {"idh": 2.26, "codel": 3.38, "grade": 1.33}      # [C] loss_weights
REF_MIN_VOX = 10                                                 # Dice: usable reference

ARMS = {
    "paper":   {"ch": [0, 1, 2, 3], "md": False,
                "desc": "published design: four sequences, missing input zero-filled"},
    "all4_md": {"ch": [0, 1, 2, 3], "md": True,
                "desc": "ADAPTATION: random 1-of-15 sequence subset per training sample"},
}
for a in ARM_LIST:
    if a not in ARMS:
        sys.exit(f"[STOP] unknown arm '{a}'. Choose from {list(ARMS)}")
CKPTS = [("final", ""), ("bestval", "_bestval")]     # (file stem, label suffix); final = primary

PUBLISHED = {"TCGA test (n=240), their Table": {"idh": 0.90, "codel": 0.85, "grade": None},
             "TCGA, recomputed from their test_predictions.csv":
                 {"idh": 0.896, "codel": 0.852, "grade": 0.906}}


# ═════════════════════════════════════════════════════════════════════════════
# 0. SMALL HELPERS (same as wu_reimpl.py)
# ═════════════════════════════════════════════════════════════════════════════
def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


def hours_left():
    return args.time_limit_h - (time.time() - T0) / 3600


def session_over():
    return hours_left() <= 0 or (args.max_epochs_session > 0
                                 and SESSION["epochs"] >= args.max_epochs_session)


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sha(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def save_pt(path, **kw):
    tmp = path + ".tmp"
    torch.save(kw, tmp)
    os.replace(tmp, path)


def load_pt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def autocast():
    if not AMP:
        return torch.autocast("cpu", enabled=False)
    try:
        return torch.amp.autocast("cuda", dtype=torch.float16)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast()


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=AMP)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def is_wsl():
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in open("/proc/version").read().lower()
    except OSError:
        return False


# ═════════════════════════════════════════════════════════════════════════════
# A. COHORT — identical to run_pooled_locked_full.py (and GMMAS / RISEN / Wu)
# ═════════════════════════════════════════════════════════════════════════════
def case_path(d, pid):
    for p in (os.path.join(d, "cases", f"{pid}.npz"), os.path.join(d, f"{pid}.npz")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no npz for {pid} under {d}")


def load_cohort():
    sys.path.insert(0, os.getcwd())
    try:
        import ab_config as C
        from ab_common import build_split, load_labels
        from mmtseg_multitask_heads import usable_tasks
    except ImportError as e:
        raise SystemExit(f"  STOP: {e}. Run next to ab_config.py / ab_common.py / "
                         f"mmtseg_multitask_heads.py (as run_pooled_locked_full.py does).")
    ids_e = build_split()["cls_ids"]
    lab_e = (load_labels()[lambda d: d.patient_id.isin(ids_e)]
             .set_index("patient_id").loc[ids_e])
    with open(args.utsw_split) as f:
        ids_u = json.load(f)["cls_ids"]
    lab_u = (pd.read_csv(os.path.join(args.utsw_dir, "labels.csv"), dtype={"patient_id": str})
             .set_index("patient_id").loc[ids_u])
    tasks_all = usable_tasks(lab_e.reset_index())
    tasks = {t: tasks_all[t] for t in TASK_ORDER if t in tasks_all}
    y = {t: pd.concat([lab_e[c["col"]], lab_u[c["col"]]]).values.astype(int)
         for t, c in tasks.items()}
    egd_dir = args.egd_dir or C.DATA_DIR
    ids = list(ids_e) + list(ids_u)
    paths = [case_path(egd_dir, p) for p in ids_e] + [case_path(args.utsw_dir, p) for p in ids_u]
    with open(args.lock_json) as f:
        lock_ids = set(json.load(f))
    return {"ids": ids, "paths": paths, "y": y,
            "task_cols": {t: tasks[t]["col"] for t in tasks},
            "site": np.array([0] * len(ids_e) + [1] * len(ids_u)), "lock_ids": lock_ids}


def split_val(ids, dev, site, y):
    """GMMAS split_val, verbatim logic and seed → the same validation patients as GMMAS
    and Wu et al. (15 % of dev, stratified by site × grade × IDH)."""
    if args.val_ids:
        with open(args.val_ids) as f:
            val_ids = set(json.load(f))
        missing = val_ids - {ids[i] for i in dev}
        if missing:
            raise SystemExit(f"  STOP: {len(missing)} --val-ids are not dev patients "
                             f"(e.g. {sorted(missing)[:3]}) — wrong file?")
        return val_ids
    rng = np.random.default_rng(args.seed)
    strata = {}
    for i in dev:
        key = (int(site[i]),) + tuple(int(y[t][i]) for t in ("grade", "idh") if t in y)
        strata.setdefault(key, []).append(i)
    val_ids = set()
    for key, members in sorted(strata.items()):
        k = int(round(len(members) * args.val_frac))
        val_ids |= {ids[i] for i in rng.choice(members, k, replace=False)} if k else set()
    return val_ids


def make_synthetic(root, n=60, V=SYNTH_V, ext=False):
    """Self-test cohort: tumour brightness / size per sequence carry the labels."""
    os.makedirs(os.path.join(root, "cases"), exist_ok=True)
    rng = np.random.default_rng(1 if ext else 0)
    zz, yy, xx = np.mgrid[:V, :V, :V]
    brain = ((zz - V / 2) / (V * .42)) ** 2 + ((yy - V / 2) / (V * .45)) ** 2 + \
            ((xx - V / 2) / (V * .4)) ** 2 < 1
    ids, ys = [], {t: [] for t in TASK_ORDER}
    for i in range(n):
        idh, grade = int(rng.random() < .4), int(rng.random() < .5)
        codel = int(idh and rng.random() < .5) if rng.random() < .7 else -1
        c = rng.integers(V // 3, 2 * V // 3, 3)
        r = 3 + 3 * grade
        tum = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < r * r
        x = rng.normal(0, .3, (4, V, V, V)).astype(np.float32)
        for m in range(4):
            x[m] += tum * (1.0 + 0.8 * idh * (m == 0) + 0.8 * grade * (m == 1)
                           + 0.5 * max(codel, 0) * (m == 2))
        x *= brain
        seg = tum.astype(np.uint8)
        pid = f"{'X' if ext else 'S'}{i:03d}"
        np.savez_compressed(os.path.join(root, "cases", f"{pid}.npz"), x=x, seg=seg)
        ids.append(pid)
        ys["idh"].append(idh if rng.random() < .9 else -1)
        ys["grade"].append(grade)
        ys["codel"].append(codel)
    lab = pd.DataFrame({"patient_id": ids, **ys})
    if ext:
        lab["wt_kept_frac"] = np.where(np.arange(n) % 5 == 0, 0.8, 1.0)
        lab["brats21_id"] = [f"B{i}" if i % 3 == 0 else "" for i in range(n)]
    lab.to_csv(os.path.join(root, "labels.csv"), index=False)
    return {"ids": ids, "paths": [os.path.join(root, "cases", f"{p}.npz") for p in ids],
            "y": {t: np.array(v) for t, v in ys.items()},
            "task_cols": {t: t for t in TASK_ORDER},
            "site": np.array([i % 2 for i in range(n)]), "lock_ids": set(ids[-14:])}


# ═════════════════════════════════════════════════════════════════════════════
# B. VOLUMES — whole scans, four sequences (their input) + whole-tumour mask
# ═════════════════════════════════════════════════════════════════════════════
def read_case(path):
    with np.load(path) as z:
        x = z["x"].astype(np.float16)
        seg = (z["seg"] > 0).astype(np.uint8) if "seg" in z.files else \
            np.zeros(x.shape[1:], np.uint8)
    return x, seg


class VolCache:
    """All volumes in RAM (float16) or read on demand (lazy)."""

    def __init__(self, paths, name):
        self.paths = list(paths)
        x0, _ = read_case(self.paths[0])
        self.shape = x0.shape
        need = len(self.paths) * (x0.nbytes + x0[0].size) / 1024 ** 3
        avail = mem_available_gb()
        mode = args.cache
        if mode == "auto":
            mode = "ram" if (not is_wsl() and avail == avail and need < 0.5 * avail) else "lazy"
        self.mode = mode
        log(f"   {name}: {len(self.paths)} volumes {tuple(self.shape)}, ≈ {need:.1f} GB as "
            f"float16; available {avail:.1f} GB → {mode}")
        self.items = None
        if mode == "ram":
            self.items = [None] * len(self.paths)
            t0 = time.time()
            with ThreadPoolExecutor(max(1, args.workers)) as ex:
                for i, it in enumerate(ex.map(read_case, self.paths)):
                    self.items[i] = it
                    if (i + 1) % 100 == 0:
                        log(f"   {name}: {i + 1}/{len(self.paths)} loaded")
            log(f"   {name}: loaded in {time.time() - t0:.0f} s")
        self.nvox = None

    def get(self, i):
        return self.items[i] if self.items is not None else read_case(self.paths[i])

    def tumour_voxels(self, idx):
        """reference whole-tumour size per patient (for Dice eligibility / QC)"""
        if self.nvox is None:
            self.nvox = {}
        out = []
        for i in idx:
            if i not in self.nvox:
                self.nvox[i] = int(self.get(i)[1].sum())
            out.append(self.nvox[i])
        return np.array(out)


# ═════════════════════════════════════════════════════════════════════════════
# C. NETWORK — PSNET_3D (custom_definitions.py) on PrognosAIs 0.2.7 U-Net blocks
# ═════════════════════════════════════════════════════════════════════════════
def same_pad(n, k, s):
    """TF/Keras padding='same': (before, after) for one dimension."""
    out = -(-n // s)
    total = max((out - 1) * s + k - n, 0)
    return total // 2, total - total // 2


class ConvSame(nn.Module):
    """Keras Conv3D(padding='same', activation='relu', use_bias=True)."""

    def __init__(self, cin, cout, k, stride=1, act=True, l2=False):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, k, stride=stride, padding=0, bias=True)
        self.k, self.s, self.act, self.l2 = k, stride, act, l2

    def forward(self, x):
        pads = []
        for n in reversed(x.shape[2:]):                 # F.pad lists the last dim first
            pads += list(same_pad(int(n), self.k, self.s))
        if any(pads):
            x = F.pad(x, pads)
        x = self.conv(x)
        return F.relu(x) if self.act else x


def bn(c):
    return nn.BatchNorm3d(c, eps=1e-3, momentum=0.01)   # Keras momentum 0.99, eps 1e-3


def pad_odd(x):
    """UNet.get_padding_block: odd sizes padded by one voxel at the start."""
    pads = []
    for n in reversed(x.shape[2:]):
        pads += [1 if int(n) % 2 else 0, 0]
    return F.pad(x, pads) if any(pads) else x


def crop_to(up, skip):
    """UNet.get_cropping_block: remove the surplus at the start."""
    sl = [slice(None), slice(None)]
    for a, b in zip(up.shape[2:], skip.shape[2:]):
        sl.append(slice(int(a) - int(b), None))
    return up[tuple(sl)]


class PSNet(nn.Module):
    def __init__(self, in_ch=4, n_filters=32, depth=5, dropout=0.25, dense=512,
                 n_cls=None):
        super().__init__()
        n_cls = n_cls or {"idh": 2, "codel": 2, "grade": 2}
        Nf = [n_filters * 2 ** i for i in range(depth)]
        self.depth = depth
        self.drop = nn.Dropout(dropout)
        # encoder
        self.enc = nn.ModuleList()
        self.enc_bn = nn.ModuleList()
        cin = in_ch
        for i in range(depth - 1):
            if i == 0:
                blk = nn.ModuleList([ConvSame(cin, Nf[0], 3, l2=True)])
            else:
                blk = nn.ModuleList([ConvSame(cin, Nf[i], 3, l2=True),
                                     ConvSame(Nf[i], Nf[i], 3, l2=True)])
            self.enc.append(blk)
            self.enc_bn.append(bn(Nf[i]))
            cin = Nf[i]
        self.stride_conv = ConvSame(Nf[0], Nf[0], 9, stride=3)       # no L2 (not a block)
        self.bott = nn.ModuleList([ConvSame(Nf[-2], Nf[-1], 3, l2=True),
                                   ConvSame(Nf[-1], Nf[-1], 3, l2=True)])
        self.bott_bn = bn(Nf[-1])
        # decoder (levels depth-2 … 0)
        self.up = nn.ModuleDict()
        self.dec = nn.ModuleDict()
        self.dec_bn = nn.ModuleDict()
        cin = Nf[-1]
        for i in range(depth - 2, -1, -1):
            if i == 0:
                self.up[str(i)] = nn.ConvTranspose3d(cin, Nf[0], 9, stride=3, padding=3)
            else:
                self.up[str(i)] = ConvSame(cin, Nf[i], 2, l2=True)    # after ×2 up-sampling
            self.dec[str(i)] = nn.ModuleList([ConvSame(2 * Nf[i], Nf[i], 3, l2=True),
                                              ConvSame(Nf[i], Nf[i], 3, l2=True)])
            self.dec_bn[str(i)] = bn(Nf[i])
            cin = Nf[i]
        self.seg_out = nn.Conv3d(Nf[0], 2, 1)
        n_feat = sum(Nf[:-1]) + Nf[-1] + sum(Nf[:-1])
        self.n_feat = n_feat
        self.heads = nn.ModuleDict({t: nn.Sequential(nn.Linear(n_feat, dense), nn.ReLU(),
                                                     nn.Linear(dense, k))
                                    for t, k in n_cls.items()})
        for m in self.modules():                  # Keras defaults: Glorot uniform, zero bias
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def gmp(h):
        return torch.amax(h, dim=(2, 3, 4))

    def forward(self, x):
        gaps, skips = [], []
        h = x
        for i in range(self.depth - 1):
            for c in self.enc[i]:
                h = c(h)
            h = self.drop(h)
            gaps.append(self.gmp(h))                  # gap_after_dropout: True
            skips.append(h)
            if i == 0:
                h = self.stride_conv(h)
            else:
                h = F.max_pool3d(pad_odd(h), 2)
            h = self.enc_bn[i](h)
        for c in self.bott:
            h = c(h)
        h = self.drop(h)
        gaps.append(self.gmp(h))
        h = self.bott_bn(h)
        for i in range(self.depth - 2, -1, -1):
            if i == 0:
                h = F.relu(self.up[str(i)](h))
            else:
                h = self.up[str(i)](F.interpolate(h, scale_factor=2, mode="nearest"))
            h = crop_to(h, skips[i])
            h = torch.cat([skips[i], h], 1)
            for c in self.dec[str(i)]:
                h = c(h)
            h = self.drop(h)
            gaps.append(self.gmp(h))                  # upsample_features: True
            h = self.dec_bn[str(i)](h)
        seg_logits = self.seg_out(h)
        f = self.drop(torch.cat(gaps, 1))
        return {t: hd(f) for t, hd in self.heads.items()}, seg_logits

    def l2_term(self):
        """Keras l2(1e-5) on the kernels of the conv blocks and up-sampling convs."""
        s = 0.0
        for m in self.modules():
            if isinstance(m, ConvSame) and m.l2:
                s = s + (m.conv.weight.float() ** 2).sum()
        return s


# ═════════════════════════════════════════════════════════════════════════════
# D. AUGMENTATION ON THE GPU — PrognosAIs Augmentor order: brightness, contrast,
#    crop (+ zero refill), rotation about each axis; same geometry for the mask
# ═════════════════════════════════════════════════════════════════════════════
class VDVAug:
    def __init__(self, shape):
        self.p = args.aug_p
        self.cmin, self.cmax = (float(v) for v in args.contrast.split(","))
        D, H, W = shape
        g = [torch.arange(n, dtype=torch.float32, device=DEV) - (n - 1) / 2 for n in (D, H, W)]
        self.base = torch.stack(torch.meshgrid(*g, indexing="ij"))            # (3,D,H,W)
        self.half = torch.tensor([(n - 1) / 2 for n in (D, H, W)], device=DEV).view(3, 1, 1, 1)

    def _rotate(self, x, m, axis, deg):
        """scipy.ndimage.rotate(reshape=False) in the plane of the two other axes;
        images trilinear, mask nearest; constant 0 outside."""
        a = -math.radians(deg)                     # sign of scipy.ndimage.rotate
        i, j = [k for k in range(3) if k != axis]
        R = torch.eye(3, device=DEV)
        R[i, i], R[i, j], R[j, i], R[j, j] = math.cos(a), -math.sin(a), math.sin(a), math.cos(a)
        c = (R @ self.base.reshape(3, -1)).reshape(self.base.shape)
        grid = (c / self.half).flip(0).permute(1, 2, 3, 0).unsqueeze(0)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        m = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=True)
        return x, m

    def __call__(self, xb, mb, rng):
        """xb (B,C,D,H,W) float32, mb (B,1,D,H,W) float32 — augmented in place per sample."""
        for b in range(xb.shape[0]):
            x, m = xb[b:b + 1], mb[b:b + 1]
            if rng.uniform() < self.p:                                     # brightness
                x = x + rng.uniform(-args.brightness, args.brightness)
            if rng.uniform() < self.p:                                     # contrast
                f = rng.uniform(self.cmin, self.cmax)
                mu = x.mean(dim=(2, 3, 4), keepdim=True)
                x = (x - mu) * f + mu
            if rng.uniform() < self.p and args.crop_max > 0:               # crop + zero refill
                sl_src, sl_dst = [], []
                for n in x.shape[2:]:
                    c = int(rng.integers(0, args.crop_max + 1))
                    s0 = int(rng.integers(0, c + 1))
                    before = int(math.ceil(c / 2))                         # pad_to_original_size
                    sl_src.append(slice(s0, s0 + int(n) - c))
                    sl_dst.append(slice(before, before + int(n) - c))
                xn, mn = torch.zeros_like(x), torch.zeros_like(m)
                xn[(slice(None), slice(None)) + tuple(sl_dst)] = \
                    x[(slice(None), slice(None)) + tuple(sl_src)]
                mn[(slice(None), slice(None)) + tuple(sl_dst)] = \
                    m[(slice(None), slice(None)) + tuple(sl_src)]
                x, m = xn, mn
            for axis in range(3):                                          # rotation
                if rng.uniform() < self.p:
                    x, m = self._rotate(x, m, axis, rng.uniform(-args.rot_deg, args.rot_deg))
            xb[b:b + 1], mb[b:b + 1] = x, m
        return xb, mb


# ═════════════════════════════════════════════════════════════════════════════
# E. METRICS (same as wu_reimpl.py)
# ═════════════════════════════════════════════════════════════════════════════
def _ranks(P):
    from scipy.stats import rankdata
    # float64: recent SciPy returns float32 ranks for float32 input; AUCs of two models
    # computed in different precisions would then differ by ~1e-8 when they are equal,
    # which moves exact ties in the paired bootstrap p-values
    return rankdata(np.asarray(P, dtype=np.float64), axis=-1)


def auc_rows(y, P):
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.full(np.atleast_2d(P).shape[0], np.nan)
    R = _ranks(np.atleast_2d(P))
    return (R[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, p):
    return float(auc_rows(y, np.asarray(p)[None])[0])


def boot_auc(y, p, n_boot, seed, stratified=False):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    idx = []
    for _ in range(n_boot):
        if stratified:
            i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) < 2:
                continue
        idx.append(i)
    if not idx:
        return float("nan"), float("nan")
    I = np.stack(idx)
    Y = y[I].astype(bool)
    R = _ranks(p[I])
    n1 = Y.sum(1)
    n0 = Y.shape[1] - n1
    bs = ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def youden(y, p):
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 0, 1))


def thr_metrics(y, p, thr):
    pr = (p >= thr).astype(int)
    tp, tn = int(((pr == 1) & (y == 1)).sum()), int(((pr == 0) & (y == 0)).sum())
    fp, fn = int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ppv, npv = tp / max(tp + fp, 1), tn / max(tn + fn, 1)
    return {"acc": (tp + tn) / max(len(y), 1), "bacc": (sens + spec) / 2, "sens": sens,
            "spec": spec, "ppv": ppv, "npv": npv, "f1": 2 * ppv * sens / max(ppv + sens, 1e-12)}


def has_input(arm, combo):
    return any(combo[c] == "1" for c in ARMS[arm]["ch"])


def aggregate(aucs, arm=None):
    def m(keys):
        v = [aucs[k] for k in keys if k in aucs and np.isfinite(aucs[k])]
        return float(np.mean(v)) if len(v) == len(keys) else float("nan")
    out = {"all4": aucs.get("1111", np.nan), "drop_one_mean": m(DROP_ONE),
           "mean15": m(COMBO_KEYS), "with_t1ce_mean": m(WITH_T1CE),
           "without_t1ce_mean": m(WITHOUT_T1CE)}
    if arm is not None:
        keys = [k for k in COMBO_KEYS if has_input(arm, k)]
        out["mean_with_input"] = m(keys)
        out["n_no_input"] = len(COMBO_KEYS) - len(keys)
    return out


def paired_contrast(y, PA, PB, n_boot, seed, combos=None):
    """ΔAUC = A − B per subset and the aggregates; class-stratified paired bootstrap.
    PA, PB: (k, n) in `combos` order (default the 15 COMBO_KEYS)."""
    combos = combos or COMBO_KEYS
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    groups = {"ALL4": ["1111"], "Mean15": COMBO_KEYS, "with_T1ce(8)": WITH_T1CE,
              "without_T1ce(7)": WITHOUT_T1CE, "drop_one(4)": DROP_ONE}
    gi = {g: [combos.index(k) for k in ks] for g, ks in groups.items()
          if all(k in combos for k in ks)}

    def stats(ii):
        a, b = auc_rows(y[ii], PA[:, ii]), auc_rows(y[ii], PB[:, ii])
        d = a - b
        return a, b, d, {g: float(np.mean(d[ix])) for g, ix in gi.items()}

    a0, b0, d0, g0 = stats(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    D, G = [], {g: [] for g in gi}
    for _ in range(n_boot):
        ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        _, _, d, g = stats(ii)
        D.append(d)
        for k in gi:
            G[k].append(g[k])
    D = np.array(D)

    def row(obs, dist, a=np.nan, b=np.nan):
        dist = np.asarray(dist)
        p_one = (1 + np.sum(dist <= 0)) / (1 + len(dist))
        p_two = min(1.0, 2 * min((1 + np.sum(dist <= 0)), (1 + np.sum(dist >= 0)))
                    / (1 + len(dist)))
        return {"auc_a": a, "auc_b": b, "delta": float(obs),
                "lo": float(np.percentile(dist, 2.5)), "hi": float(np.percentile(dist, 97.5)),
                "p_one_sided_a_gt_b": float(p_one), "p_two_sided": float(p_two)}

    rows = []
    for k, c in enumerate(combos):
        rows.append({"subset": c, "mods": MODS_LABEL.get(c, c),
                     **row(d0[k], D[:, k], float(a0[k]), float(b0[k]))})
    for g, ix in gi.items():
        if len(ix) > 1:
            rows.append({"subset": g, "mods": g,
                         **row(g0[g], G[g], float(np.mean(a0[ix])), float(np.mean(b0[ix])))})
    for r in rows:
        if r["subset"] == "1111":
            rows.append({**r, "subset": "ALL4", "mods": "ALL4"})
            break
    return rows


def dice_np(pred, ref):
    s = pred.sum() + ref.sum()
    return float(2 * (pred & ref).sum() / s) if s else float("nan")


# ═════════════════════════════════════════════════════════════════════════════
# F. PREDICTION — whole volume, absent sequences zero-filled
# ═════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict(model, cache, idx, arm, combos=COMBO_KEYS, with_dice=False):
    model.eval()
    ch = ARMS[arm]["ch"]
    pats = {}
    for c in combos:
        pats.setdefault(tuple(int(c[k]) for k in ch), []).append(c)
    res = {c: {t: np.zeros(len(idx), np.float32) for t in TASK_ORDER} for c in combos}
    dice = {c: np.full(len(idx), np.nan, np.float32) for c in combos}
    idx = list(idx)
    bs = max(1, args.eval_batch)
    pool = ThreadPoolExecutor(1)
    fut = pool.submit(lambda s: [cache.get(i) for i in s], idx[:bs]) if idx else None
    for b0 in range(0, len(idx), bs):
        items = fut.result()
        if b0 + bs < len(idx):
            fut = pool.submit(lambda s: [cache.get(i) for i in s], idx[b0 + bs:b0 + 2 * bs])
        xt = torch.from_numpy(np.stack([it[0][ch] for it in items])).to(DEV).float()
        refs = [it[1].astype(bool) for it in items]
        for pat, cs in pats.items():
            mask = torch.tensor(pat, dtype=xt.dtype, device=DEV).view(1, -1, 1, 1, 1)
            with autocast():
                out, seg = model(xt * mask)
            pr = {t: F.softmax(out[t].float(), 1)[:, 1].cpu().numpy() for t in TASK_ORDER}
            if with_dice:
                pm = (seg.float().argmax(1) == 1).cpu().numpy()
            for c in cs:
                for t in TASK_ORDER:
                    res[c][t][b0:b0 + len(items)] = pr[t]
                if with_dice:
                    for j, r in enumerate(refs):
                        if r.sum() >= REF_MIN_VOX:
                            dice[c][b0 + j] = dice_np(pm[j], r)
    pool.shutdown()
    return (res, dice) if with_dice else res


# ═════════════════════════════════════════════════════════════════════════════
# G. TRAINING
# ═════════════════════════════════════════════════════════════════════════════
class Ctx:
    """shared state of a run"""


def class_weights(y):
    """PrognosAIs LabelParser.get_class_weights: N / (n_classes · count) on labelled."""
    v = y[y >= 0]
    cls, cnt = np.unique(v, return_counts=True)
    w = np.ones(2, np.float32)
    for c, n in zip(cls, cnt):
        w[int(c)] = len(v) / (n * len(cls))
    return w


def loss_weights(ctx):
    if args.loss_weights == "paper":
        return {t: PAPER_LOSS_W[t] for t in ctx.tasks}
    if args.loss_weights == "none":
        return {t: 1.0 for t in ctx.tasks}
    n = len(ctx.train_idx)
    return {t: n / max(int((ctx.y[t][ctx.train_idx] >= 0).sum()), 1) for t in ctx.tasks}


def arm_config(ctx, arm):
    return {"version": "1", "arm": arm, "ch": ARMS[arm]["ch"], "md": ARMS[arm]["md"],
            "filters": args.filters, "dense": args.dense_units, "dropout": args.dropout,
            "l2": args.l2, "lr": args.lr, "wd": args.weight_decay, "max_epochs": args.max_epochs,
            "eff_batch": args.eff_batch, "micro_batch": args.micro_batch,
            "aug_factor": args.aug_factor, "loss_weights": args.loss_weights,
            "class_weights": not args.no_class_weights, "es": [args.es_patience,
                                                               args.es_min_delta],
            "plateau": [args.lr_patience, args.lr_factor, args.min_lr],
            "aug": [args.no_aug, args.aug_p, args.brightness, args.contrast, args.crop_max,
                    args.rot_deg], "md_p": args.md_p, "seed": args.seed,
            "train_sha": ctx.train_sha, "val_sha": ctx.val_sha, "lock_sha": ctx.lock_sha,
            "tasks": ctx.task_cols, "shape": list(ctx.cache.shape)}


def guard_config(adir, cfg):
    p = os.path.join(adir, "run_config.json")
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)
        diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
        if diff:
            raise SystemExit(
                f"  STOP: {adir} was trained with other settings ({', '.join(diff)}).\n"
                f"  Resuming would mix two runs. Use a new --out, or the original settings.")
    else:
        write_json(p, cfg)


def val_every(arm):
    return args.val_every if args.val_every > 0 else (5 if ARMS[arm]["md"] else 1)


def val_criterion(model, ctx, arm):
    combos = COMBO_KEYS if ARMS[arm]["md"] else ["1111"]
    pr = predict(model, ctx.cache, ctx.val_idx, arm, combos)
    per = {}
    for t in ctx.tasks:
        yv = ctx.y[t][ctx.val_idx]
        m = yv >= 0
        if m.sum() >= 5 and len(np.unique(yv[m])) == 2:
            per[t] = float(np.mean([auc(yv[m], pr[c][t][m]) for c in combos]))
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


class AverageEarlyStopping:
    """custom_definitions.AverageEarlyStopping on the training loss: from epoch index 6
    on, compare the mean of the kept history (one value popped per epoch) with the best;
    improvement needs current < best − min_delta; stop after `patience` misses and
    restore the weights saved at the best epoch."""

    def __init__(self, patience, min_delta):
        self.patience, self.min_delta = patience, abs(min_delta)
        self.hist, self.best, self.wait, self.stopped = [], float("inf"), 0, False

    def update(self, epoch, value):
        """returns 'best', 'stop' or None"""
        self.hist.append(float(value))
        if epoch > 5:
            if len(self.hist) > 5:
                self.hist.pop(0)
            cur = float(np.mean(self.hist))
            if cur + self.min_delta < self.best:
                self.best, self.wait = cur, 0
                return "best"
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
                return "stop"
        return None

    def state(self):
        return {"hist": self.hist, "best": self.best, "wait": self.wait, "stopped": self.stopped}

    def load(self, s):
        self.hist, self.best, self.wait, self.stopped = (list(s["hist"]), s["best"], s["wait"],
                                                         s["stopped"])


class Plateau:
    """Keras ReduceLROnPlateau(monitor='loss', factor, patience, min_lr, min_delta 1e-4)."""

    def __init__(self, factor, patience, min_lr, min_delta=1e-4):
        self.f, self.p, self.min_lr, self.d = factor, patience, min_lr, min_delta
        self.best, self.wait = float("inf"), 0

    def update(self, value, opt):
        if value < self.best - self.d:
            self.best, self.wait = value, 0
            return False
        self.wait += 1
        if self.wait >= self.p:
            self.wait = 0
            changed = False
            for g in opt.param_groups:
                if g["lr"] > self.min_lr:
                    g["lr"] = max(g["lr"] * self.f, self.min_lr)
                    changed = True
            return changed
        return False


def train_arm(ctx, arm):
    adir = os.path.join(args.out, arm)
    os.makedirs(adir, exist_ok=True)
    guard_config(adir, arm_config(ctx, arm))
    p_final, p_last, p_bv, p_esb = (os.path.join(adir, f) for f in
                                    ("final.pt", "last.pt", "bestval.pt", "es_best.pt"))
    if os.path.exists(p_final):
        log(f"[train] {arm}: finished earlier ({p_final}) — skipped")
        return True
    cfg = ARMS[arm]
    k_arm = list(ARMS).index(arm)
    seed_all(args.seed + 100 * k_arm)
    model = PSNet(len(cfg["ch"]), args.filters, 5, args.dropout, args.dense_units).to(DEV)
    # AdamW (TF-Addons): Adam on the gradient + decoupled decay wd·w per step
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7)
    scaler = make_scaler()
    aug = VDVAug(ctx.cache.shape[1:])
    rng = np.random.default_rng(args.seed + 100 * k_arm)
    es = AverageEarlyStopping(args.es_patience, args.es_min_delta)
    plat = Plateau(args.lr_factor, args.lr_patience, args.min_lr)
    start, ma, best_ma, best_ep, hist = 0, None, -np.inf, 0, []
    if os.path.exists(p_last):
        ck = load_pt(p_last)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if DEV.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        es.load(ck["es"])
        plat.best, plat.wait = ck["plateau"]
        start, ma, best_ma, best_ep, hist = (ck["epoch"], ck["ma"], ck["best_ma"],
                                             ck["best_epoch"], ck["history"])
        log(f"[train] {arm}: resumed at epoch {start}/{args.max_epochs}")
        if es.stopped:
            start = args.max_epochs                        # stopped before the save of final
    lw = loss_weights(ctx)
    cw = {t: torch.tensor(class_weights(ctx.y[t][ctx.train_idx]) if not args.no_class_weights
                          else np.ones(2, np.float32), device=DEV) for t in ctx.tasks}
    yt = {t: torch.tensor(ctx.y[t], dtype=torch.long) for t in ctx.tasks}
    every = val_every(arm)
    alpha = args.ma_alpha ** every
    tr = np.array(ctx.train_idx)
    pats = [p for p in itertools.product((0, 1), repeat=len(cfg["ch"])) if any(p)]
    log(f"[train] {arm}: {cfg['desc']}; {len(tr)} training patients × augmentation factor "
        f"{args.aug_factor}; effective batch {args.eff_batch} (micro-batch {args.micro_batch}); "
        f"loss weights {', '.join('%s %.2f' % kv for kv in lw.items())}; class weights "
        f"{', '.join('%s %s' % (t, np.round(cw[t].cpu().numpy(), 2).tolist()) for t in cw)}")
    pool = ThreadPoolExecutor(1)

    def load_mb(sel):
        items = [ctx.cache.get(i) for i in sel]
        return (np.stack([it[0][cfg["ch"]] for it in items]),
                np.stack([it[1] for it in items])[:, None])

    for ep in range(start, args.max_epochs):
        model.train()
        t_ep = time.time()
        order = rng.permutation(np.repeat(tr, args.aug_factor))     # repeat(2) + full shuffle
        steps = [order[s:s + args.eff_batch] for s in range(0, len(order), args.eff_batch)]
        mbs = [(si, sb[j:j + args.micro_batch]) for si, sb in enumerate(steps)
               for j in range(0, len(sb), args.micro_batch)]
        fut = pool.submit(load_mb, mbs[0][1])
        step_losses, parts = [], {k: [] for k in list(ctx.tasks) + ["dice", "l2"]}
        cur_step, acc = -1, 0.0
        for k, (si, sel) in enumerate(mbs):
            xb, mb = fut.result()
            if k + 1 < len(mbs):
                fut = pool.submit(load_mb, mbs[k + 1][1])
            if si != cur_step:                                     # new effective batch
                cur_step, acc = si, 0.0
                opt.zero_grad(set_to_none=True)
            n_eff = len(steps[si])
            x = torch.from_numpy(xb).to(DEV).float()
            m = torch.from_numpy(mb).to(DEV).float()
            if not args.no_aug:
                x, m = aug(x, m, rng)
            if cfg["md"]:
                pm = np.ones((len(x), len(cfg["ch"])), np.float32)
                for b in range(len(x)):
                    if rng.uniform() < args.md_p:
                        pm[b] = pats[int(rng.integers(len(pats)))]
                x = x * torch.from_numpy(pm).to(DEV).view(len(x), -1, 1, 1, 1)
            with autocast():
                out, seg = model(x)
            # foreground Dice loss per sample, 0 when no tumour [C DICE_loss]
            pfg = F.softmax(seg.float(), 1)[:, 1].clamp(0, 1)
            yfg = (m[:, 0] > 0.5).float()
            num = (pfg * yfg).sum((1, 2, 3))
            den = (pfg + yfg).sum((1, 2, 3))
            dl = (1 - 2 * torch.where(den > 0, num / den.clamp_min(1e-12),
                                      torch.zeros_like(num))) * yfg.amax((1, 2, 3))
            loss = dl.sum() / n_eff
            parts["dice"].append(float(dl.sum().detach()) / n_eff)
            for t in ctx.tasks:                                    # masked weighted CE [C]
                yb = yt[t][torch.as_tensor(sel)].to(DEV)
                lab = yb >= 0
                ce = F.cross_entropy(out[t].float(), yb.clamp_min(0), reduction="none")
                ce = ce * cw[t][yb.clamp_min(0)] * lab.float()
                lt = lw[t] * ce.sum() / n_eff
                loss = loss + lt
                parts[t].append(float(lt.detach()))
            if k == 0 or mbs[k - 1][0] != si:                      # L2 once per step
                l2 = args.l2 * model.l2_term()
                loss = loss + l2
                parts["l2"].append(float(l2.detach()))
            scaler.scale(loss).backward()
            acc += float(loss.detach())
            last_of_step = k + 1 == len(mbs) or mbs[k + 1][0] != si
            if last_of_step:
                s0 = scaler.get_scale() if AMP else 1.0
                scaler.step(opt)
                scaler.update()
                if not AMP or scaler.get_scale() >= s0:            # step not skipped
                    with torch.no_grad():
                        for p in model.parameters():
                            p.mul_(1 - args.weight_decay)
                step_losses.append(acc)
        ep_loss = float(np.mean(step_losses))
        rec = {"epoch": ep + 1, "loss": ep_loss, "lr": opt.param_groups[0]["lr"],
               **{f"loss_{k}": float(np.sum(v) / max(len(step_losses), 1))
                  for k, v in parts.items()}, "sec": time.time() - t_ep}
        if not np.isfinite(ep_loss):
            log(f"[warn] {arm} epoch {ep + 1}: non-finite training loss")
        # their callbacks, in Keras order: early stopping, then LR on plateau
        ev = es.update(ep, ep_loss)
        if ev == "best":
            save_pt(p_esb, model=model.state_dict(), epoch=ep + 1)
            rec["es_best"] = 1
        if plat.update(ep_loss, opt):
            rec["lr_reduced"] = 1
        # sensitivity checkpoint: best internal validation (moving average)
        if (ep + 1) % every == 0 or ev == "stop" or ep + 1 == args.max_epochs:
            crit, per = val_criterion(model, ctx, arm)
            model.train()
            if np.isfinite(crit):
                ma = crit if ma is None else alpha * ma + (1 - alpha) * crit
                rec.update({"val_crit": crit, "val_ma": ma,
                            **{f"val_{t}": v for t, v in per.items()}})
                if ma > best_ma:
                    best_ma, best_ep = ma, ep + 1
                    save_pt(p_bv, model=model.state_dict(), epoch=ep + 1, ma=ma, crit=crit)
                    rec["bestval"] = 1
        hist.append(rec)
        save_pt(p_last, model=model.state_dict(), opt=opt.state_dict(),
                scaler=scaler.state_dict(), np_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if DEV.type == "cuda" else None,
                es=es.state(), plateau=(plat.best, plat.wait), epoch=ep + 1, ma=ma,
                best_ma=best_ma, best_epoch=best_ep, history=hist)
        pd.DataFrame(hist).to_csv(os.path.join(adir, "history.csv"), index=False)
        if (ep + 1) % 5 == 0 or ep == start or ev or rec.get("lr_reduced"):
            vt = " ".join("%s %.3f" % (t, rec["val_" + t]) for t in ctx.tasks
                          if "val_" + t in rec)
            pt = " ".join("%s %.3f" % (t, rec["loss_" + t]) for t in list(ctx.tasks) + ["dice"])
            log(f"[train] {arm} ep {ep + 1:>3}/{args.max_epochs}  loss {ep_loss:.4f} ({pt})  "
                f"lr {rec['lr']:.1e}  {rec['sec']:.0f} s  val[{vt}]"
                + ("  ES-best" if ev == "best" else "") + ("  LR↓" if rec.get("lr_reduced")
                                                           else ""))
        SESSION["epochs"] += 1
        if ev == "stop":
            log(f"[train] {arm}: AverageEarlyStopping at epoch {ep + 1} — restoring the weights "
                f"of its best epoch")
            break
        if session_over() and ep + 1 < args.max_epochs:
            log(f"[train] {arm}: session limit after epoch {ep + 1} — saved {p_last}. Attach this "
                f"output and rerun the same command with --resume-from.")
            pool.shutdown()
            return False
    pool.shutdown()
    if es.stopped and os.path.exists(p_esb):                     # restore_best_weights
        esb = load_pt(p_esb)
        save_pt(p_final, model=esb["model"], epoch=int(esb["epoch"]), rule="early-stop restore")
    else:
        save_pt(p_final, model=model.state_dict(), epoch=len(hist), rule="last epoch")
    if not os.path.exists(p_bv):
        shutil.copy(p_final, p_bv)
    fin = load_pt(p_final)
    log(f"[train] {arm}: done — final weights from epoch {fin['epoch']} ({fin['rule']}); "
        f"best validation MA {best_ma:.4f} at epoch {best_ep}")
    return True


# ═════════════════════════════════════════════════════════════════════════════
# H. INTERNAL (LOCK) EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
def arm_label(arm, ck):
    return f"vdv_{arm}" + dict(CKPTS)[ck]


def arm_of(label):
    return next(a for a in ARMS if label in (f"vdv_{a}", f"vdv_{a}_bestval"))


def load_model(arm, ck):
    p = os.path.join(args.out, arm, f"{ck}.pt")
    if not os.path.exists(p):
        return None, None
    pl = load_pt(p)
    # architecture from the arm's run_config.json (eval/external in a later session may be
    # started with other --filters / --dense-units; the trained model decides)
    f, d, dr = args.filters, args.dense_units, args.dropout
    rc = os.path.join(args.out, arm, "run_config.json")
    if os.path.exists(rc):
        with open(rc) as fh:
            c = json.load(fh)
        f, d, dr = c.get("filters", f), c.get("dense", d), c.get("dropout", dr)
        if (f, d) != (args.filters, args.dense_units):
            log(f"   {arm}: architecture from run_config.json (filters {f}, dense {d})")
    m = PSNet(len(ARMS[arm]["ch"]), f, 5, dr, d).to(DEV)
    m.load_state_dict(pl["model"])
    m.eval()
    return m, int(pl.get("epoch", -1))


def cls_rows(label, arm, set_name, ys, probs, thr, val_auc, keep=None, stratified=False):
    out = []
    for c in COMBO_KEYS:
        for t in ys:
            y = ys[t]
            m = (y >= 0) if keep is None else ((y >= 0) & keep)
            if m.sum() < 5 or len(np.unique(y[m])) < 2:
                continue
            pp = probs[c][t][m]
            lo, hi = boot_auc(y[m], pp, args.n_boot, args.seed, stratified)
            out.append({"arm": label, "set": set_name, "task": t, "combo": c,
                        "mods": MODS_LABEL[c], "input": "yes" if has_input(arm, c) else "none",
                        "n": int(m.sum()), "n_pos": int((y[m] == 1).sum()),
                        "thr": thr[t][c], "val_auc": val_auc[t][c], "auc": auc(y[m], pp),
                        "auc_lo": lo, "auc_hi": hi, **thr_metrics(y[m], pp, thr[t][c])})
    return out


def dice_rows(label, set_name, dice, keep=None, extra=None):
    out = []
    for c in COMBO_KEYS:
        d = dice[c] if keep is None else dice[c][keep]
        d = d[np.isfinite(d)]
        if len(d):
            out.append({"arm": label, "set": set_name, **(extra or {}), "combo": c,
                        "mods": MODS_LABEL[c], "n": len(d), "dice_mean": float(d.mean()),
                        "dice_median": float(np.median(d)), "dice_lt_0.5": int((d < 0.5).sum())})
    return out


def summary_table(res, dice_df=None, extra_cols=()):
    out = []
    for keys, r in res.groupby(["arm", "set", "task"] + list(extra_cols), sort=False):
        arm_l, st, t = keys[:3]
        r = r.set_index("combo")
        arm = arm_of(arm_l)
        ag = aggregate(r.auc.to_dict(), arm)
        a4 = r.loc["1111"] if "1111" in r.index else None
        rec = {"arm": arm_l, "set": st, "task": t}
        for k, v in zip(extra_cols, keys[3:]):
            rec[k] = v
        worst = r.auc.idxmin()
        rec.update({"n": int(a4.n) if a4 is not None else int(r.n.max()),
                    "n_pos": int(a4.n_pos) if a4 is not None else int(r.n_pos.max()),
                    "all4_auc": ag["all4"],
                    "all4_ci": f"[{a4.auc_lo:.3f}, {a4.auc_hi:.3f}]" if a4 is not None else "",
                    "drop_one_mean": ag["drop_one_mean"], "mean15": ag["mean15"],
                    "with_t1ce_mean": ag["with_t1ce_mean"],
                    "without_t1ce_mean": ag["without_t1ce_mean"],
                    "worst_subset": MODS_LABEL[worst], "worst_auc": float(r.auc.min()),
                    "all4_bacc": float(a4.bacc) if a4 is not None else np.nan})
        if dice_df is not None and len(dice_df):
            q = (dice_df.arm == arm_l) & (dice_df.set == st)
            for k, v in zip(extra_cols, keys[3:]):
                if k in dice_df.columns:
                    q &= dice_df[k] == v
            dd = dice_df[q].set_index("combo")
            if len(dd):
                rec["wt_dice_all4"] = float(dd.dice_mean.get("1111", np.nan))
                rec["wt_dice_mean15"] = float(dd.dice_mean.mean())
        out.append(rec)
    return pd.DataFrame(out)


def evaluate(ctx):
    rows, val_rows, drows, thr_all = [], [], [], {}
    p_thr = os.path.join(args.out, "thresholds.json")
    if os.path.exists(p_thr):
        with open(p_thr) as f:
            thr_all = json.load(f)
    lock_site = np.asarray(ctx.site)[ctx.lock_idx]
    groups = [("lock", None), ("lock_EGD", lock_site == 0), ("lock_UTSW", lock_site == 1)]
    ys_lock = {t: ctx.y[t][ctx.lock_idx] for t in ctx.tasks}
    for arm in ARM_LIST:
        if not os.path.exists(os.path.join(args.out, arm, "final.pt")):
            log(f"[eval] {arm}: training not finished — skipped (resume first)")
            continue
        if hours_left() < args.eval_min_h:
            log(f"[eval] {arm}: less than {args.eval_min_h} h left — stopped; rerun with "
                f"--stages eval --resume-from <this output>")
            break
        for ck, _ in CKPTS:
            model, ep = load_model(arm, ck)
            if model is None:
                continue
            label = arm_label(arm, ck)
            log(f"[eval] {label} (epoch {ep}): validation + lock, 15 subsets (+ WT Dice)")
            vp = predict(model, ctx.cache, ctx.val_idx, arm)
            lp, ld = predict(model, ctx.cache, ctx.lock_idx, arm, with_dice=True)
            thr, vauc = {}, {}
            for t in ctx.tasks:
                yv = ctx.y[t][ctx.val_idx]
                mv = yv >= 0
                ok = mv.sum() >= 5 and len(np.unique(yv[mv])) == 2
                thr[t] = {c: (youden(yv[mv], vp[c][t][mv]) if ok else 0.5) for c in COMBO_KEYS}
                vauc[t] = {c: (auc(yv[mv], vp[c][t][mv]) if ok else np.nan) for c in COMBO_KEYS}
                for c in COMBO_KEYS:
                    for j, i in enumerate(ctx.val_idx):
                        val_rows.append({"arm": label, "pid": ctx.ids[i], "combo": c, "task": t,
                                         "y": int(ctx.y[t][i]), "prob": float(vp[c][t][j])})
            thr_all[label] = {"arm": arm, "ckpt": ck, "epoch": ep, "thr": thr}
            for g, keep in groups:
                rows += cls_rows(label, arm, g, ys_lock, lp, thr, vauc, keep)
                drows += dice_rows(label, g, ld, keep)
            pd.DataFrame([{"pid": ctx.ids[i], "site": "EGD" if ctx.site[i] == 0 else "UTSW",
                           "combo": c, "mods": MODS_LABEL[c], "task": t,
                           "y": int(ctx.y[t][i]), "prob": float(lp[c][t][j])}
                          for c in COMBO_KEYS for t in ctx.tasks
                          for j, i in enumerate(ctx.lock_idx)]
                         ).to_csv(os.path.join(args.out, f"vdv_probs_{label}_lock.csv"),
                                  index=False)
            write_json(p_thr, thr_all)
            res, ddf = pd.DataFrame(rows), pd.DataFrame(drows)
            res.to_csv(os.path.join(args.out, "vdv_lock_all_subsets.csv"), index=False)
            ddf.to_csv(os.path.join(args.out, "vdv_lock_dice.csv"), index=False)
            summary_table(res, ddf).to_csv(os.path.join(args.out, "vdv_summary.csv"),
                                           index=False)
            pd.DataFrame(val_rows).to_csv(os.path.join(args.out, "vdv_val_probs.csv"),
                                          index=False)
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
    if rows:
        report_lock(pd.DataFrame(rows), pd.DataFrame(drows))


def report_lock(res, ddf):
    pd.set_option("display.width", 230)
    summ = summary_table(res, ddf)
    print("\n" + "=" * 112)
    print("  LOCK — van der Voort et al. PS-Net re-implementation (AUC; thresholds = validation "
          "Youden; WT Dice vs reference)")
    print("=" * 112)
    for st in ("lock", "lock_EGD", "lock_UTSW"):
        s = summ[summ.set == st]
        if s.empty:
            continue
        print(f"\n  {st}")
        cols = ["arm", "task", "n", "n_pos", "all4_auc", "all4_ci", "drop_one_mean", "mean15",
                "with_t1ce_mean", "without_t1ce_mean", "worst_subset", "worst_auc"]
        cols += [c for c in ("wt_dice_all4", "wt_dice_mean15") if c in s.columns]
        print(s[cols].round(3).to_string(index=False))
    print("\n  Published (their data, their preprocessing; context only):")
    for k, v in PUBLISHED.items():
        g = "n/a (3-class 0.81)" if v["grade"] is None else f"{v['grade']:.3f} (II/III vs IV)"
        print(f"    {k:<48} IDH {v['idh']:.3f}  1p/19q {v['codel']:.3f}  grade {g}")
    if args.ours_csv:
        side_by_side(res)


def side_by_side(res):
    if not os.path.exists(args.ours_csv):
        log(f"[eval] --ours-csv {args.ours_csv} not found — side-by-side skipped")
        return
    o = pd.read_csv(args.ours_csv, dtype={"combo": str})
    o["combo"] = o.combo.str.zfill(4)
    o = o[o.arm == "deep"][["task", "combo", "lock_auc"]].rename(columns={"lock_auc": "ours_deep"})
    g = res[res.set == "lock"].pivot_table(index=["task", "combo"], columns="arm",
                                           values="auc").reset_index()
    m = g.merge(o, on=["task", "combo"], how="left")
    m["mods"] = m.combo.map(MODS_LABEL)
    order = [arm_label(a, ck) for a in ARM_LIST for ck, _ in CKPTS]
    cols = [c for c in order if c in m.columns] + ["ours_deep"]
    agg = []
    for t, r in m.groupby("task", sort=False):
        r = r.set_index("combo")
        for name, keys in (("Mean15", COMBO_KEYS), ("with T1ce (8)", WITH_T1CE),
                           ("without T1ce (7)", WITHOUT_T1CE), ("drop-one (4)", DROP_ONE)):
            agg.append({"task": t, "combo": name, "mods": name,
                        **{c: float(r.loc[r.index.intersection(keys), c].mean()) for c in cols}})
    m = pd.concat([m, pd.DataFrame(agg)], ignore_index=True)[["task", "combo", "mods"] + cols]
    m.to_csv(os.path.join(args.out, "vdv_vs_ours.csv"), index=False)
    print("\n  Lock AUC — PS-Net arms vs our deep arm (same patients, same subsets)")
    for t in TASK_ORDER:
        r = m[m.task == t]
        if len(r):
            print(f"\n  {t.upper()}")
            print(r.drop(columns=["task"]).round(3).to_string(index=False))


# ═════════════════════════════════════════════════════════════════════════════
# I. PAIRED COMPARISON WITH OUR MODEL ON THE LOCK (from saved probability files)
# ═════════════════════════════════════════════════════════════════════════════
def compare_lock():
    if not args.ours_probs:
        log("[compare] --ours-probs (deep_lock_probs.csv) not given — paired lock test skipped")
        return
    o = pd.read_csv(args.ours_probs, dtype={"pid": str, "combo": str})
    o["combo"] = o.combo.str.zfill(4)
    rows = []
    for arm in ARM_LIST:
        for ck, _ in CKPTS:
            label = arm_label(arm, ck)
            fp = os.path.join(args.out, f"vdv_probs_{label}_lock.csv")
            if not os.path.exists(fp):
                continue
            w = pd.read_csv(fp, dtype={"pid": str, "combo": str})
            w["combo"] = w.combo.str.zfill(4)
            for t in TASK_ORDER:
                wt, ot = w[w.task == t], o[o.task == t]
                if wt.empty or ot.empty:
                    continue
                pids = sorted(set(wt.pid) & set(ot.pid))
                lab_w = wt.drop_duplicates("pid").set_index("pid").y
                lab_o = ot.drop_duplicates("pid").set_index("pid").y
                bad = [p for p in pids if int(lab_w[p]) != int(lab_o[p])]
                if bad:
                    raise SystemExit(f"  STOP: labels differ between our and PS-Net's probability "
                                     f"files for task {t} (e.g. {bad[:3]}) — not the same cohort.")
                if set(wt.pid) != set(ot.pid):
                    log(f"[compare] {t}: patient sets differ (PS-Net {wt.pid.nunique()}, ours "
                        f"{ot.pid.nunique()}); intersection {len(pids)} used")
                y = lab_w.loc[pids].values.astype(int)
                keep = y >= 0
                pids = [p for p, k in zip(pids, keep) if k]
                y = y[keep]
                lack = [c for c in COMBO_KEYS if c not in set(ot.combo) or c not in set(wt.combo)]
                if lack:
                    log(f"[compare] {t} vs {label}: subsets {lack} missing in a file — skipped")
                    continue
                if len(np.unique(y)) < 2:
                    log(f"[compare] {t} vs {label}: one class only — skipped")
                    continue
                PA = np.stack([ot[ot.combo == c].set_index("pid").prob.loc[pids].values
                               for c in COMBO_KEYS])
                PB = np.stack([wt[wt.combo == c].set_index("pid").prob.loc[pids].values
                               for c in COMBO_KEYS])
                for r in paired_contrast(y, PA, PB, args.n_boot, args.seed):
                    rows.append({"task": t, "a": "ours_deep", "b": label, "n": len(y),
                                 "n_pos": int(y.sum()), **r})
    if not rows:
        log("[compare] no PS-Net probability files found in --out — run eval first")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "vdv_paired_vs_ours_lock.csv"), index=False)
    print("\n  Paired ΔAUC on the lock: ours − PS-Net (class-stratified bootstrap, "
          f"{args.n_boot} resamples; primary checkpoints, every row in the CSV)")
    s = df[df.subset.isin(["ALL4", "Mean15", "with_T1ce(8)", "without_T1ce(7)", "drop_one(4)"])
           & ~df.b.str.endswith("_bestval")]
    print(s[["task", "b", "subset", "auc_a", "auc_b", "delta", "lo", "hi",
             "p_one_sided_a_gt_b", "p_two_sided"]].round(4).to_string(index=False))
    log(f"[compare] → {args.out}/vdv_paired_vs_ours_lock.csv")


# ═════════════════════════════════════════════════════════════════════════════
# J. EXTERNAL COHORT (UCSF-PDGM) — independent of the EGD/UTSW data
# ═════════════════════════════════════════════════════════════════════════════
def read_pred_table(path, id_col="patient_id"):
    d = pd.read_csv(path, dtype={id_col: str, "combo": str})
    if "combo" in d.columns:
        d["combo"] = d.combo.astype(str)
        num = d.combo.str.fullmatch(r"\d{1,4}")
        d.loc[num, "combo"] = d.loc[num, "combo"].str.zfill(4)
    return d


def run_external():
    d = args.external_dir
    if not d:
        raise SystemExit("  STOP: --stages external needs --external-dir")
    p_thr, p_tasks = (os.path.join(args.out, f) for f in ("thresholds.json", "tasks.json"))
    for p in (p_thr, p_tasks):
        if not os.path.exists(p):
            raise SystemExit(f"  STOP: {p} missing — run the eval stage first and pass that "
                             f"output with --resume-from.")
    with open(p_thr) as f:
        thr_all = json.load(f)
    with open(p_tasks) as f:
        task_cols = json.load(f)
    lab = pd.read_csv(os.path.join(d, "labels.csv"), dtype={"patient_id": str, "brats21_id": str})
    cdir = os.path.join(d, "cases") if os.path.isdir(os.path.join(d, "cases")) else d
    have = {f[:-4] for f in os.listdir(cdir) if f.endswith(".npz") and not f.startswith(".")}
    ids = sorted(p for p in lab.patient_id if p in have)        # = ucsf_build_cache.py order
    lab = lab.set_index("patient_id").loc[ids]
    cols = dict(task_cols)
    if args.codel_col and "codel" in cols:
        cols["codel"] = args.codel_col
    for t, c in cols.items():
        if c not in lab.columns:
            raise SystemExit(f"  STOP: {d}/labels.csv has no column '{c}' for task {t}. "
                             f"Columns: {list(lab.columns)}")
    y = {t: pd.to_numeric(lab[c], errors="coerce").fillna(-1).values.astype(int)
         for t, c in cols.items()}
    kept = pd.to_numeric(lab["wt_kept_frac"], errors="coerce").fillna(1.0).values \
        if "wt_kept_frac" in lab.columns else np.ones(len(ids))
    b21 = lab["brats21_id"].fillna("").astype(str).str.strip().str.len().values > 0 \
        if "brats21_id" in lab.columns else np.zeros(len(ids), bool)
    subgroups = {"all": np.ones(len(ids), bool), "tumour_in_crop": kept >= args.kept_min,
                 "not_brats21": ~b21}
    name = args.ext_name
    if args.codel_col and args.codel_col != task_cols.get("codel"):
        name = f"{name}_{args.codel_col}"
        args.ext_name = name
    log(f"[external] {name}: {len(ids)} patients (labels.csv ∩ npz, sorted)")
    for t in TASK_ORDER:
        if t in y:
            v = y[t][y[t] >= 0]
            cnt = np.bincount(v, minlength=2).tolist()
            flag = "  [minority < 25 → exploratory]" if min(cnt) < 25 else ""
            log(f"   {t:<6} col={cols[t]:<16} labelled {len(v):>4} counts {cnt}{flag}")
    cache = VolCache([case_path(d, p) for p in ids], name)

    ours = read_pred_table(args.ours_ext_pred) if args.ours_ext_pred else None
    pub = read_pred_table(args.published_pred) if args.published_pred else None
    for nm, tb in (("our", ours), ("published-model", pub)):
        if tb is not None:
            log(f"   {nm} predictions: {tb.patient_id.nunique()} patients "
                f"({len(set(ids) - set(tb.patient_id))} of ours here missing there) — paired "
                f"tests use the intersection")

    rows, drows, pred_rows, con_rows = [], [], [], []
    all_idx = list(range(len(ids)))
    for arm in ARM_LIST:
        for ck, _ in CKPTS:
            label = arm_label(arm, ck)
            if label not in thr_all:
                log(f"[external] {label}: no thresholds in thresholds.json — skipped")
                continue
            model, ep = load_model(arm, ck)
            if model is None:
                continue
            log(f"[external] {label} (epoch {ep}) on {name}, 15 subsets (+ WT Dice)")
            px, dx = predict(model, cache, all_idx, arm, with_dice=True)
            thr = thr_all[label]["thr"]
            for sg, sm in subgroups.items():
                drows += dice_rows(label, name, dx, sm, {"subgroup": sg})
            for t in y:
                for c in COMBO_KEYS:
                    pred_rows += [(pid, label, t, c, float(px[c][t][i]))
                                  for i, pid in enumerate(ids)]
            for t in TASK_ORDER:
                if t not in y:
                    continue
                for sg, sm in subgroups.items():
                    m = sm & (y[t] >= 0)
                    yy = y[t][m]
                    if m.sum() < 10 or len(np.unique(yy)) < 2:
                        continue
                    for c in COMBO_KEYS:
                        pp = px[c][t][m]
                        th = thr[t][c] if t in thr else 0.5
                        lo, hi = boot_auc(yy, pp, args.n_boot, args.seed, stratified=True)
                        rows.append({"arm": label, "set": name, "task": t, "subgroup": sg,
                                     "combo": c, "mods": MODS_LABEL[c],
                                     "input": "yes" if has_input(arm, c) else "none",
                                     "n": int(m.sum()), "n_pos": int(yy.sum()),
                                     "prevalence": float(yy.mean()), "auc": auc(yy, pp),
                                     "auc_lo": lo, "auc_hi": hi, "thr": th,
                                     **thr_metrics(yy, pp, th),
                                     "brier": float(np.mean((pp - yy) ** 2)),
                                     "mean_prob": float(pp.mean())})
                con_rows += external_contrasts(t, y[t], ids, px, label, ours, pub)
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(os.path.join(args.out, f"vdv_{name}_metrics.csv"),
                                      index=False)
            pd.DataFrame(drows).to_csv(os.path.join(args.out, f"vdv_{name}_dice.csv"),
                                       index=False)
            pd.DataFrame(pred_rows, columns=["patient_id", "arm", "task", "combo", "prob"]) \
                .to_csv(os.path.join(args.out, f"vdv_{name}_predictions.csv"), index=False)
            if con_rows:
                pd.DataFrame(con_rows).to_csv(os.path.join(args.out, f"vdv_{name}_contrasts.csv"),
                                              index=False)
    if not rows:
        log("[external] nothing evaluated")
        return
    res, ddf = pd.DataFrame(rows), pd.DataFrame(drows)
    summ = summary_table(res, ddf, extra_cols=("subgroup",))
    summ.to_csv(os.path.join(args.out, f"vdv_{name}_summary.csv"), index=False)
    report_external(summ, pd.DataFrame(con_rows), cols)


def external_contrasts(t, yt, ids, px, label, ours, pub):
    """subgroup 'all': ours − PS-Net (15 subsets), PS-Net − age_only, and the re-trained
    PS-Net − the published model (ALL4: the published model needs all four sequences)."""
    out = []
    pos = {p: i for i, p in enumerate(ids)}
    for tb, kind in ((ours, "ours"), (pub, "published")):
        if tb is None:
            continue
        tt = tb[tb.task == t]
        ok = [p for p in ids if p in set(tt.patient_id) and yt[pos[p]] >= 0]
        if len(ok) < 10:
            continue
        ix = [pos[p] for p in ok]
        yy = yt[ix]
        if len(np.unique(yy)) < 2:
            continue
        PW = np.stack([px[c][t][ix] for c in COMBO_KEYS])
        if kind == "ours":
            if all(c in set(tt.combo) for c in COMBO_KEYS):
                PO = np.stack([tt[tt.combo == c].set_index("patient_id").prob.loc[ok].values
                               for c in COMBO_KEYS])
                out += [{"task": t, "a": "ours_deep", "b": label, "n": len(yy),
                         "n_pos": int(yy.sum()), **r}
                        for r in paired_contrast(yy, PO, PW, args.n_boot, args.seed)]
            if "age_only" in set(tt.combo):
                pa = tt[tt.combo == "age_only"].set_index("patient_id").prob.loc[ok].values
                out += [{"task": t, "a": label, "b": "age_only", "n": len(yy),
                         "n_pos": int(yy.sum()), **r}
                        for r in paired_contrast(yy, PW, np.repeat(pa[None], 15, 0), args.n_boot,
                                                 args.seed) if r["subset"] in ("ALL4", "Mean15")]
        else:
            pp = tt.drop_duplicates("patient_id").set_index("patient_id").prob.loc[ok].values
            r = paired_contrast(yy, PW[[COMBO_KEYS.index("1111")]], pp[None], args.n_boot,
                                args.seed, combos=["1111"])
            out += [{"task": t, "a": label, "b": "published_vdv", "n": len(yy),
                     "n_pos": int(yy.sum()), **x} for x in r if x["subset"] == "ALL4"]
    return out


def report_external(summ, con, cols):
    name = args.ext_name
    pd.set_option("display.width", 230)
    print("\n" + "=" * 112)
    print(f"  EXTERNAL {name.upper()} — PS-Net re-implementation trained on pooled EGD + UTSW "
          f"dev, thresholds from internal validation")
    print("=" * 112)
    for sg in ("all", "tumour_in_crop", "not_brats21"):
        s = summ[summ.subgroup == sg]
        if len(s):
            print(f"\n  subgroup {sg}")
            c = ["arm", "task", "n", "n_pos", "all4_auc", "all4_ci", "drop_one_mean", "mean15",
                 "with_t1ce_mean", "without_t1ce_mean", "worst_subset", "worst_auc"]
            c += [k for k in ("wt_dice_all4", "wt_dice_mean15") if k in s.columns]
            print(s[c].round(3).to_string(index=False))
    if len(con):
        print("\n  Paired ΔAUC (class-stratified bootstrap; primary checkpoints, every row in the "
              "CSV)")
        s = con[con.subset.isin(["ALL4", "Mean15", "with_T1ce(8)", "without_T1ce(7)"])
                & ~con.a.str.endswith("_bestval") & ~con.b.str.endswith("_bestval")]
        print(s[["task", "a", "b", "subset", "auc_a", "auc_b", "delta", "lo", "hi",
                 "p_one_sided_a_gt_b", "p_two_sided"]].round(4).to_string(index=False))
    print(f"\n  1p/19q column: {cols.get('codel')}")
    log(f"[external] → {args.out}/vdv_{name}_metrics.csv, _summary.csv, _dice.csv, "
        f"_predictions.csv" + (", _contrasts.csv" if len(con) else ""))


# ═════════════════════════════════════════════════════════════════════════════
# K. BENCHMARK
# ═════════════════════════════════════════════════════════════════════════════
def benchmark():
    V = (SYNTH_V,) * 3 if args.selftest else (128, 128, 128)
    name = torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu"
    log(f"[benchmark] device {DEV} ({name}), AMP {AMP}, input 4×{V}, micro-batch "
        f"{args.micro_batch}, effective batch {args.eff_batch}")
    rng = np.random.default_rng(0)
    aug = VDVAug(V)
    model = PSNet(4, args.filters, 5, args.dropout, args.dense_units).to(DEV)
    log(f"[benchmark] PS-Net parameters: {sum(p.numel() for p in model.parameters()):,} "
        f"(paper ~27.0 M with 32 filters and 3 grade classes); classification features "
        f"{model.n_feat}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-7)
    scaler = make_scaler()
    x = torch.randn((args.micro_batch, 4) + V, device=DEV)
    m = (torch.rand((args.micro_batch, 1) + V, device=DEV) > 0.9).float()
    y = torch.randint(0, 2, (args.micro_batch,), device=DEV)
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def step():
        xb, mb = aug(x.clone(), m.clone(), rng)
        with autocast():
            out, seg = model(xb)
        loss = sum(F.cross_entropy(out[t].float(), y) for t in TASK_ORDER) + \
            F.softmax(seg.float(), 1)[:, 1].mean() + args.l2 * model.l2_term()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(2):
        step()
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    n = 5
    for _ in range(n):
        step()
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    t_mb = (time.time() - t0) / n
    model.eval()
    with torch.no_grad():
        t0 = time.time()
        for _ in range(3):
            with autocast():
                model(x)
        if DEV.type == "cuda":
            torch.cuda.synchronize()
    t_fwd = (time.time() - t0) / 3 / args.micro_batch
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else float("nan")
    n_train = 350
    ep_s = n_train * args.aug_factor / args.micro_batch * t_mb
    log(f"[benchmark] {t_mb:.2f} s per micro-batch of {args.micro_batch} (incl. augmentation), "
        f"{t_fwd:.2f} s per volume forward, peak GPU {mem:.1f} GB")
    for arm in ARM_LIST:
        nval = (15 if ARMS[arm]["md"] else 1) * 62 * t_fwd / val_every(arm)
        log(f"[benchmark] {arm:<8} ≈ {(ep_s + nval) / 60:.1f} min per epoch (~{n_train} training "
            f"patients × {args.aug_factor}) → ≤ {args.max_epochs} epochs ≈ "
            f"{args.max_epochs * (ep_s + nval) / 3600:.1f} h (early stopping usually ends sooner)")
    log("[benchmark] evaluation ≈ (61 + 140) × 15 forwards per checkpoint "
        f"≈ {201 * 15 * t_fwd / 60:.0f} min; if peak GPU memory is low, raise --micro-batch")


# ═════════════════════════════════════════════════════════════════════════════
# L. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def copy_resume():
    src = args.resume_from
    if not src or os.path.abspath(src) == os.path.abspath(args.out):
        return
    if not os.path.isdir(src):
        raise SystemExit(f"  STOP: --resume-from {src} is not a folder")
    n = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        if rel.startswith("_synthetic"):
            continue
        dst = os.path.join(args.out, rel) if rel != "." else args.out
        os.makedirs(dst, exist_ok=True)
        for fn in files:
            if fn.endswith((".pt", ".json", ".csv")) and not fn.endswith(".tmp"):
                if not os.path.exists(os.path.join(dst, fn)):
                    shutil.copy(os.path.join(root, fn), os.path.join(dst, fn))
                    n += 1
    log(f"resumed: {n} files copied from {src}")


def build_context():
    ctx = Ctx()
    coh = make_synthetic(os.path.join(args.out, "_synthetic")) if args.selftest else load_cohort()
    ctx.ids, ctx.site = coh["ids"], np.asarray(coh["site"])
    ctx.task_cols = coh["task_cols"]
    ctx.tasks = list(ctx.task_cols)
    ctx.y = {t: np.asarray(coh["y"][t]).astype(int) for t in ctx.tasks}
    lock_mask = np.array([p in coh["lock_ids"] for p in ctx.ids])
    dev = list(np.where(~lock_mask)[0])
    ctx.lock_idx = list(np.where(lock_mask)[0])
    if args.expect_lock_n and len(ctx.lock_idx) != args.expect_lock_n:
        raise SystemExit(f"  STOP: the lock holds {len(ctx.lock_idx)} cohort patients, expected "
                         f"{args.expect_lock_n} — wrong --lock-json or a different cohort.")
    stale = coh["lock_ids"] - set(ctx.ids)
    if stale:
        raise SystemExit(f"  STOP: {len(stale)} lock ids are not in the cohort "
                         f"(e.g. {sorted(stale)[:3]}).")
    p_val = os.path.join(args.out, "vdv_val_ids.json")
    if os.path.exists(p_val) and not args.val_ids:
        with open(p_val) as f:
            val_ids = set(json.load(f))
    else:
        val_ids = split_val(ctx.ids, dev, ctx.site, ctx.y)
        write_json(p_val, sorted(val_ids))
    ctx.val_idx = [i for i in dev if ctx.ids[i] in val_ids]
    ctx.train_idx = [i for i in dev if ctx.ids[i] not in val_ids]
    ctx.lock_sha = sha(sorted(coh["lock_ids"]))
    ctx.val_sha = sha(sorted(val_ids))
    ctx.train_sha = sha(sorted(ctx.ids[i] for i in ctx.train_idx))
    ctx.cache = VolCache(coh["paths"], "cohort")
    log(f"cohort {len(ctx.ids)} (EGD {int((ctx.site == 0).sum())}, UTSW "
        f"{int((ctx.site == 1).sum())}): train {len(ctx.train_idx)}, validation "
        f"{len(ctx.val_idx)}, lock {len(ctx.lock_idx)}  [lock sha {ctx.lock_sha}, "
        f"validation sha {ctx.val_sha}]")
    for t in ctx.tasks:
        for nm, ix in (("train", ctx.train_idx), ("val", ctx.val_idx), ("lock", ctx.lock_idx)):
            v = ctx.y[t][ix]
            log(f"   {t:<6}{nm:<6} labelled {int((v >= 0).sum()):>4}  pos {int((v == 1).sum()):>4}"
                f"  missing {int((v < 0).sum()):>4}")
    small = [ctx.ids[i] for i, n in zip(ctx.train_idx, ctx.cache.tumour_voxels(ctx.train_idx))
             if n < REF_MIN_VOX]
    if small:
        log(f"   training patients with a reference mask < {REF_MIN_VOX} voxels (Dice loss 0, "
            f"as theirs for tumour-free masks): {small}")
    write_json(os.path.join(args.out, "tasks.json"), ctx.task_cols)
    write_json(os.path.join(args.out, "cohort_meta.json"),
               {"script": SCRIPT_VERSION, "n": len(ctx.ids), "n_train": len(ctx.train_idx),
                "n_val": len(ctx.val_idx), "n_lock": len(ctx.lock_idx),
                "lock_sha": ctx.lock_sha, "val_sha": ctx.val_sha, "train_sha": ctx.train_sha,
                "val_ids_source": args.val_ids or "GMMAS procedure, seed %d" % args.seed})
    pd.DataFrame({"pid": ctx.ids, "site": np.where(ctx.site == 0, "EGD", "UTSW"),
                  "split": ["lock" if i in set(ctx.lock_idx) else
                            "val" if ctx.ids[i] in val_ids else "train"
                            for i in range(len(ctx.ids))],
                  **{t: ctx.y[t] for t in ctx.tasks}}
                 ).to_csv(os.path.join(args.out, "vdv_labels_snapshot.csv"), index=False)
    return ctx


def selftest_inputs():
    rng = np.random.default_rng(5)
    snap = pd.read_csv(os.path.join(args.out, "vdv_labels_snapshot.csv"), dtype={"pid": str})
    lk = snap[snap.split == "lock"]
    rows = [{"pid": r.pid, "site": 0, "combo": c, "mods": MODS_LABEL[c], "task": t,
             "y": int(r[t]), "prob": float(np.clip(0.5 + 0.3 * (r[t] - 0.5) + rng.normal(0, .25),
                                                   0, 1))}
            for _, r in lk.iterrows() for c in COMBO_KEYS for t in TASK_ORDER]
    args.ours_probs = os.path.join(args.out, "_ours_lock_probs.csv")
    pd.DataFrame(rows).to_csv(args.ours_probs, index=False)
    args.ours_csv = os.path.join(args.out, "_ours_pooled.csv")
    pd.DataFrame([{"task": t, "combo": c, "arm": "deep", "lock_auc": 0.8}
                  for t in TASK_ORDER for c in COMBO_KEYS]).to_csv(args.ours_csv, index=False)
    make_synthetic(os.path.join(args.out, "_synthetic_ext"), n=40, ext=True)
    args.external_dir = os.path.join(args.out, "_synthetic_ext")
    lab = pd.read_csv(os.path.join(args.external_dir, "labels.csv"), dtype={"patient_id": str})
    pr = [(r.patient_id, t, c, float(rng.random())) for _, r in lab.iterrows()
          for t in TASK_ORDER for c in COMBO_KEYS + ["age_only"]]
    args.ours_ext_pred = os.path.join(args.out, "_ours_ext_pred.csv")
    pd.DataFrame(pr, columns=["patient_id", "task", "combo", "prob"]).to_csv(
        args.ours_ext_pred, index=False)
    pub = [(r.patient_id, t, float(rng.random())) for _, r in lab.iterrows() for t in TASK_ORDER]
    args.published_pred = os.path.join(args.out, "_published_pred.csv")
    pd.DataFrame(pub, columns=["patient_id", "task", "prob"]).to_csv(args.published_pred,
                                                                      index=False)


def main():
    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log(f"{SCRIPT_VERSION}; device {DEV}; AMP {AMP}; stages {STAGES}; arms {ARM_LIST}")
    if args.benchmark:
        benchmark()
        return
    copy_resume()
    ctx = build_context() if any(s in STAGES for s in ("train", "eval")) else None
    if args.selftest:
        selftest_inputs()
    if "train" in STAGES:
        for arm in ARM_LIST:
            if session_over():
                log(f"[train] session limit — {arm} not started/continued")
                break
            if not train_arm(ctx, arm):
                break
    if "eval" in STAGES:
        evaluate(ctx)
    if "compare" in STAGES or ("eval" in STAGES and args.ours_probs):
        compare_lock()
    if "external" in STAGES:
        if ctx is not None:
            ctx.cache = None
        run_external()
    log("done")


if __name__ == "__main__":
    main() 
