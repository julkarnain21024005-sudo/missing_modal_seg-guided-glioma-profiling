"""
═══════════════════════════════════════════════════════════════════════════════
Wu et al. MDL model — faithful re-implementation, trained and evaluated on OUR
pooled EGD + UTSW cohort with OUR locked test set (same 140 patients, same 15
sequence subsets as MMTSeg + RadiomicsHead, GMMAS and RISEN), plus an external
test on UCSF-PDGM paired with our model's UCSF predictions.

Paper : Wu X, Zhang S, Zhang Z, et al. "Biologically interpretable multi-task
        deep learning pipeline predicts molecular alterations, grade, and
        prognosis in glioma patients." npj Precision Oncology 2024;8:181.
        doi 10.1038/s41698-024-00670-2
Code  : github.com/zhang-AI-MI/GliomaDeepLearning  (multitaskmodel1.py,
        NetTrainer.py, network_trainer.py, dataset_loading.py, run_training.py)
═══════════════════════════════════════════════════════════════════════════════

RUN ON KAGGLE (GPU T4), next to ab_config.py / ab_common.py /
mmtseg_multitask_heads.py — exactly like run_pooled_locked_full.py and GMMAS

  Session 1 — training + internal (lock) evaluation
    !python wu_reimpl.py --benchmark                  # s/iteration, GPU memory, hours
    !python wu_reimpl.py --ours-csv <pooled_results_full>/pooled_locked_all_subsets.csv
        [--ours-probs <pooled_results_full>/deep_lock_probs.csv]   # paired ΔAUC
        [--val-ids <gmmas_v3>/val_ids.json]          # same 61 validation patients as GMMAS
    Stops cleanly at --time-limit-h (11.3 h). Then: save the notebook version,
    attach /kaggle/working/wu_out as a dataset and rerun the SAME command with
    --resume-from /kaggle/input/<that dataset>/wu_out.

  Session 2 — external test on UCSF-PDGM (needs no EGD/UTSW data, no ab_* modules)
    !python wu_reimpl.py --stages external \
        --resume-from /kaggle/input/<wu run>/wu_out \
        --external-dir /kaggle/input/<ucsf>/UCSF_MMTSeg_Preprocessed \
        --ours-ext-pred /kaggle/input/<ours ucsf>/ucsf_predictions.csv
    Sensitivity: rerun with --codel-col codel_1p19q_dx (files get the suffix
    _codel_1p19q_dx; the primary external files are not overwritten).
    Upload for session 2: this run's wu_out folder, UCSF_MMTSeg_Preprocessed
    (cases/*.npz + labels.csv) and our external_ucsf/ucsf_predictions.csv.

  Anywhere (CPU is fine) — paired lock comparison from saved probability files
    python wu_reimpl.py --stages compare --resume-from <wu_out> \
        --ours-probs deep_lock_probs.csv [--ours-csv pooled_locked_all_subsets.csv]

  Self-test (CPU, synthetic, ~3 min):  python wu_reimpl.py --selftest

WHAT IS FAITHFUL — source for every choice: [P] paper, [C] released code
  Network   3D ResNet-10, MedicalNet layout as in multitaskmodel1.py [C]:
            conv 7³/2 (64) → max-pool 3³/2 → BasicBlock ×1 per stage, widths
            64-128-256-512, layer2 stride 2, layer3 dilation 2, layer4 dilation 4
            (stride 1), shortcut type B (1×1 conv + BN), global average pool →
            512 shared features [P][C] → three FC heads fc1 IDH, fc2 1p/19q,
            fc3 grade (II/III vs IV), 2 logits each [P][C].
            Init: Kaiming normal (fan_out) for convolutions, BN γ = 1, β = 0 [P][C];
            no pretraining [P: "Kaiming normal method was employed"].
  Input     two channels, CE-T1WI then T2-FLAIR (loader: "t1c.npy or flair.npy") [C];
            images aligned to the VOI centre, 88 × 112 × 88 voxels; VOIs smaller
            than that zero-padded evenly, larger ones cropped [P]; padding split
            floor/ceil and random crop position for oversized VOIs during
            training = DataLoader3D [C]; z-score normalisation [P].
  Loss      cross-entropy per task, L = L_IDH + L_1p19q + L_grade (Eq. 3) [P][C].
  Optimiser SGD, Nesterov, momentum 0.99, weight decay 3e-5 [C]; lr 0.001 [P][C],
            CONSTANT (poly decay commented out in maybe_update_lr) [C];
            batch 32 [P] (the released trainer has 64 — see "conflicts").
  Schedule  500 epochs × 20 iterations (max_num_epochs, num_batches_per_epoch)
            [C]; each batch drawn uniformly with replacement from the training
            patients (DataLoader3D training line) [C].
  Augment   online, training only [P]: rotation ±10° about each axis, scaling
            0.7–1.4 [C setup_DA_params], elastic deformation [P] with the
            trainer's default parameters (α 0–900, σ 9–13) [C]; probability 0.2
            each, then gamma (0.7–1.5, p 0.3, statistics retained) and mirroring
            on all three axes — the nnU-Net v1 default pipeline the trainer
            calls (get_default_augmentation) [C].
  Survival  the prognosis branch (osp, osp1; Cox loss) is trained AFTER the
            classification branches with them frozen [P] — it cannot change
            any classification output, so it is not built here.

CONFLICTS BETWEEN PAPER AND RELEASED CODE (resolved: the paper for the
classification stage; the code for anything the paper leaves open)
  • multitaskmodel1.forward detaches the IDH logits (x1 = fc1(x).detach()) —
    the IDH head could not learn. The released trainer is the PROGNOSIS stage
    (run_training.py trains only 'osp' parameters; loss includes the Cox term),
    where the detach is harmless. Here all three heads are trained (Eq. 3).
  • batch 64 in NetTrainer vs 32 in the paper (a Cox loss needs large batches;
    the classification stage is reported with 32) → 32. --batch to change.
  • elastic deformation: listed in the paper, disabled (do_elastic False) in the
    released trainer → ON. --no-elastic = released-trainer setting.

DATA ADAPTATIONS (disclose)
  • Cohort, labels, lock and tasks = run_pooled_locked_full.py (ab_common
    build_split / load_labels, UTSW split.json + labels.csv, usable_tasks,
    lock_ids.json; the lock must hold --expect-lock-n = 140 patients).
  • Missing task labels (1p/19q is not known for every patient): masked
    cross-entropy (the label-less sample does not enter that task's mean).
  • Images: our shared 128³ builds (1 mm, brain z-score, centre crop/pad of the
    brain box) — the same arrays every compared method reads.
  • VOI = bounding box of the REFERENCE whole-tumour mask (npz "seg"), as for the
    paper's public cohorts ("segmentation masks were pre-existing"). Our model
    segments automatically → this favours Wu et al.; state it. --voi-mode mask
    zeroes non-tumour voxels inside the box (alternative reading of "VOI").
  • Internal validation: 15 % of the dev pool, stratified by site × grade × IDH
    with the GMMAS procedure and seed (→ the same patients as GMMAS; or pass
    --val-ids). Used for checkpoint selection and operating thresholds only.
  • 10,000 optimisation steps as in the released trainer; with ~350 training
    patients this is ~900 passes over the data (~240 in the original 1,352-
    patient training cohort). The lock is never used for anything but testing.
  • Checkpoint: the released trainer saves every epoch and names none; primary
    = best internal-validation moving average (nnU-Net criterion, α 0.9),
    sensitivity = last epoch ("_final").
  • Interpolation: trilinear (torch grid_sample) instead of cubic spline.
  • Mixed precision with loss scaling (the released code ran fp16 unscaled).

MISSING SEQUENCES (the published model needs CE-T1WI and T2-FLAIR)
  arm paper     PRIMARY — the published model. A missing input sequence is
                zero-filled (= the brain mean after z-scoring). Subsets with
                neither CE-T1WI nor FLAIR (T1, T2, T1+T2) give the model no input:
                constant output, AUC 0.5. Listed as "no input" in the tables.
  arm paper_md  ADAPTATION (not in the paper): same two inputs, trained with a
                random non-empty input pattern per sample.
  arm all4_md   ADAPTATION (not in the paper): all four sequences in, trained with
                a random one of the 15 sequence subsets per sample — the recipe
                our own model uses. Isolates architecture/pipeline from recipe.
  Default --arms paper,all4_md. Pre-specified primary comparison: wu_paper
  (best-validation checkpoint) vs ours, lock, 15 subsets.

OUTPUT (--out, default /kaggle/working/wu_out)
  <arm>/best.pt, final.pt, last.pt, history.csv, run_config.json
  wu_val_ids.json, tasks.json, cohort_meta.json, wu_labels_snapshot.csv
  wu_lock_all_subsets.csv   arm × set (lock, lock_EGD, lock_UTSW) × task × subset:
                            AUC [95% CI], ACC, bAcc, Sens, Spec, PPV, NPV, F1 at the
                            validation Youden threshold
  wu_summary.csv            ALL4 [CI], drop-one mean (4), Mean15, with T1ce (8),
                            without T1ce (7), mean over subsets with input, worst
  wu_probs_<arm>_lock.csv   per-patient probabilities (paired tests)
  wu_val_probs.csv, thresholds.json   (thresholds re-used by the external stage)
  wu_vs_ours.csv            side by side with --ours-csv (deep arm)
  wu_paired_vs_ours_lock.csv  ours − Wu, class-stratified paired bootstrap
                            (needs --ours-probs = deep_lock_probs.csv)
  external: wu_<ext>_metrics.csv, wu_<ext>_summary.csv, wu_<ext>_predictions.csv,
            wu_<ext>_contrasts.csv (ours − Wu, Wu − age_only; paired)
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

SCRIPT_VERSION = "wu_reimpl 1.0.1 (2026-11-06)"

ap = argparse.ArgumentParser(description="Wu et al. 2024 MDL re-implementation")
# ── data (Kaggle defaults = the paths of run_pooled_locked_full.py / GMMAS) ──
ap.add_argument("--egd-dir", default=None, help="EGD 128³ build; default ab_config.DATA_DIR")
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
ap.add_argument("--expect-lock-n", type=int, default=140,
                help="the run stops if the lock does not hold this many patients (0 = no check)")
ap.add_argument("--val-ids", default=None,
                help="JSON list of internal-validation patient ids (e.g. GMMAS val_ids.json). "
                     "Default: rebuilt with the GMMAS procedure and seed")
ap.add_argument("--val-frac", type=float, default=0.15)
# ── run control ──────────────────────────────────────────────────────────────
ap.add_argument("--out", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "wu_out"))
ap.add_argument("--resume-from", default=None,
                help="earlier output folder (e.g. an attached Kaggle output); its files are "
                     "copied into --out and training/evaluation continue from them")
ap.add_argument("--stages", default="train,eval",
                help="comma list of train, eval, compare, external")
ap.add_argument("--arms", default="paper,all4_md",
                help="paper (published model, primary), paper_md, all4_md (adaptations)")
ap.add_argument("--workers", type=int, default=4, help="threads for reading npz files")
ap.add_argument("--time-limit-h", type=float, default=11.3,
                help="training stops (and saves) after this many hours in the session")
ap.add_argument("--eval-min-h", type=float, default=0.4,
                help="evaluation of an arm starts only if this much time is left")
ap.add_argument("--max-epochs-session", type=int, default=0,
                help="stop training after this many epochs in this session, exactly as at the "
                     "time limit (0 = no limit; for splitting runs and testing resume)")
# ── training: paper [P] / released trainer [C] ───────────────────────────────
ap.add_argument("--epochs", type=int, default=500, help="[C] max_num_epochs")
ap.add_argument("--iters-per-epoch", type=int, default=20, help="[C] num_batches_per_epoch")
ap.add_argument("--batch", type=int, default=32, help="[P] 32 ([C] 64, prognosis stage)")
ap.add_argument("--lr", type=float, default=1e-3, help="[P][C] constant")
ap.add_argument("--momentum", type=float, default=0.99, help="[C] SGD Nesterov")
ap.add_argument("--weight-decay", type=float, default=3e-5, help="[C]")
ap.add_argument("--patch", default="88,112,88", help="[P][C] input size (array axis order)")
ap.add_argument("--voi-mode", default="bbox", choices=["bbox", "mask"],
                help="bbox = images cropped to the tumour bounding box (default); "
                     "mask = also zero the non-tumour voxels inside the box")
ap.add_argument("--voi-margin", type=int, default=0, help="voxels added around the tumour box")
ap.add_argument("--min-voi-vox", type=int, default=10,
                help="masks smaller than this give no VOI: such cases are left out of training "
                     "and scored with a brain-centred window (logged)")
# ── augmentation (nnU-Net v1 SpatialTransform → Gamma → Mirror) ──────────────
ap.add_argument("--no-elastic", action="store_true", help="released-trainer setting (do_elastic False)")
ap.add_argument("--no-gamma", action="store_true")
ap.add_argument("--no-mirror", action="store_true")
ap.add_argument("--p-rot", type=float, default=0.2)
ap.add_argument("--p-scale", type=float, default=0.2)
ap.add_argument("--p-elastic", type=float, default=0.2)
ap.add_argument("--p-gamma", type=float, default=0.3)
ap.add_argument("--rot-deg", type=float, default=10.0, help="[C] ±10° per axis")
ap.add_argument("--scale-range", default="0.7,1.4", help="[C]")
ap.add_argument("--elastic-alpha", default="0,900")
ap.add_argument("--elastic-sigma", default="9,13")
ap.add_argument("--gamma-range", default="0.7,1.5")
ap.add_argument("--md-p", type=float, default=1.0,
                help="adaptation arms: probability that a training sample gets a random input "
                     "pattern (uniform over the arm's non-empty patterns, full set included)")
# ── checkpoint selection ─────────────────────────────────────────────────────
ap.add_argument("--val-every", type=int, default=0,
                help="validate every N epochs (0 = 1 for paper, 2 for the adaptation arms)")
ap.add_argument("--ma-alpha", type=float, default=0.9,
                help="moving average of the validation criterion per epoch (nnU-Net 0.9)")
# ── evaluation ───────────────────────────────────────────────────────────────
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--ours-csv", default=None,
                help="pooled_locked_all_subsets.csv of our model (side-by-side table)")
ap.add_argument("--ours-probs", default=None,
                help="deep_lock_probs.csv of our model (per patient) → paired ΔAUC on the lock")
# ── external cohort ──────────────────────────────────────────────────────────
ap.add_argument("--external-dir", default=None,
                help="external build (cases/<id>.npz + labels.csv), e.g. UCSF_MMTSeg_Preprocessed")
ap.add_argument("--ext-name", default="ucsf")
ap.add_argument("--codel-col", default=None,
                help="external label column for 1p/19q (default = the EGD column name, "
                     "measured status only; codel_1p19q_dx adds diagnosis-implied labels)")
ap.add_argument("--ours-ext-pred", default=None,
                help="our model's ucsf_predictions.csv (patient_id, task, combo, prob; "
                     "includes age_only rows)")
ap.add_argument("--kept-min", type=float, default=0.95,
                help="tumour_in_crop subgroup: wt_kept_frac ≥ this")
# ── misc ─────────────────────────────────────────────────────────────────────
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--benchmark", action="store_true", help="time 10 iterations and exit")
ap.add_argument("--selftest", action="store_true",
                help="CPU run on synthetic data: fresh folder, all stages, all arms")
ap.add_argument("--synthetic", action="store_true",
                help="(testing) synthetic cohort + small sizes, but --out/--stages/--arms kept")
args = ap.parse_args()

if args.selftest or args.synthetic:                # small and fast
    if args.selftest:                              # always a fresh folder, everything
        args.out = os.path.join(os.getcwd(), "wu_selftest_out")
        shutil.rmtree(args.out, ignore_errors=True)
        args.stages = "train,eval,external"
        args.arms = "paper,paper_md,all4_md"
    args.selftest = True
    args.patch = "24,32,24"
    args.epochs, args.iters_per_epoch, args.batch = 3, 3, 4
    args.n_boot, args.expect_lock_n, args.workers = 60, 0, 2
    args.val_frac = 0.3
    args.elastic_sigma = "2,3"                     # the 9–13 kernels are larger than a 24³ patch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda" and not args.no_amp
if DEV.type == "cuda":
    torch.backends.cudnn.benchmark = True          # fixed input size → fastest kernels
T0 = time.time()
PATCH = tuple(int(v) for v in args.patch.split(","))
assert len(PATCH) == 3, "--patch needs three sizes"
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]
ARM_LIST = [a.strip() for a in args.arms.split(",") if a.strip()]

MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]     # npz channel order of our builds
SHORT = ["F", "Tc", "T1", "T2"]
ALL_COMBOS = [tuple(int(i in c) for i in range(4))
              for r in range(1, 5) for c in itertools.combinations(range(4), r)]
COMBO_KEYS = ["".join(map(str, c)) for c in ALL_COMBOS]
MODS_LABEL = {k: ("ALL4" if k == "1111" else
                  "+".join(SHORT[i] for i in range(4) if k[i] == "1")) for k in COMBO_KEYS}
DROP_ONE = ["1110", "1101", "1011", "0111"]
WITH_T1CE = [k for k in COMBO_KEYS if k[1] == "1"]          # 8 subsets
WITHOUT_T1CE = [k for k in COMBO_KEYS if k[1] == "0"]       # 7 subsets
TASK_ORDER = ("idh", "codel", "grade")
HEAD_OF = {"idh": "fc1", "codel": "fc2", "grade": "fc3"}    # run_iteration: outputs 1/2/3

# arm → npz channels fed to the network (in input order) and training regime
ARMS = {
    "paper":    {"ch": [1, 0], "md": False,
                 "desc": "published model: CE-T1WI + T2-FLAIR, missing input zero-filled"},
    "paper_md": {"ch": [1, 0], "md": True,
                 "desc": "ADAPTATION: CE-T1WI + T2-FLAIR, random input dropout in training"},
    "all4_md":  {"ch": [0, 1, 2, 3], "md": True,
                 "desc": "ADAPTATION: 4 sequences, random 1-of-15 subset in training"},
}
for a in ARM_LIST:
    if a not in ARMS:
        sys.exit(f"[STOP] unknown arm '{a}'. Choose from {list(ARMS)}")

# published Table 2 AUCs — context only (other data, other masks), never compared statistically
PUBLISHED = {"IVC (internal)": {"idh": 0.872, "codel": 0.845, "grade": 0.842},
             "EVC2 UCSF-PDGM (n=410)": {"idh": 0.903, "codel": 0.894, "grade": 0.875},
             "EVC3 EGD (n=222)": {"idh": 0.892, "codel": 0.710, "grade": 0.879}}


def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


SESSION = {"epochs": 0}                            # epochs trained in this session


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
    """Atomic save: a session killed mid-write never leaves a corrupt checkpoint."""
    tmp = path + ".tmp"
    torch.save(kw, tmp)
    os.replace(tmp, path)


def load_pt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                                   # torch < 1.13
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


# ═════════════════════════════════════════════════════════════════════════════
# A. COHORT — identical to run_pooled_locked_full.py (and GMMAS / RISEN)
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
    """GMMAS split_val, verbatim logic and seed → the same validation patients as the
    GMMAS run (15 % of dev, stratified by site × grade × IDH)."""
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


def make_synthetic(root, n=60, V=48, ext=False):
    """Self-test cohort: tumour brightness / size in FLAIR and T1ce carry the labels."""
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
        r = 4 + 3 * grade
        tum = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2) < r * r
        x = rng.normal(0, .3, (4, V, V, V)).astype(np.float32)
        for m in range(4):
            x[m] += tum * (1.0 + 0.8 * idh * (m == 0) + 0.8 * grade * (m == 1)
                           + 0.5 * codel * (m == 2) * (codel > 0))
        x *= brain
        seg = tum.astype(np.uint8)
        if i == 3:                                       # one case without a usable mask
            seg[:] = 0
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
# B. VOI EXTRACTION — "aligning the images to the centers of the VOIs … 88×112×88;
#    smaller VOIs evenly zero-padded, larger VOIs cropped" [P]; DataLoader3D [C]
# ═════════════════════════════════════════════════════════════════════════════
def prep_case(path, channels):
    """Crop the volume to the tumour bounding box (reference whole-tumour mask) and
    keep it in RAM as float16. Returns the crop plus QC facts."""
    with np.load(path) as z:
        x = z["x"]
        seg = z["seg"] if "seg" in z.files else np.zeros(x.shape[1:], np.uint8)
    m = seg > 0
    nvox = int(m.sum())
    brain = np.any(x != 0, 0)
    bz = np.nonzero(brain) if brain.any() else [np.array([0, s - 1]) for s in x.shape[1:]]
    brain_ext = [int(bz[a].max() - bz[a].min() + 1) for a in range(3)]
    if nvox >= args.min_voi_vox:
        nz = np.nonzero(m)
        lo = [max(0, int(nz[a].min()) - args.voi_margin) for a in range(3)]
        hi = [min(x.shape[1 + a], int(nz[a].max()) + args.voi_margin + 1) for a in range(3)]
        fallback = False
    else:
        # no usable VOI → brain-centred window of the input size (logged; such a case
        # is excluded from training but still scored, so every patient gets a prediction)
        ctr = [(int(bz[a].min()) + int(bz[a].max())) // 2 for a in range(3)]
        lo = [max(0, ctr[a] - PATCH[a] // 2) for a in range(3)]
        hi = [min(x.shape[1 + a], lo[a] + PATCH[a]) for a in range(3)]
        fallback = True
    sl = tuple(slice(lo[a], hi[a]) for a in range(3))
    crop = x[(channels,) + sl].astype(np.float32)
    if args.voi_mode == "mask" and not fallback:
        crop = crop * m[sl][None]
    return {"x": crop.astype(np.float16), "nvox": nvox, "fallback": fallback,
            "box": [hi[a] - lo[a] for a in range(3)], "brain_ext": brain_ext}


class VOICache:
    """VOI crops of every patient, float16 in RAM (typically 1–3 MB each)."""

    def __init__(self, paths, channels, name):
        self.channels = list(channels)
        self.items = [None] * len(paths)
        t0 = time.time()
        with ThreadPoolExecutor(max(1, args.workers)) as ex:
            for i, it in enumerate(ex.map(lambda p: prep_case(p, self.channels), paths)):
                self.items[i] = it
                if (i + 1) % 100 == 0:
                    log(f"   {name}: {i + 1}/{len(paths)} VOIs extracted")
        log(f"   {name}: {len(paths)} VOIs in {time.time() - t0:.0f} s "
            f"({sum(it['x'].nbytes for it in self.items) / 2 ** 30:.2f} GB)")

    def pos(self, npz_channels):
        """positions of the requested npz channels inside the cached array"""
        return [self.channels.index(c) for c in npz_channels]

    def qc(self, idx, name):
        box = np.array([self.items[i]["box"] for i in idx if not self.items[i]["fallback"]])
        ext = np.array([self.items[i]["brain_ext"] for i in idx])
        fb = [i for i in idx if self.items[i]["fallback"]]
        if len(box):
            over = (box > np.array(PATCH)).mean(0)
            log(f"   QC {name}: tumour box median {np.median(box, 0).astype(int).tolist()} "
                f"(p90 {np.percentile(box, 90, 0).astype(int).tolist()}); larger than the "
                f"{list(PATCH)} input per axis: {np.round(over * 100, 1).tolist()} % of cases")
        log(f"   QC {name}: brain extent median per array axis "
            f"{np.median(ext, 0).astype(int).tolist()}; no usable mask: {len(fb)}")
        return np.median(ext, 0), fb


def place(shape, rng=None):
    """Lower corner of the input window per axis — DataLoader3D.generate_train_batch [C]:
    VOI ≤ input → centred zero padding. The authors write lb = -need // 2, which Python
    reads as (-need) // 2, with ub = -(need // 2): for an odd padding amount the
    training loader picks either split at random (1-voxel jitter), for an even amount
    it is exact. VOI > input → random crop position during training.
    Evaluation (rng None): padding floor before / ceil after, centred crop."""
    lbs = []
    for s, p in zip(shape, PATCH):
        if s <= p:
            need = p - s
            lo, hi = (-need) // 2, -(need // 2)
            lbs.append(int(rng.integers(lo, hi + 1)) if rng is not None else hi)
        else:
            lbs.append(int(rng.integers(0, s - p + 1)) if rng is not None else (s - p) // 2)
    return lbs


def extract(x, lbs):
    """(C, d, h, w) crop → (C, *PATCH) window at lbs, zeros outside the VOI."""
    out = np.zeros((x.shape[0],) + PATCH, np.float16)
    src, dst = [], []
    for s, p, lb in zip(x.shape[1:], PATCH, lbs):
        s0, s1 = max(0, lb), min(s, lb + p)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lb, s0 - lb + (s1 - s0)))
    out[(slice(None),) + tuple(dst)] = x[(slice(None),) + tuple(src)]
    return out


# ═════════════════════════════════════════════════════════════════════════════
# C. NETWORK — multitaskmodel1.py (ResNet-10, MedicalNet layout), classification part
# ═════════════════════════════════════════════════════════════════════════════
def conv3x3x3(cin, cout, stride=1, dilation=1):
    return nn.Conv3d(cin, cout, kernel_size=3, dilation=dilation, stride=stride,
                     padding=dilation, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3x3(inplanes, planes, stride=stride, dilation=dilation)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes, dilation=dilation)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.relu(out + residual)


class WuMDL(nn.Module):
    """3D ResNet-10 [1,1,1,1] with dilated layer3/4 and three FC heads (fc1 IDH,
    fc2 1p/19q, fc3 grade). The prognosis branch (osp/osp1) is not built — it is
    trained afterwards with these layers frozen and cannot change their outputs."""

    def __init__(self, in_ch=2, num_classes=2):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv3d(in_ch, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3),
                               bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)
        self.layer1 = self._make_layer(64, 1)
        self.layer2 = self._make_layer(128, 1, stride=2)
        self.layer3 = self._make_layer(256, 1, stride=1, dilation=2)
        self.layer4 = self._make_layer(512, 1, stride=1, dilation=4)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc1 = nn.Linear(512, num_classes)            # IDH
        self.fc2 = nn.Linear(512, num_classes)            # 1p/19q
        self.fc3 = nn.Linear(512, num_classes)            # grade II/III vs IV
        for m in self.modules():                          # [P][C] Kaiming normal, fan_out
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:        # shortcut type B
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride=stride, dilation=dilation,
                             downsample=downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        f = self.avgpool(x).view(x.size(0), -1)           # 512 shared deep features
        # NOTE: the released forward detaches fc1 (prognosis-stage code); not here (Eq. 3)
        return {"idh": self.fc1(f), "codel": self.fc2(f), "grade": self.fc3(f)}, f


# ═════════════════════════════════════════════════════════════════════════════
# D. ONLINE AUGMENTATION ON THE GPU — nnU-Net v1 get_default_augmentation as set up
#    by NetTrainer.setup_DA_params: SpatialTransform (elastic → rotation → scaling
#    about the patch centre, constant 0 border) → GammaTransform → MirrorTransform
# ═════════════════════════════════════════════════════════════════════════════
def _pair(s):
    a, b = (float(v) for v in s.split(","))
    return a, b


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class GPUAug:
    def __init__(self, device):
        self.dev = device
        self.rot = args.rot_deg / 360 * 2 * math.pi
        self.scale = _pair(args.scale_range)
        self.alpha = _pair(args.elastic_alpha)
        self.sigma = _pair(args.elastic_sigma)
        self.gamma = _pair(args.gamma_range)
        self.do_el = not args.no_elastic
        g = [torch.arange(p, dtype=torch.float32) - (p - 1) / 2 for p in PATCH]
        self.base = torch.stack(torch.meshgrid(*g, indexing="ij")).to(device)  # (3, D, H, W)
        self.ctr = torch.tensor([(p - 1) / 2 for p in PATCH], device=device).view(3, 1, 1, 1)
        self.half = torch.tensor([(p - 1) / 2 for p in PATCH], device=device).view(3, 1, 1, 1)

    def _blur(self, v, sigma):
        """scipy.ndimage.gaussian_filter(mode='constant', truncate=4) on each of the
        three displacement components, separable."""
        r = int(4 * sigma + 0.5)
        k = torch.arange(-r, r + 1, dtype=torch.float32, device=self.dev)
        k = torch.exp(-0.5 * (k / sigma) ** 2)
        k = k / k.sum()
        v = v.unsqueeze(1)                                   # (3, 1, D, H, W)
        v = F.conv3d(v, k.view(1, 1, -1, 1, 1), padding=(r, 0, 0))
        v = F.conv3d(v, k.view(1, 1, 1, -1, 1), padding=(0, r, 0))
        v = F.conv3d(v, k.view(1, 1, 1, 1, -1), padding=(0, 0, r))
        return v.squeeze(1)

    def spatial(self, xb, rng, gen):
        """augment_spatial: same output size, patch centre = data centre (random_crop
        False). Per sample: elastic p_el, rotation p_rot (all three axes), scaling p_scale."""
        out = xb
        for b in range(xb.shape[0]):
            do_el = self.do_el and rng.uniform() < args.p_elastic
            do_rot = rng.uniform() < args.p_rot
            do_sc = rng.uniform() < args.p_scale
            if not (do_el or do_rot or do_sc):
                continue
            coords = self.base
            if do_el:
                a, s = rng.uniform(*self.alpha), rng.uniform(*self.sigma)
                noise = torch.rand((3,) + PATCH, generator=gen, device=self.dev) * 2 - 1
                coords = coords + self._blur(noise, s) * a
            if do_rot:
                ax, ay, az = (rng.uniform(-self.rot, self.rot) for _ in range(3))
                m = np.eye(3) @ _rot_x(ax) @ _rot_y(ay) @ _rot_z(az)   # rotate_coords_3d
                m = torch.tensor(m, dtype=torch.float32, device=self.dev)
                coords = (coords.reshape(3, -1).T @ m).T.reshape(coords.shape)
            if do_sc:
                lo, hi = self.scale
                sc = rng.uniform(lo, 1) if (rng.random() < 0.5 and lo < 1) else \
                    rng.uniform(max(lo, 1), hi)
                coords = coords * sc
            # voxel coordinates → grid_sample's normalised (x=W, y=H, z=D) order
            norm = (coords + self.ctr) / self.half - 1
            grid = norm.flip(0).permute(1, 2, 3, 0).unsqueeze(0)
            if out is xb:
                out = xb.clone()
            out[b:b + 1] = F.grid_sample(xb[b:b + 1], grid, mode="bilinear",
                                         padding_mode="zeros", align_corners=True)
        return out

    def gamma_tf(self, xb, rng):
        """GammaTransform(gamma_range, invert False, per_channel True, retain_stats
        True, p_per_sample p_gamma)."""
        lo, hi = self.gamma
        for b in range(xb.shape[0]):
            if rng.uniform() >= args.p_gamma:
                continue
            for c in range(xb.shape[1]):
                v = xb[b, c]
                mn, sd = v.mean(), v.std(unbiased=False)
                g = rng.uniform(lo, 1) if (rng.random() < 0.5 and lo < 1) else \
                    rng.uniform(max(lo, 1), hi)
                vmin = v.min()
                rnge = v.max() - vmin
                v = torch.pow((v - vmin) / (rnge + 1e-7), g) * (rnge + 1e-7) + vmin
                v = v - v.mean()
                v = v / (v.std(unbiased=False) + 1e-8) * sd + mn
                xb[b, c] = v
        return xb

    def mirror(self, xb, rng):
        """MirrorTransform(axes (0, 1, 2)): each axis flipped with p 0.5, per sample."""
        for b in range(xb.shape[0]):
            dims = [2 + a for a in range(3) if rng.uniform() < 0.5]
            if dims:
                xb[b] = torch.flip(xb[b:b + 1], dims)[0]
        return xb

    def __call__(self, xb, rng, gen):
        xb = self.spatial(xb, rng, gen)
        if not args.no_gamma:
            xb = self.gamma_tf(xb, rng)
        if not args.no_mirror:
            xb = self.mirror(xb, rng)
        return xb


# ═════════════════════════════════════════════════════════════════════════════
# E. METRICS
# ═════════════════════════════════════════════════════════════════════════════
def _ranks(P):
    from scipy.stats import rankdata
    # float64: recent SciPy returns float32 ranks for float32 input; AUCs of two models
    # computed in different precisions would then differ by ~1e-8 when they are equal,
    # which moves exact ties in the paired bootstrap p-values
    return rankdata(np.asarray(P, dtype=np.float64), axis=-1)


def auc_rows(y, P):
    """AUC of each row of P (k, n) against binary y (n,), ties averaged (= sklearn)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.full(np.atleast_2d(P).shape[0], np.nan)
    R = _ranks(np.atleast_2d(P))
    return (R[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, p):
    return float(auc_rows(y, np.asarray(p)[None])[0])


def boot_auc(y, p, n_boot, seed, stratified=False):
    """Percentile bootstrap CI of the AUC; plain (lock, as in our pooled script) or
    class-stratified (external, as in run_external_ucsf.py)."""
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
    I = np.stack(idx)                                   # all resamples at once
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
    """aucs: dict combo → AUC. The summary numbers every comparison table uses."""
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


def paired_contrast(y, PA, PB, n_boot, seed):
    """ΔAUC = A − B for every subset and the aggregates; class-stratified paired
    bootstrap (both models scored on the same resampled patients).
    PA, PB: (15, n) in COMBO_KEYS order."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    groups = {"ALL4": ["1111"], "Mean15": COMBO_KEYS, "with_T1ce(8)": WITH_T1CE,
              "without_T1ce(7)": WITHOUT_T1CE, "drop_one(4)": DROP_ONE}
    gi = {g: [COMBO_KEYS.index(k) for k in ks] for g, ks in groups.items()}

    def stats(ii):
        a, b = auc_rows(y[ii], PA[:, ii]), auc_rows(y[ii], PB[:, ii])
        d = a - b
        return a, b, d, {g: float(np.mean(d[ix])) for g, ix in gi.items()}

    a0, b0, d0, g0 = stats(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    D, G = [], {g: [] for g in groups}
    for _ in range(n_boot):
        ii = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        _, _, d, g = stats(ii)
        D.append(d)
        for k in groups:
            G[k].append(g[k])
    D = np.array(D)
    rows = []

    def row(name, obs, dist, a=np.nan, b=np.nan):
        dist = np.asarray(dist)
        p_one = (1 + np.sum(dist <= 0)) / (1 + len(dist))            # H1: A > B
        p_two = min(1.0, 2 * min((1 + np.sum(dist <= 0)), (1 + np.sum(dist >= 0)))
                    / (1 + len(dist)))
        return {"contrast": name, "auc_a": a, "auc_b": b, "delta": float(obs),
                "lo": float(np.percentile(dist, 2.5)), "hi": float(np.percentile(dist, 97.5)),
                "p_one_sided_a_gt_b": float(p_one), "p_two_sided": float(p_two)}

    for k, c in enumerate(COMBO_KEYS):
        rows.append({"subset": c, "mods": MODS_LABEL[c],
                     **row(c, d0[k], D[:, k], float(a0[k]), float(b0[k]))})
    for g in groups:
        ix = gi[g]
        rows.append({"subset": g, "mods": g,
                     **row(g, g0[g], G[g], float(np.mean(a0[ix])), float(np.mean(b0[ix])))})
    return rows


# ═════════════════════════════════════════════════════════════════════════════
# F. PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict(model, cache, idx, arm, combos=COMBO_KEYS):
    """P(class 1) per task for patients idx at each sequence subset. Absent input
    sequences are zero-filled; every distinct input pattern is run once."""
    model.eval()
    ch = ARMS[arm]["ch"]
    pos = cache.pos(ch)
    pats = {}
    for c in combos:
        pats.setdefault(tuple(int(c[k]) for k in ch), []).append(c)
    res = {c: {t: np.zeros(len(idx), np.float32) for t in TASK_ORDER} for c in combos}
    bs = max(1, args.batch)
    for b0 in range(0, len(idx), bs):
        sel = list(idx[b0:b0 + bs])
        xb = np.stack([extract(cache.items[i]["x"][pos],
                               place(cache.items[i]["x"].shape[1:], None)) for i in sel])
        xt = torch.from_numpy(xb).to(DEV).float()
        for pat, cs in pats.items():
            mask = torch.tensor(pat, dtype=xt.dtype, device=DEV).view(1, -1, 1, 1, 1)
            with autocast():
                out, _ = model(xt * mask)
            for t in TASK_ORDER:
                p = F.softmax(out[t].float(), 1)[:, 1].cpu().numpy()
                for c in cs:
                    res[c][t][b0:b0 + len(sel)] = p
    return res


# ═════════════════════════════════════════════════════════════════════════════
# G. TRAINING
# ═════════════════════════════════════════════════════════════════════════════
class Ctx:
    """shared state of a run"""


def arm_config(ctx, arm):
    """Everything that must be identical when a training run is resumed."""
    return {"version": "1", "arm": arm, "ch": ARMS[arm]["ch"], "md": ARMS[arm]["md"],
            "patch": list(PATCH), "epochs": args.epochs, "iters": args.iters_per_epoch,
            "batch": args.batch, "lr": args.lr, "momentum": args.momentum,
            "wd": args.weight_decay, "voi_mode": args.voi_mode, "voi_margin": args.voi_margin,
            "min_voi_vox": args.min_voi_vox, "elastic": not args.no_elastic,
            "gamma": not args.no_gamma, "mirror": not args.no_mirror,
            "p": [args.p_rot, args.p_scale, args.p_elastic, args.p_gamma],
            "ranges": [args.rot_deg, args.scale_range, args.elastic_alpha, args.elastic_sigma,
                       args.gamma_range], "md_p": args.md_p, "seed": args.seed,
            "train_sha": ctx.train_sha, "val_sha": ctx.val_sha, "lock_sha": ctx.lock_sha,
            "tasks": ctx.task_cols}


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
    return args.val_every if args.val_every > 0 else (2 if ARMS[arm]["md"] else 1)


def val_criterion(model, ctx, arm):
    """paper: mean task AUC with both inputs (the published operating condition);
    adaptation arms: mean task AUC over the 15 subsets."""
    combos = COMBO_KEYS if ARMS[arm]["md"] else ["1111"]
    pr = predict(model, ctx.cache, ctx.val_idx, arm, combos)
    per = {}
    for t in ctx.tasks:
        yv = ctx.y[t][ctx.val_idx]
        m = yv >= 0
        if m.sum() >= 5 and len(np.unique(yv[m])) == 2:
            per[t] = float(np.mean([auc(yv[m], pr[c][t][m]) for c in combos]))
    return (float(np.mean(list(per.values()))) if per else float("nan")), per


def train_arm(ctx, arm):
    adir = os.path.join(args.out, arm)
    os.makedirs(adir, exist_ok=True)
    guard_config(adir, arm_config(ctx, arm))
    final_p, last_p, best_p = (os.path.join(adir, f) for f in ("final.pt", "last.pt", "best.pt"))
    if os.path.exists(final_p):
        log(f"[train] {arm}: finished earlier ({final_p}) — skipped")
        return True
    cfg = ARMS[arm]
    k_arm = list(ARMS).index(arm)
    seed_all(args.seed + 100 * k_arm)
    model = WuMDL(in_ch=len(cfg["ch"])).to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          nesterov=True, weight_decay=args.weight_decay)
    scaler = make_scaler()
    aug = GPUAug(DEV)
    rng = np.random.default_rng(args.seed + 100 * k_arm)       # batch keys, augmentation
    rng_load = np.random.default_rng(args.seed + 100 * k_arm + 1)   # crop positions (loader
    #                                    thread; a Generator must not be shared across threads)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(args.seed + 100 * k_arm)                    # elastic noise fields
    start, ma, best_ma, best_ep, hist = 0, None, -np.inf, 0, []
    if os.path.exists(last_p):
        ck = load_pt(last_p)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["np_rng"]
        rng_load.bit_generator.state = ck["np_rng_load"]
        gen.set_state(ck["gen"])
        start, ma, best_ma, best_ep, hist = (ck["epoch"], ck["ma"], ck["best_ma"],
                                             ck["best_epoch"], ck["history"])
        log(f"[train] {arm}: resumed at epoch {start}/{args.epochs} "
            f"(best validation MA {best_ma:.4f} at epoch {best_ep})")
    pos = ctx.cache.pos(cfg["ch"])
    pats = [p for p in itertools.product((0, 1), repeat=len(cfg["ch"])) if any(p)]
    tr = np.array(ctx.train_idx)
    every = val_every(arm)
    alpha = args.ma_alpha ** every            # same smoothing time constant per epoch
    yt_all = {t: torch.tensor(ctx.y.get(t, -np.ones(len(ctx.ids), int)), dtype=torch.long)
              for t in TASK_ORDER}
    log(f"[train] {arm}: {cfg['desc']}; {len(tr)} training patients, epochs {args.epochs} × "
        f"{args.iters_per_epoch} iterations × batch {args.batch}; validation every {every}")

    def batch(keys):                     # runs in the loader thread → rng_load only
        return np.stack([extract(ctx.cache.items[i]["x"][pos],
                                 place(ctx.cache.items[i]["x"].shape[1:], rng_load))
                         for i in keys])

    pool = ThreadPoolExecutor(1)
    for ep in range(start, args.epochs):
        model.train()
        t_ep = time.time()
        losses = {t: [] for t in TASK_ORDER}
        tot = []
        keys_ep = [rng.choice(tr, args.batch, replace=True) for _ in range(args.iters_per_epoch)]
        fut = pool.submit(batch, keys_ep[0])
        for it in range(args.iters_per_epoch):
            xb = fut.result()
            if it + 1 < args.iters_per_epoch:                  # prepare the next batch meanwhile
                fut = pool.submit(batch, keys_ep[it + 1])
            xt = torch.from_numpy(xb).to(DEV, non_blocking=True).float()
            xt = aug(xt, rng, gen)
            if cfg["md"]:                                       # adaptation arms only
                pm = np.ones((len(xt), len(cfg["ch"])), np.float32)
                for b in range(len(xt)):
                    if rng.uniform() < args.md_p:
                        pm[b] = pats[int(rng.integers(len(pats)))]
                xt = xt * torch.from_numpy(pm).to(DEV).view(len(xt), -1, 1, 1, 1)
            keys = keys_ep[it]
            with autocast():
                out, _ = model(xt)
            loss = torch.zeros((), device=DEV)
            for t in ctx.tasks:                                 # Eq. 3, masked labels
                yb = yt_all[t][keys].to(DEV)
                m = yb >= 0
                if m.any():
                    lt = F.cross_entropy(out[t][m].float(), yb[m])
                    loss = loss + lt
                    losses[t].append(float(lt.detach()))
            if not loss.requires_grad:
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot.append(float(loss.detach()))
        rec = {"epoch": ep + 1, "loss": float(np.mean(tot)) if tot else np.nan,
               **{f"loss_{t}": float(np.mean(v)) if v else np.nan for t, v in losses.items()},
               "sec": time.time() - t_ep}
        if not np.isfinite(rec["loss"]):
            log(f"[warn] {arm} epoch {ep + 1}: non-finite training loss")
        if (ep + 1) % every == 0 or ep + 1 == args.epochs:
            crit, per = val_criterion(model, ctx, arm)
            if np.isfinite(crit):
                ma = crit if ma is None else alpha * ma + (1 - alpha) * crit
                rec.update({"val_crit": crit, "val_ma": ma,
                            **{f"val_{t}": v for t, v in per.items()}})
                if ma > best_ma:
                    best_ma, best_ep = ma, ep + 1
                    save_pt(best_p, model=model.state_dict(), epoch=ep + 1, ma=ma, crit=crit)
                    rec["best"] = 1
        hist.append(rec)
        save_pt(last_p, model=model.state_dict(), opt=opt.state_dict(),
                scaler=scaler.state_dict(), np_rng=rng.bit_generator.state,
                np_rng_load=rng_load.bit_generator.state, gen=gen.get_state(),
                epoch=ep + 1, ma=ma, best_ma=best_ma, best_epoch=best_ep, history=hist)
        pd.DataFrame(hist).to_csv(os.path.join(adir, "history.csv"), index=False)
        if (ep + 1) % 10 == 0 or ep == start or rec.get("best"):
            # (strings built first: nested quotes in f-strings fail before Python 3.12)
            vt = " ".join("%s %.3f" % (t, rec["val_" + t]) for t in ctx.tasks
                          if "val_" + t in rec)
            lt = " ".join("%s %.3f" % (t, rec["loss_" + t]) for t in ctx.tasks)
            ma_s = "%.3f" % ma if ma is not None else "nan"
            log(f"[train] {arm} ep {ep + 1:>3}/{args.epochs}  loss {rec['loss']:.3f} ({lt})  "
                f"{rec['sec']:.0f} s  val[{vt}] MA {ma_s}" + ("  *best" if rec.get("best") else ""))
        SESSION["epochs"] += 1
        if session_over() and ep + 1 < args.epochs:
            log(f"[train] {arm}: session limit reached after epoch {ep + 1} — saved {last_p}. "
                f"Attach this output and rerun the same command with --resume-from.")
            pool.shutdown()
            return False
    pool.shutdown()
    save_pt(final_p, model=model.state_dict(), epoch=args.epochs)
    if not os.path.exists(best_p):                              # no validation possible
        shutil.copy(final_p, best_p)
    log(f"[train] {arm}: done; best validation MA {best_ma:.4f} at epoch {best_ep}")
    return True


# ═════════════════════════════════════════════════════════════════════════════
# H. INTERNAL (LOCK) EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
def arm_label(arm, ck):
    return f"wu_{arm}" + ("" if ck == "best" else "_final")


def load_model(arm, ck):
    p = os.path.join(args.out, arm, f"{ck}.pt")
    if not os.path.exists(p):
        return None, None
    pl = load_pt(p)
    m = WuMDL(in_ch=len(ARMS[arm]["ch"])).to(DEV)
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


def summary_table(res, extra_cols=()):
    out = []
    for keys, r in res.groupby(["arm", "set", "task"] + list(extra_cols), sort=False):
        arm_l, st, t = keys[:3]
        r = r.set_index("combo")
        arm = next(a for a in ARMS if arm_l in (f"wu_{a}", f"wu_{a}_final"))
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
                    "mean_with_input": ag["mean_with_input"], "n_no_input": ag["n_no_input"],
                    "worst_subset": MODS_LABEL[worst], "worst_auc": float(r.auc.min()),
                    "all4_bacc": float(a4.bacc) if a4 is not None else np.nan})
        out.append(rec)
    return pd.DataFrame(out)


def evaluate(ctx):
    rows, val_rows, thr_all = [], [], {}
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
        for ck in ("best", "final"):
            model, ep = load_model(arm, ck)
            if model is None:
                continue
            label = arm_label(arm, ck)
            log(f"[eval] {label} (epoch {ep}): validation + lock, 15 subsets")
            vp = predict(model, ctx.cache, ctx.val_idx, arm)
            lp = predict(model, ctx.cache, ctx.lock_idx, arm)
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
            pd.DataFrame([{"pid": ctx.ids[i], "site": "EGD" if ctx.site[i] == 0 else "UTSW",
                           "combo": c, "mods": MODS_LABEL[c], "task": t,
                           "y": int(ctx.y[t][i]), "prob": float(lp[c][t][j])}
                          for c in COMBO_KEYS for t in ctx.tasks
                          for j, i in enumerate(ctx.lock_idx)]
                         ).to_csv(os.path.join(args.out, f"wu_probs_{label}_lock.csv"), index=False)
            write_json(p_thr, thr_all)
            res = pd.DataFrame(rows)
            res.to_csv(os.path.join(args.out, "wu_lock_all_subsets.csv"), index=False)
            summary_table(res).to_csv(os.path.join(args.out, "wu_summary.csv"), index=False)
            pd.DataFrame(val_rows).to_csv(os.path.join(args.out, "wu_val_probs.csv"), index=False)
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
    if rows:
        report_lock(pd.DataFrame(rows))


def report_lock(res):
    pd.set_option("display.width", 220)
    summ = summary_table(res)
    print("\n" + "=" * 110)
    print("  LOCK — Wu et al. MDL re-implementation (AUC; thresholds = validation Youden)")
    print("=" * 110)
    for st in ("lock", "lock_EGD", "lock_UTSW"):
        s = summ[summ.set == st]
        if s.empty:
            continue
        print(f"\n  {st}")
        print(s[["arm", "task", "n", "n_pos", "all4_auc", "all4_ci", "drop_one_mean", "mean15",
                 "with_t1ce_mean", "without_t1ce_mean", "mean_with_input", "n_no_input",
                 "worst_subset", "worst_auc"]].round(3).to_string(index=False))
    print("\n  Published (their data and masks; context only, not a comparison):")
    for k, v in PUBLISHED.items():
        print(f"    {k:<24} IDH {v['idh']:.3f}  1p/19q {v['codel']:.3f}  grade {v['grade']:.3f}")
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
    order = [arm_label(a, ck) for a in ARM_LIST for ck in ("best", "final")]
    cols = [c for c in order if c in m.columns] + ["ours_deep"]
    agg = []
    for t, r in m.groupby("task", sort=False):
        r = r.set_index("combo")
        for name, keys in (("Mean15", COMBO_KEYS), ("with T1ce (8)", WITH_T1CE),
                           ("without T1ce (7)", WITHOUT_T1CE), ("drop-one (4)", DROP_ONE)):
            agg.append({"task": t, "combo": name, "mods": name,
                        **{c: float(r.loc[r.index.intersection(keys), c].mean()) for c in cols}})
    m = pd.concat([m, pd.DataFrame(agg)], ignore_index=True)
    m = m[["task", "combo", "mods"] + cols]
    m.to_csv(os.path.join(args.out, "wu_vs_ours.csv"), index=False)
    print("\n  Lock AUC — Wu arms vs our deep arm (same patients, same subsets)")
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
        log("[compare] --ours-probs (deep_lock_probs.csv) not given — paired lock test skipped. "
            "It is written by run_pooled_locked_full.py versions that save per-patient "
            "probabilities.")
        return
    o = pd.read_csv(args.ours_probs, dtype={"pid": str, "combo": str})
    o["combo"] = o.combo.str.zfill(4)
    rows = []
    for arm in ARM_LIST:
        for ck in ("best", "final"):
            label = arm_label(arm, ck)
            fp = os.path.join(args.out, f"wu_probs_{label}_lock.csv")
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
                    raise SystemExit(f"  STOP: labels differ between our and Wu's probability "
                                     f"files for task {t} (e.g. {bad[:3]}) — not the same cohort.")
                if set(wt.pid) != set(ot.pid):
                    log(f"[compare] {t}: patient sets differ (Wu {wt.pid.nunique()}, ours "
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
                    log(f"[compare] {t} vs {label}: one class only among labelled lock "
                        f"patients — skipped")
                    continue
                PA = np.stack([ot[ot.combo == c].set_index("pid").prob.loc[pids].values
                               for c in COMBO_KEYS])
                PB = np.stack([wt[wt.combo == c].set_index("pid").prob.loc[pids].values
                               for c in COMBO_KEYS])
                for r in paired_contrast(y, PA, PB, args.n_boot, args.seed):
                    rows.append({"task": t, "a": "ours_deep", "b": label, "n": len(y),
                                 "n_pos": int(y.sum()), **r})
    if not rows:
        log("[compare] no Wu probability files found in --out — run eval first")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "wu_paired_vs_ours_lock.csv"), index=False)
    print("\n  Paired ΔAUC on the lock: ours − Wu (class-stratified bootstrap, "
          f"{args.n_boot} resamples; best-validation checkpoints, every row in the CSV)")
    s = df[df.subset.isin(["ALL4", "Mean15", "with_T1ce(8)", "without_T1ce(7)", "drop_one(4)"])
           & ~df.b.str.endswith("_final")]
    print(s[["task", "b", "subset", "auc_a", "auc_b", "delta", "lo", "hi",
             "p_one_sided_a_gt_b", "p_two_sided"]].round(4).to_string(index=False))
    log(f"[compare] → {args.out}/wu_paired_vs_ours_lock.csv")


# ═════════════════════════════════════════════════════════════════════════════
# J. EXTERNAL COHORT (UCSF-PDGM) — independent of the EGD/UTSW data
# ═════════════════════════════════════════════════════════════════════════════
def run_external():
    d = args.external_dir
    if not d:
        raise SystemExit("  STOP: --stages external needs --external-dir")
    p_thr, p_tasks = (os.path.join(args.out, f) for f in ("thresholds.json", "tasks.json"))
    for p in (p_thr, p_tasks):
        if not os.path.exists(p):
            raise SystemExit(f"  STOP: {p} missing — run the eval stage (internal validation "
                             f"thresholds) first, and pass that output with --resume-from.")
    with open(p_thr) as f:
        thr_all = json.load(f)
    with open(p_tasks) as f:
        task_cols = json.load(f)
    lab = pd.read_csv(os.path.join(d, "labels.csv"),
                      dtype={"patient_id": str, "brats21_id": str})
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
        name = f"{name}_{args.codel_col}"          # sensitivity files never overwrite primary
        args.ext_name = name
    log(f"[external] {name}: {len(ids)} patients (labels.csv ∩ npz) — sorted ids, the order "
        f"of ucsf_build_cache.py")
    for t in TASK_ORDER:
        if t in y:
            v = y[t][y[t] >= 0]
            cnt = np.bincount(v, minlength=2).tolist()
            flag = "  [minority < 25 → exploratory]" if min(cnt) < 25 else ""
            log(f"   {t:<6} col={cols[t]:<16} labelled {len(v):>4} counts {cnt}{flag}")
    log(f"   subgroups: tumour_in_crop {int(subgroups['tumour_in_crop'].sum())}, "
        f"not_brats21 {int(subgroups['not_brats21'].sum())}")
    chans = sorted({c for a in ARM_LIST for c in ARMS[a]["ch"]})
    cache = VOICache([case_path(d, p) for p in ids], chans, name)
    _, fb = cache.qc(range(len(ids)), name)
    if fb:
        log(f"   {len(fb)} patients without a usable mask are scored with a brain-centred "
            f"window: {[ids[i] for i in fb][:10]}")

    ours = None
    if args.ours_ext_pred:
        ours = pd.read_csv(args.ours_ext_pred, dtype={"patient_id": str, "combo": str})
        ours["combo"] = ours.combo.astype(str)
        ours.loc[ours.combo.str.fullmatch(r"\d{1,4}"), "combo"] = \
            ours.loc[ours.combo.str.fullmatch(r"\d{1,4}"), "combo"].str.zfill(4)
        miss = set(ids) - set(ours.patient_id)
        extra = set(ours.patient_id) - set(ids)
        log(f"   our predictions: {ours.patient_id.nunique()} patients "
            f"({len(miss)} of Wu's missing there, {len(extra)} extra) — paired tests use "
            f"the intersection")

    rows, pred_rows, con_rows = [], [], []
    all_idx = list(range(len(ids)))
    for arm in ARM_LIST:
        for ck in ("best", "final"):
            label = arm_label(arm, ck)
            if label not in thr_all:
                log(f"[external] {label}: no thresholds in thresholds.json — skipped")
                continue
            model, ep = load_model(arm, ck)
            if model is None:
                continue
            log(f"[external] {label} (epoch {ep}) on {name}, 15 subsets")
            px = predict(model, cache, all_idx, arm)
            thr = thr_all[label]["thr"]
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
                # paired contrasts, subgroup "all": ours − Wu and Wu − age_only
                if ours is not None:
                    ot = ours[ours.task == t]
                    have_p = set(ot.patient_id)
                    m = y[t] >= 0
                    ix = [i for i in np.where(m)[0] if ids[i] in have_p]
                    pid_ok = [ids[i] for i in ix]
                    if len(pid_ok) >= 10:
                        yy = y[t][ix]
                        if len(np.unique(yy)) == 2:
                            PW = np.stack([px[c][t][ix] for c in COMBO_KEYS])
                            have_c = set(ot.combo)
                            if all(c in have_c for c in COMBO_KEYS):
                                PO = np.stack([ot[ot.combo == c].set_index("patient_id")
                                               .prob.loc[pid_ok].values for c in COMBO_KEYS])
                                for r in paired_contrast(yy, PO, PW, args.n_boot, args.seed):
                                    con_rows.append({"task": t, "a": "ours_deep", "b": label,
                                                     "n": len(yy), "n_pos": int(yy.sum()), **r})
                            if "age_only" in have_c:
                                pa = ot[ot.combo == "age_only"].set_index("patient_id") \
                                    .prob.loc[pid_ok].values
                                PA = np.repeat(pa[None], len(COMBO_KEYS), 0)
                                for r in paired_contrast(yy, PW, PA, args.n_boot, args.seed):
                                    if r["subset"] in ("ALL4", "Mean15"):
                                        con_rows.append({"task": t, "a": label, "b": "age_only",
                                                         "n": len(yy), "n_pos": int(yy.sum()),
                                                         **r})
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(os.path.join(args.out, f"wu_{name}_metrics.csv"),
                                      index=False)
            pd.DataFrame(pred_rows, columns=["patient_id", "arm", "task", "combo", "prob"]) \
                .to_csv(os.path.join(args.out, f"wu_{name}_predictions.csv"), index=False)
            if con_rows:
                pd.DataFrame(con_rows).to_csv(os.path.join(args.out, f"wu_{name}_contrasts.csv"),
                                              index=False)
    if not rows:
        log("[external] nothing evaluated")
        return
    res = pd.DataFrame(rows)
    summ = summary_table(res, extra_cols=("subgroup",))
    summ.to_csv(os.path.join(args.out, f"wu_{name}_summary.csv"), index=False)
    report_external(res, summ, pd.DataFrame(con_rows), ours, y, ids, cols)


def report_external(res, summ, con, ours, y, ids, cols):
    name = args.ext_name
    pd.set_option("display.width", 220)
    print("\n" + "=" * 110)
    print(f"  EXTERNAL {name.upper()} — Wu et al. re-implementation trained on pooled EGD + UTSW "
          f"dev, thresholds from internal validation")
    print("=" * 110)
    for sg in ("all", "tumour_in_crop", "not_brats21"):
        s = summ[summ.subgroup == sg]
        if len(s):
            print(f"\n  subgroup {sg}")
            print(s[["arm", "task", "n", "n_pos", "all4_auc", "all4_ci", "drop_one_mean",
                     "mean15", "with_t1ce_mean", "without_t1ce_mean", "mean_with_input",
                     "worst_subset", "worst_auc"]].round(3).to_string(index=False))
    if ours is not None:
        print(f"\n  Our model on the same patients (from {os.path.basename(args.ours_ext_pred)}):")
        for t in TASK_ORDER:
            if t not in y:
                continue
            ot = ours[ours.task == t]
            have_p = set(ot.patient_id)
            ix = [i for i in np.where(y[t] >= 0)[0] if ids[i] in have_p]
            pid = [ids[i] for i in ix]
            if not pid:
                continue
            yy = y[t][ix]
            a = {c: auc(yy, ot[ot.combo == c].set_index("patient_id").prob.loc[pid].values)
                 for c in COMBO_KEYS if c in set(ot.combo)}
            ag = aggregate(a)
            age = ""
            if "age_only" in set(ot.combo):
                pa = ot[ot.combo == "age_only"].set_index("patient_id").prob.loc[pid].values
                age = "  age_only %.3f" % auc(yy, pa)
            print(f"    {t:<6} n={len(pid):>4}  ALL4 {ag['all4']:.3f}  Mean15 {ag['mean15']:.3f}"
                  f"  with T1ce {ag['with_t1ce_mean']:.3f}  without T1ce "
                  f"{ag['without_t1ce_mean']:.3f}{age}")
    if len(con):
        print("\n  Paired ΔAUC (class-stratified bootstrap): ours − Wu, Wu − age_only "
              "(best-validation checkpoints; every row in the _contrasts.csv)")
        s = con[con.subset.isin(["ALL4", "Mean15", "with_T1ce(8)", "without_T1ce(7)"])
                & ~con.a.str.endswith("_final") & ~con.b.str.endswith("_final")]
        print(s[["task", "a", "b", "subset", "auc_a", "auc_b", "delta", "lo", "hi",
                 "p_one_sided_a_gt_b", "p_two_sided"]].round(4).to_string(index=False))
    print(f"\n  Published Wu et al. on UCSF-PDGM (EVC2, n=410, their training data, "
          f"mmFormer/pre-existing masks): IDH 0.903, 1p/19q 0.894, grade 0.875 — context only.")
    print(f"  1p/19q column: {cols.get('codel')}")
    log(f"[external] → {args.out}/wu_{name}_metrics.csv, _summary.csv, _predictions.csv"
        + (", _contrasts.csv" if len(con) else ""))


# ═════════════════════════════════════════════════════════════════════════════
# K. BENCHMARK
# ═════════════════════════════════════════════════════════════════════════════
def benchmark():
    log(f"[benchmark] device {DEV} ({torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'cpu'}), "
        f"AMP {AMP}, input {PATCH}, batch {args.batch}")
    aug = GPUAug(DEV)
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(0)
    for arm in ARM_LIST:
        nch = len(ARMS[arm]["ch"])
        model = WuMDL(nch).to(DEV)
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                              nesterov=True, weight_decay=args.weight_decay)
        scaler = make_scaler()
        x = torch.randn((args.batch, nch) + PATCH, device=DEV)
        y = torch.randint(0, 2, (args.batch,), device=DEV)
        if DEV.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def step():
            xb = aug(x.clone(), rng, gen)
            with autocast():
                out, _ = model(xb)
            loss = sum(F.cross_entropy(out[t].float(), y) for t in TASK_ORDER)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        for _ in range(3):
            step()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        n = 10
        for _ in range(n):
            step()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t_it = (time.time() - t0) / n
        model.eval()
        with torch.no_grad():
            t0 = time.time()
            for _ in range(3):
                with autocast():
                    model(x)
            if DEV.type == "cuda":
                torch.cuda.synchronize()
        t_fwd = (time.time() - t0) / 3
        n_val_pass = (15 if ARMS[arm]["md"] else 1) * 62      # ~61 validation patients
        n_eval = args.epochs // val_every(arm)
        h = (args.epochs * args.iters_per_epoch * t_it
             + n_eval * math.ceil(n_val_pass / args.batch) * t_fwd) / 3600
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else float("nan")
        log(f"[benchmark] {arm:<9} {t_it:.3f} s/iteration (incl. augmentation), forward "
            f"{t_fwd:.3f} s/batch, peak GPU {mem:.1f} GB → training ≈ {h:.1f} h "
            f"({args.epochs}×{args.iters_per_epoch} iterations + validation)")
        del model, opt, x
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    log("[benchmark] evaluation adds ~5–10 min per arm (validation + lock, 15 subsets, "
        "two checkpoints)")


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
        dst = os.path.join(args.out, rel) if rel != "." else args.out
        os.makedirs(dst, exist_ok=True)
        for fn in files:
            if fn.endswith((".pt", ".json", ".csv")) and not fn.endswith(".tmp"):
                if not os.path.exists(os.path.join(dst, fn)):
                    shutil.copy(os.path.join(root, fn), os.path.join(dst, fn))
                    n += 1
    log(f"resumed: {n} files copied from {src}")


def build_context():
    """Cohort, lock, validation split and VOI cache (train / eval stages)."""
    ctx = Ctx()
    if args.selftest:
        coh = make_synthetic(os.path.join(args.out, "_synthetic"))
    else:
        coh = load_cohort()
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
    p_val = os.path.join(args.out, "wu_val_ids.json")
    if os.path.exists(p_val) and not args.val_ids:
        with open(p_val) as f:
            val_ids = set(json.load(f))                 # a resumed run keeps its split
    else:
        val_ids = split_val(ctx.ids, dev, ctx.site, ctx.y)
        write_json(p_val, sorted(val_ids))
    ctx.val_idx = [i for i in dev if ctx.ids[i] in val_ids]
    ctx.lock_sha = sha(sorted(coh["lock_ids"]))
    ctx.val_sha = sha(sorted(val_ids))
    chans = sorted({c for a in ARM_LIST for c in ARMS[a]["ch"]})
    ctx.cache = VOICache(coh["paths"], chans, "cohort")
    fb = {i for i in range(len(ctx.ids)) if ctx.cache.items[i]["fallback"]}
    ctx.train_idx = [i for i in dev if ctx.ids[i] not in val_ids and i not in fb]
    ctx.train_sha = sha(sorted(ctx.ids[i] for i in ctx.train_idx))
    log(f"cohort {len(ctx.ids)} (EGD {int((ctx.site == 0).sum())}, UTSW "
        f"{int((ctx.site == 1).sum())}): train {len(ctx.train_idx)}, validation "
        f"{len(ctx.val_idx)}, lock {len(ctx.lock_idx)}  [lock sha {ctx.lock_sha}, "
        f"validation sha {ctx.val_sha}]")
    if fb:
        log(f"   no usable tumour mask (< {args.min_voi_vox} voxels): "
            f"{[ctx.ids[i] for i in sorted(fb)]} — not used for training; scored with a "
            f"brain-centred window if in validation/lock")
    for t in ctx.tasks:
        for nm, ix in (("train", ctx.train_idx), ("val", ctx.val_idx), ("lock", ctx.lock_idx)):
            v = ctx.y[t][ix]
            log(f"   {t:<6}{nm:<6} labelled {int((v >= 0).sum()):>4}  pos {int((v == 1).sum()):>4}"
                f"  missing {int((v < 0).sum()):>4}")
    ext, _ = ctx.cache.qc(dev + ctx.lock_idx, "cohort")
    long_in = int(np.argmax(PATCH))
    if ext[long_in] < ext.max() - 2:      # ties (axes clipped at 128) are not a problem
        log(f"   [warn] the brain is longest along array axis {int(np.argmax(ext))}, but the "
            f"longest input axis is {long_in} ({list(PATCH)}). The paper's 112 is the "
            f"antero-posterior extent; reorder --patch if your arrays are ordered differently.")
    write_json(os.path.join(args.out, "tasks.json"), ctx.task_cols)
    write_json(os.path.join(args.out, "cohort_meta.json"),
               {"script": SCRIPT_VERSION, "n": len(ctx.ids), "n_train": len(ctx.train_idx),
                "n_val": len(ctx.val_idx), "n_lock": len(ctx.lock_idx),
                "lock_sha": ctx.lock_sha, "val_sha": ctx.val_sha, "train_sha": ctx.train_sha,
                "val_ids_source": args.val_ids or "GMMAS procedure, seed %d" % args.seed,
                "no_mask": [ctx.ids[i] for i in sorted(fb)]})
    pd.DataFrame({"pid": ctx.ids, "site": np.where(ctx.site == 0, "EGD", "UTSW"),
                  "split": ["lock" if i in set(ctx.lock_idx) else
                            "val" if ctx.ids[i] in val_ids else "train"
                            for i in range(len(ctx.ids))],
                  **{t: ctx.y[t] for t in ctx.tasks}}
                 ).to_csv(os.path.join(args.out, "wu_labels_snapshot.csv"), index=False)
    return ctx


def selftest_inputs():
    """fake comparison files so every code path runs"""
    rng = np.random.default_rng(5)
    snap = pd.read_csv(os.path.join(args.out, "wu_labels_snapshot.csv"), dtype={"pid": str})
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
    ext = make_synthetic(os.path.join(args.out, "_synthetic_ext"), n=40, ext=True)
    args.external_dir = os.path.join(args.out, "_synthetic_ext")
    lab = pd.read_csv(os.path.join(args.external_dir, "labels.csv"), dtype={"patient_id": str})
    pr = [(r.patient_id, t, c, float(rng.random())) for _, r in lab.iterrows()
          for t in TASK_ORDER for c in COMBO_KEYS + ["age_only"]]
    args.ours_ext_pred = os.path.join(args.out, "_ours_ext_pred.csv")
    pd.DataFrame(pr, columns=["patient_id", "task", "combo", "prob"]).to_csv(
        args.ours_ext_pred, index=False)
    return ext


def main():
    seed_all(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log(f"{SCRIPT_VERSION}; device {DEV}; AMP {AMP}; stages {STAGES}; arms {ARM_LIST}")
    if args.benchmark:
        benchmark()
        return
    copy_resume()
    need_data = any(s in STAGES for s in ("train", "eval"))
    ctx = build_context() if need_data else None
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
            del ctx.cache                                   # free RAM before the external VOIs
        run_external()
    log("done")


if __name__ == "__main__":
    main()
