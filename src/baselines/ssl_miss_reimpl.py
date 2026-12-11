"""
═══════════════════════════════════════════════════════════════════════════════
SSL-MISS-Net — faithful re-implementation, trained and evaluated on OUR pooled
EGD + UTSW cohort with OUR locked test set (same 140 patients, same 15 sequence
subsets as MMTSeg + RadiomicsHead, GMMAS, RISEN, Wu et al. and van der Voort et
al.), plus an external test on UCSF-PDGM paired with our model.

Paper : Song P, Shen C, Fan Z, et al. "An integrated MRI-based diagnostic framework
        for glioma with incomplete imaging sequences and imperfect annotations."
        npj Precision Oncology 2025;9:328. doi 10.1038/s41698-025-01112-3
Code  : github.com/sd-spf/SSL-MISS-Net (pretrain.py, train.py, test.py,
        network/model_train.py, network/BasicBlock.py, network/GCN.py,
        loader/Dataloader_*.py, idh_pq_OAGBM.pkl, adj_idh_pq_OAGBM.pkl) — read in full,
        not executed. The authors' 7 × 300 label word embeddings are embedded below
        (Apache-2.0, sha256 of their idh_pq_OAGBM.pkl f1d20c7b…c894).
═══════════════════════════════════════════════════════════════════════════════

RUN ON KAGGLE (GPU T4), next to ab_config.py / ab_common.py /
mmtseg_multitask_heads.py — exactly like run_pooled_locked_full.py, GMMAS, Wu, vdV.
Internet on (torchvision downloads the ImageNet ResNet-34 weights once).

  0. !python ssl_miss_reimpl.py --benchmark          # s/step, GPU memory, hours
  1. !python ssl_miss_reimpl.py --ours-csv <pooled_results_full>/pooled_locked_all_subsets.csv
         [--ours-probs <…>/deep_lock_probs_final.csv]      # paired ΔAUC (export_lock_probs.py)
         [--val-ids <gmmas_v3>/val_ids.json]              # same 61 validation patients
     Stages pretrain → train → eval. Every epoch is checkpointed; the session stops
     cleanly before --time-limit-h (11.3 h). Save the version, attach
     /kaggle/working/sslmiss_out as a dataset and rerun the SAME command with
     --resume-from /kaggle/input/<it>/sslmiss_out (repeat until "done").
  2. External (UCSF-PDGM; no EGD/UTSW data, no ab_* modules needed):
     !python ssl_miss_reimpl.py --stages external --resume-from <sslmiss_out> \
         --external-dir <UCSF_MMTSeg_Preprocessed> --ours-ext-pred <ucsf_predictions.csv>
  Anywhere (CPU): --stages compare --resume-from <sslmiss_out> --ours-probs <…>.csv
  Self-test (CPU, synthetic, small images, ~15 min):  python ssl_miss_reimpl.py --selftest

  BUDGET: 2-D ResNet-34 pairs at 256² without max-pool on ~70 tumour slices per patient
  (1 mm volumes) are heavy — run --benchmark first. If pretraining + one arm exceed the
  GPU quota: pretrain on the local GPU (batch 2 fits in 8 GB) and copy the folder, or use
  --slice-step 3 (every 3rd tumour slice ≈ thick-slice clinical scans) and disclose it.
  history.csv logs the mean σ(logit) of positive and negative labels; the ML loss has no
  gradient once all logits saturate (seen on synthetic data at lr 5e-5) — the released
  early stopping (patience 50) then ends the run with the best pre-saturation checkpoint;
  --collapse-stop N ends it after N saturated epochs instead (saves GPU time; disclose).

WHAT IS FAITHFUL — [P] paper, [C] released code
  Input    2-D axial slices with tumour, CE-T1WI (T1C) and T2-FLAIR only [P][C]; each slice a
           training sample carrying its patient's labels [C]; 8-bit grey → 3 channels →
           256 × 256 → ImageNet normalisation [P][C]; a missing sequence = zero image [C].
           Patient prediction = mean over its slices of the per-task softmax [C test.py].
  SSL      Self-supervised completion network [P][C]: ResNet-34 encoder (ImageNet weights,
           6-channel stem, no max-pool) + U-Net decoder exactly as Decoder() (VGG blocks, the
           Up() pad/crop step, ×2 bilinear, 1 × 1 conv to 6 channels); learnable full-image
           mask initialised as one 16 × 16 N(0, 1) patch tiled over the image [C];
           pretraining: per batch FLAIR or T1C fully masked at random, MSE on both sequences
           [P][C]; Adam lr 1e-5, weight decay 1e-5 on ≥ 2-D weights, OneCycleLR (pct 0.2),
           batch 2, 150 epochs, the code's early-stopping rule, best = lowest epoch loss [C].
  Network  Two ImageNet ResNet-34 branches (T1C, FLAIR; no max-pool) [P][C]; BFCM [P][C]:
           2 × 2 average-pooled layer-4 tokens of both sequences + sinusoidal positions →
           dropout 0.1 → Transformer encoder, 8 layers, d 512, 4 heads, FFN 2048 →
           DUpsampling back to 16 × 16 → softmax across sequences → weighted sum (Eq. 3-4)
           → global average pool → 512 features. Missing sequence → completed by the FROZEN
           SSL network [P]. LGLM [P][C]: two-layer GCN (300 → 384 → 512, LeakyReLU 0.2, no
           bias) on the label word embeddings with the ML-GCN adjacency (P = M/N, Eq. 5;
           binarised at t = 0.1, re-weighted p = 0.25, + I, symmetric normalisation) computed
           from the training labels [P]; logits = features · label features (Eq. 6) [P][C].
  Loss     L_ML = L_WMSE + L_focal-margin (Eq. 7-9): negatives (λ − σ(x)) σ(x)², λ 1.5;
           positives −(1 − σ(x − m))^γ log σ(x − m), m 1, γ 2; sum reduction [C]; a missing
           label = all-zero target for that task's nodes (missing-label encoding) [P][C].
  Optim.   Adam lr 5e-5 [P] (code default 1e-5), batch 32 [P][C], weight decay = lr on ≥ 2-D
           weights [C], OneCycleLR pct 0.2 [C], at most 150 epochs, early stopping patience
           50 on (mean ACC + mean AUC) / 2 over the tasks; checkpoint = best of that index [C].
  Augment  random horizontal and vertical flip (p 0.5), rotation U(−90°, 90°) nearest,
           zero fill [C].

CONFLICTS / CHOICES (disclose)
  • Third task: pathology type (O / A / GBM) → WHO grade 2-3 vs 4, as for every compared
    model. Label nodes: IDH-mut, IDH-wt, codel, intact, LGG, HGG. Word embeddings: the
    authors' vectors for the IDH and 1p/19q nodes; LGG = mean of their oligodendroglioma
    and astrocytoma vectors, HGG = their glioblastoma vector (--label-emb onehot = check).
  • Masking (code vs paper): pretrain.py MULTIPLIES the sequence by the learnable noise
    mask (the information stays), its inference path ADDS the mask to a zero image. The
    paper says the sequence is completely masked → replaced by the mask in both phases
    (--ssl-mask code = multiplication).
  • Freezing: paper "kept frozen"; train.py freezes only the encoder (decoder blocks and
    mask keep training, BN statistics update) → whole SSL network frozen, eval mode
    (--ssl-freeze code = train.py).
  • Early stopping in pretrain.py compares a loss with a higher-is-better rule (it stops
    after 50 consecutive improving epochs); kept as released ([C]; --pt-es intended).
  • Bugs not reproduced: unsorted glob pairing of T1C/FLAIR slices (slices paired by
    position here); independent random flips/rotations of T1C and FLAIR of one slice (joint
    here, the completion network needs aligned sequences); test.py completes only the
    first slice of a patient with a missing sequence (all slices here); slice-level
    5-fold split (patients shared by training and validation folds) → patient-level split;
    val_epoch undefined → validation every epoch; EMA computed but never used → omitted.
  • Paper lists random scaling and "random expansion"; the released code has flips and
    rotation only, with no parameters for the others → not added.
  • Our data: 128³ builds (1 mm, brain z-scored); each sequence mapped to 8 bits per
    volume (0.5-99.5 brain percentiles, background 0) like a PNG export; slices = axial
    slices containing reference whole-tumour voxels; crop = the square box around the
    patient's in-plane tumour extent (paper: "tumour region of the axial slice", automatic
    UDA-GS masks) → reference masks FAVOUR SSL-MISS-Net (as for Wu et al. and RISEN).
  • Training: our fixed split (350 train / 61 validation, the GMMAS procedure) instead of
    5-fold CV; SSL pretraining on the training patients only (paper: all complete cases).
  • Mixed precision (code: fp32 with an inactive GradScaler); --micro-batch accumulates
    gradients when 32 slices do not fit (BN then sees the micro-batch).

MISSING SEQUENCES (the model reads T1C and FLAIR only)
  T1C + FLAIR present → both read; one present → the other is completed by the frozen SSL
  network (the paper's mechanism); neither (T1, T2, T1+T2) → no input, constant output,
  AUC 0.500, flagged "none".
  arm paper     PRIMARY — trained on our data as it is (all patients have both sequences).
  arm paper_md  ADAPTATION: 36.6 % of training (and validation) patients lose T1C or FLAIR
                (half each, fixed per patient) = the paper's missing-sequence rate
                (819 of 2,238 patients); labelled "not in the paper".

OUTPUT (--out, default /kaggle/working/sslmiss_out)
  pretrain/best.pt, last.pt, history.csv; <arm>/best.pt, final.pt, last.pt, history.csv,
  run_config.json; gcn_graph.json; ssl_lock_all_subsets.csv, ssl_summary.csv,
  ssl_probs_<label>_lock.csv, ssl_val_probs.csv, thresholds.json, ssl_vs_ours.csv,
  ssl_paired_vs_ours_lock.csv; external: ssl_<ext>_metrics.csv, _summary.csv,
  _predictions.csv, _contrasts.csv
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import base64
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

SCRIPT_VERSION = "ssl_miss_reimpl 1.0 (2026-11-06)"

ap = argparse.ArgumentParser(description="SSL-MISS-Net re-implementation")
# ── data (Kaggle defaults = the paths of run_pooled_locked_full.py / GMMAS / Wu) ──
ap.add_argument("--egd-dir", default=None, help="EGD 128³ build; default ab_config.DATA_DIR")
ap.add_argument("--utsw-dir", default=os.environ.get("UTSW_PRE", "UTSW_MMTSeg_Preprocessed"))
ap.add_argument("--utsw-split", default=os.path.join(os.environ.get("UTSW_WORK", "ft_ablation_utsw"), "split.json"))
ap.add_argument("--lock-json", default=os.environ.get("LOCK_JSON", "pooled_results/lock_ids.json"))
ap.add_argument("--expect-lock-n", type=int, default=140)
ap.add_argument("--val-ids", default=None, help="JSON list of validation ids (e.g. GMMAS)")
ap.add_argument("--val-frac", type=float, default=0.15)
# ── run control ──────────────────────────────────────────────────────────────
ap.add_argument("--out", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "sslmiss_out"))
ap.add_argument("--resume-from", default=None)
ap.add_argument("--stages", default="pretrain,train,eval",
                help="comma list of pretrain, train, eval, compare, external")
ap.add_argument("--arms", default="paper", help="paper (primary), paper_md (adaptation)")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--time-limit-h", type=float, default=11.3)
ap.add_argument("--eval-min-h", type=float, default=0.4)
ap.add_argument("--max-epochs-session", type=int, default=0,
                help="stop after this many epochs (pretraining + training) in this session")
# ── images ───────────────────────────────────────────────────────────────────
ap.add_argument("--img-size", type=int, default=256, help="[P][C] 256")
ap.add_argument("--crop", default="square", choices=["square", "tight"],
                help="square box around the in-plane tumour extent, or the tight box")
ap.add_argument("--axial-axis", type=int, default=2, help="spatial array axis of axial slices")
ap.add_argument("--min-slice-vox", type=int, default=1, help="tumour voxels for a slice to count")
ap.add_argument("--slice-step", type=int, default=1,
                help="keep every k-th tumour slice (1 = all, primary; 3-5 ≈ thick-slice clinical "
                     "scans, a budget option — disclose)")
ap.add_argument("--min-mask-vox", type=int, default=10, help="smaller masks → fallback slices")
ap.add_argument("--pct", default="0.5,99.5", help="8-bit window: brain percentiles")
ap.add_argument("--no-aug", action="store_true")
# ── SSL pretraining [C] ──────────────────────────────────────────────────────
ap.add_argument("--pt-epochs", type=int, default=150)
ap.add_argument("--pt-batch", type=int, default=2)
ap.add_argument("--pt-lr", type=float, default=1e-5)
ap.add_argument("--pt-patience", type=int, default=50)
ap.add_argument("--pt-es", default="code", choices=["code", "intended"],
                help="code = the released rule (stops after 50 consecutive improvements); "
                     "intended = stop after 50 epochs without improvement")
ap.add_argument("--ssl-mask", default="paper", choices=["paper", "code"],
                help="paper = masked sequence replaced by the mask; code = multiplied by it")
# ── classification training ──────────────────────────────────────────────────
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--batch", type=int, default=32, help="[P][C]")
ap.add_argument("--micro-batch", type=int, default=0, help="0 = --batch (no accumulation)")
ap.add_argument("--lr", type=float, default=5e-5, help="[P] (code default 1e-5)")
ap.add_argument("--patience", type=int, default=50)
ap.add_argument("--collapse-stop", type=int, default=0,
                help="end training like an early stop after this many consecutive epochs with "
                     "saturated logits (mean σ of negative labels > 0.98); best.pt is kept. Run "
                     "control to save GPU time, NOT the released rule (patience 50 on the "
                     "validation index decides there). 0 = off (faithful default)")
ap.add_argument("--ssl-freeze", default="paper", choices=["paper", "code"])
ap.add_argument("--miss-rate", type=float, default=819 / 2238, help="paper_md arm")
ap.add_argument("--gcn-t", type=float, default=0.1, help="[C] model default")
ap.add_argument("--gcn-p", type=float, default=0.25, help="[C]")
ap.add_argument("--lamb", type=float, default=1.5, help="[P][C]")
ap.add_argument("--margin", type=float, default=1.0, help="[C]")
ap.add_argument("--gamma", type=float, default=2.0, help="[C]")
ap.add_argument("--label-emb", default="authors", choices=["authors", "onehot"])
ap.add_argument("--w2v", default=None, help="optional: the authors' idh_pq_OAGBM.pkl, to check "
                                             "the embedded vectors against")
ap.add_argument("--train-seed", type=int, default=1234, help="[C] training seed")
# ── evaluation ───────────────────────────────────────────────────────────────
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--eval-batch", type=int, default=64, help="slices per forward pass")
ap.add_argument("--ours-csv", default=None)
ap.add_argument("--ours-probs", default=None)
# ── external ─────────────────────────────────────────────────────────────────
ap.add_argument("--external-dir", default=None)
ap.add_argument("--ext-name", default="ucsf")
ap.add_argument("--codel-col", default=None)
ap.add_argument("--ours-ext-pred", default=None)
ap.add_argument("--kept-min", type=float, default=0.95)
# ── misc ─────────────────────────────────────────────────────────────────────
ap.add_argument("--seed", type=int, default=42, help="validation split (GMMAS procedure)")
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--no-pretrained", action="store_true", help="(testing) no ImageNet weights")
ap.add_argument("--benchmark", action="store_true")
ap.add_argument("--bench-slices", default="24000,4100",
                help="benchmark: training / validation slices assumed for the hours estimate")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--synthetic", action="store_true", help="(testing) synthetic cohort, keep --out")
args = ap.parse_args()

if args.selftest or args.synthetic:
    if args.selftest:
        args.out = os.path.join(os.getcwd(), "sslmiss_selftest_out")
        shutil.rmtree(args.out, ignore_errors=True)
        args.stages = "pretrain,train,eval,external"
        args.arms = "paper,paper_md"
    args.selftest = True
    small = {"img_size": 64, "pt_epochs": 2, "epochs": 3, "batch": 8, "micro_batch": 4,
             "n_boot": 60, "expect_lock_n": 0, "workers": 2, "eval_batch": 16, "val_frac": 0.3}
    for k, v in small.items():                     # small sizes unless set on the command line
        if getattr(args, k) == ap.get_default(k):
            setattr(args, k, v)
    args.no_pretrained = True

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda" and not args.no_amp
if DEV.type == "cuda":
    torch.backends.cudnn.benchmark = True
T0 = time.time()
S = args.img_size
assert S % 32 == 0, "--img-size must be a multiple of 32 (16-pixel mask patches, 2 × 2 tokens)"
MB = args.micro_batch if args.micro_batch > 0 else args.batch
STAGES = [s.strip() for s in args.stages.split(",") if s.strip()]
ARM_LIST = [a.strip() for a in args.arms.split(",") if a.strip()]
PCT = tuple(float(v) for v in args.pct.split(","))

MODALITY_NAMES = ["FLAIR", "T1ce", "T1", "T2"]     # npz channel order of our builds
NPZ_T1C, NPZ_FLAIR = 1, 0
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
# label nodes: (task, our label value) → node; positive = our label 1 (IDH mutant,
# 1p/19q co-deleted, grade 1 = WHO 2-3 / LGG in our label files)
NODES = ["IDH-mutant", "IDH-wildtype", "1p/19q-codeleted", "1p/19q-intact",
         "LGG (WHO 2-3)", "HGG (WHO 4)"]
NODE_OF = {("idh", 1): 0, ("idh", 0): 1, ("codel", 1): 2, ("codel", 0): 3,
           ("grade", 1): 4, ("grade", 0): 5}
TASK_NODES = {"idh": (0, 1), "codel": (2, 3), "grade": (4, 5)}      # (positive, negative)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ARMS = {
    "paper":    {"miss": 0.0, "desc": "published design on our data (both sequences present)"},
    "paper_md": {"miss": None, "desc": "ADAPTATION: the paper's missing-sequence rate simulated "
                                       "in training and validation (not in the paper)"},
}
for a in ARM_LIST:
    if a not in ARMS:
        sys.exit(f"[STOP] unknown arm '{a}'. Choose from {list(ARMS)}")

# published Table 2 AUCs — context only (their data, slice-level CV, pathology type ≠ grade)
PUBLISHED = {"Validation (5-fold CV)": {"idh": 0.96, "codel": 0.96, "grade": 0.96},
             "Public test (BraTS/TCGA/EGD)": {"idh": 0.93, "codel": 0.92, "grade": 0.91},
             "In-house test": {"idh": 0.85, "codel": 0.84, "grade": 0.81}}

# The authors' label word embeddings (idh_pq_OAGBM.pkl, 7 × 300, float64 → float32; rows:
# IDH-mutant, IDH-wildtype, 1p/19q-codeleted, 1p/19q-intact, oligodendroglioma,
# astrocytoma, glioblastoma — row meaning read from their co-occurrence statistics
# adj_idh_pq_OAGBM.pkl, e.g. glioblastoma co-occurs 452 × with row 1 and 54 × with row 0)
AUTHORS_EMB_B64 = (
    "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"
)
AUTHORS_EMB_SHA = "59cb225ef73cdf4c"            # sha256[:16] of the float32 bytes


def log(msg):
    print(f"[{(time.time() - T0) / 3600:5.2f} h] {msg}", flush=True)


SESSION = {"epochs": 0}


def hours_left():
    return args.time_limit_h - (time.time() - T0) / 3600


def session_over(next_epoch_h=0.0):
    """time limit (with room for the next epoch) or the per-session epoch cap"""
    return (hours_left() <= 1.2 * next_epoch_h or (args.max_epochs_session > 0 and
                                                   SESSION["epochs"] >= args.max_epochs_session))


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


def torch_rng_state():
    st = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_torch_rng(st):
    if st is None:
        return
    torch.set_rng_state(st["cpu"])
    if torch.cuda.is_available() and "cuda" in st:
        torch.cuda.set_rng_state_all(st["cuda"])


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ═════════════════════════════════════════════════════════════════════════════
# A. COHORT — identical to run_pooled_locked_full.py (and GMMAS / RISEN / Wu / vdV)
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
    """GMMAS split_val, same logic and seed → the same validation patients."""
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


def make_synthetic(root, n=60, V=40, ext=False):
    """Self-test cohort: tumour PATTERNS carry the labels (they survive the per-volume 8-bit
    window and the resize of the tumour box): IDH → stripes in FLAIR, grade → T1ce rim
    (HGG) vs dark core (LGG), 1p/19q → T1ce stripes along the other axis."""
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
        r = rng.uniform(5, 8)
        d2 = (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2
        tum, core = d2 < r * r, d2 < (r - 2) ** 2
        x = rng.normal(0, .3, (4, V, V, V)).astype(np.float32)
        x[0] += tum * (1.0 + 1.2 * idh * np.sin(2 * np.pi * xx / 4))
        x[1] += (tum & ~core) * (1.5 * (1 - grade)) - core * (0.8 * grade) \
            + tum * 1.0 * (codel > 0) * np.cos(2 * np.pi * yy / 4)
        x[2] += tum * 0.5
        x[3] += tum * 1.0
        x *= brain
        seg = tum.astype(np.uint8)
        if i == 3:
            seg[:] = 0                                   # one case without a usable mask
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
# B. SLICES — "we selected the tumor region of the corresponding axial slice based on the
#    segmentation masks … resized to 256 × 256" [P]; PNG-like 8-bit images [C]
# ═════════════════════════════════════════════════════════════════════════════
def to_uint8(v, brain):
    """one sequence of one volume → 8 bits (brain percentiles window, background 0)"""
    if not brain.any():
        return np.zeros(v.shape, np.uint8)
    lo, hi = np.percentile(v[brain], PCT)
    if hi <= lo:
        hi = lo + 1.0
    u = np.clip((v - lo) / (hi - lo), 0, 1)
    u[~brain] = 0
    return np.round(u * 255).astype(np.uint8)


def box_slices(lo, hi, size, square):
    """[lo, hi) per in-plane axis → (start, stop) pairs; square = side max(h, w) around the
    box centre, shifted inside the image when possible (zero padding otherwise)"""
    if not square:
        return [(lo[0], hi[0]), (lo[1], hi[1])]
    side = max(hi[0] - lo[0], hi[1] - lo[1])
    out = []
    for a in range(2):
        c = (lo[a] + hi[a]) / 2.0
        s0 = int(round(c - side / 2.0))
        s0 = min(max(s0, 0), max(size[a] - side, 0)) if side <= size[a] else s0
        out.append((s0, s0 + side))
    return out


def crop2d(img, rc):
    """img (..., H, W); rc = [(r0, r1), (c0, c1)] possibly outside → zero padded"""
    (r0, r1), (c0, c1) = rc
    H, W = img.shape[-2:]
    out = np.zeros(img.shape[:-2] + (r1 - r0, c1 - c0), img.dtype)
    sr0, sr1, sc0, sc1 = max(r0, 0), min(r1, H), max(c0, 0), min(c1, W)
    out[..., sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = img[..., sr0:sr1, sc0:sc1]
    return out


def prep_patient(path):
    """tumour slices of one patient: uint8 (n, 2, h, w), channel 0 = T1C, 1 = FLAIR"""
    with np.load(path) as z:
        x = z["x"]
        seg = z["seg"] if "seg" in z.files else np.zeros(x.shape[1:], np.uint8)
    ax = args.axial_axis
    x = np.moveaxis(x, 1 + ax, -1)                        # (4, H, W, Z): axial last
    seg = np.moveaxis(seg, ax, -1)
    brain = np.any(x != 0, 0)
    t1c, flair = to_uint8(x[NPZ_T1C], brain), to_uint8(x[NPZ_FLAIR], brain)
    m = seg > 0
    nvox = int(m.sum())
    if nvox >= args.min_mask_vox:
        zs = np.where(m.sum((0, 1)) >= args.min_slice_vox)[0]
        inpl = m[..., zs].any(-1)                       # box from ALL tumour slices
        if args.slice_step > 1:                         # centred subsample
            zs = zs[(len(zs) - 1) % args.slice_step // 2::args.slice_step]
        fallback = False
    else:
        # no usable tumour mask → the 9 central axial slices of the brain, brain box
        bz = np.where(brain.any((0, 1)))[0]
        zc = int((bz.min() + bz.max()) // 2) if len(bz) else x.shape[-1] // 2
        zs = np.arange(max(zc - 4, 0), min(zc + 5, x.shape[-1]))
        inpl = brain.any(-1) if brain.any() else np.ones(brain.shape[:2], bool)
        fallback = True
    rr, cc = np.where(inpl)
    lo, hi = (int(rr.min()), int(cc.min())), (int(rr.max()) + 1, int(cc.max()) + 1)
    rc = box_slices(lo, hi, inpl.shape, args.crop == "square")
    sl = np.stack([t1c[..., zs], flair[..., zs]])          # (2, H, W, n)
    sl = np.moveaxis(sl, -1, 0)                            # (n, 2, H, W)
    sl = crop2d(sl, rc)
    return {"x": np.ascontiguousarray(sl), "n": int(len(zs)), "nvox": nvox,
            "fallback": fallback, "box": [rc[0][1] - rc[0][0], rc[1][1] - rc[1][0]]}


class SliceCache:
    """tumour slices of every patient (uint8, a few hundred kB each)"""

    def __init__(self, paths, name):
        self.items = [None] * len(paths)
        t0 = time.time()
        with ThreadPoolExecutor(max(1, args.workers)) as ex:
            for i, it in enumerate(ex.map(prep_patient, paths)):
                self.items[i] = it
                if (i + 1) % 100 == 0:
                    log(f"   {name}: {i + 1}/{len(paths)} patients sliced")
        mb = sum(it["x"].nbytes for it in self.items) / 2 ** 20
        log(f"   {name}: {len(paths)} patients, {sum(it['n'] for it in self.items)} slices in "
            f"{time.time() - t0:.0f} s ({mb:.0f} MB)")

    def qc(self, idx, name):
        n = np.array([self.items[i]["n"] for i in idx])
        box = np.array([self.items[i]["box"] for i in idx if not self.items[i]["fallback"]])
        fb = [i for i in idx if self.items[i]["fallback"]]
        log(f"   QC {name}: slices per patient median {int(np.median(n))} (min {n.min()}, max "
            f"{n.max()}); crop side median {int(np.median(box.max(1))) if len(box) else 0} px "
            f"→ {S} px; no usable mask: {len(fb)}")
        return fb


MEAN_T = None


def gpu_images(arrs, rng=None):
    """list of uint8 (2, h, w) → T1C, FLAIR (B, 3, S, S) normalised; training augmentation
    when rng is given: flips p 0.5 and rotation U(−90°, 90°) nearest, SAME for both
    sequences of a slice (the released loader draws them separately — see header)"""
    global MEAN_T
    if MEAN_T is None:
        MEAN_T = (torch.tensor(IMNET_MEAN, device=DEV).view(1, 3, 1, 1),
                  torch.tensor(IMNET_STD, device=DEV).view(1, 3, 1, 1))
    xs = []
    for a in arrs:
        t = torch.from_numpy(a).to(DEV).float().div_(255.0)[None]
        h, w = t.shape[-2:]
        if (h, w) != (S, S):
            t = F.interpolate(t, size=(S, S), mode="bilinear", align_corners=False,
                              antialias=bool(h > S or w > S))
        xs.append(t)
    x = torch.cat(xs, 0)
    if rng is not None and not args.no_aug:
        B = len(x)
        hf, vf = rng.random(B) < 0.5, rng.random(B) < 0.5
        ang = np.deg2rad(rng.uniform(-90.0, 90.0, B))
        if hf.any():
            i = torch.from_numpy(np.where(hf)[0]).to(DEV)
            x[i] = x[i].flip(-1)
        if vf.any():
            i = torch.from_numpy(np.where(vf)[0]).to(DEV)
            x[i] = x[i].flip(-2)
        c, s = np.cos(ang), np.sin(ang)
        theta = torch.tensor(np.stack([np.stack([c, -s, np.zeros(B)], 1),
                                       np.stack([s, c, np.zeros(B)], 1)], 1),
                             dtype=torch.float32, device=DEV)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    mean, std = MEAN_T
    t1c = (x[:, 0:1].expand(-1, 3, -1, -1) - mean) / std
    flair = (x[:, 1:2].expand(-1, 3, -1, -1) - mean) / std
    return t1c.contiguous(), flair.contiguous()


# ═════════════════════════════════════════════════════════════════════════════
# C. NETWORK — network/model_train.py, BasicBlock.py (BFCM), GCN.py
# ═════════════════════════════════════════════════════════════════════════════
IMAGENET = {"on": True}                 # off while building a model that a checkpoint fills


def resnet34_tv():
    from torchvision.models import resnet34
    if args.no_pretrained or not IMAGENET["on"]:
        return resnet34(weights=None)
    try:
        from torchvision.models import ResNet34_Weights
        return resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    except ImportError:                                       # torchvision < 0.13
        return resnet34(pretrained=True)


class VGGBlock(nn.Module):
    def __init__(self, cin, mid, cout):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(cin, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.ReLU())
        self.second = nn.Sequential(nn.Conv2d(mid, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                    nn.ReLU())

    def forward(self, x):
        return self.second(self.first(x))


def up_to(x1, x2):
    """Up(): ×2 bilinear (align_corners True), then pad — or crop, for a negative difference
    — to x2's size, as the released code does"""
    x1 = F.interpolate(x1, scale_factor=2, mode="bilinear", align_corners=True)
    dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
    return F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])


def tiled_noise_mask(gen):
    """mask_random_patches(2, 3, S, S, ratio 1): every 16 × 16 patch = the same N(0, 1)
    noise patch; a learnable parameter"""
    noise = torch.randn((3, 16, 16), generator=gen)
    return noise.repeat(1, S // 16, S // 16)[None].repeat(2, 1, 1, 1)


class SSLNet(nn.Module):
    """self-supervised completion network: Decoder() of model_train.py + the mask"""

    def __init__(self, gen):
        super().__init__()
        nb = [64, 64, 128, 256, 512]
        self.encoder = resnet34_tv()
        self.encoder.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.conv3_1 = VGGBlock(nb[3] + nb[4], nb[3], nb[3])
        self.conv2_2 = VGGBlock(nb[2] + nb[3], nb[2], nb[2])
        self.conv1_3 = VGGBlock(nb[1] + nb[2], nb[1], nb[1])
        self.conv0_4 = VGGBlock(nb[0] + nb[1], nb[0], nb[0])
        self.up1conv = nn.Conv2d(nb[0], 6, 1)
        self.mask = nn.Parameter(tiled_noise_mask(gen))

    def forward(self, e):
        """e (B, 6, S, S) = [FLAIR, T1C] → reconstruction (B, 6, S, S) in the same order"""
        enc = self.encoder
        e0 = enc.relu(enc.bn1(enc.conv1(e)))                  # no max-pool [C]
        e1 = enc.layer1(e0)
        e2 = enc.layer2(e1)
        e3 = enc.layer3(e2)
        e4 = enc.layer4(e3)
        x3 = self.conv3_1(torch.cat([e3, up_to(e4, e3)], 1))
        x2 = self.conv2_2(torch.cat([e2, up_to(x3, e2)], 1))
        x1 = self.conv1_3(torch.cat([e1, up_to(x2, e1)], 1))
        x0 = self.conv0_4(torch.cat([e0, up_to(x1, e0)], 1))   # e1, e0 same size → crop [C]
        x0 = F.interpolate(x0, scale_factor=2, mode="bilinear", align_corners=True)
        return self.up1conv(x0)

    def masked_input(self, flair, t1c, m_d):
        """pretraining: sequence m_d (0 = FLAIR, 1 = T1C) of the whole batch masked"""
        mk = self.mask[:len(flair)]
        if args.ssl_mask == "code":
            flair, t1c = (flair * mk, t1c) if m_d == 0 else (flair, t1c * mk)
        else:                                                  # completely masked [P]
            flair, t1c = (mk.expand_as(flair), t1c) if m_d == 0 else (flair, mk.expand_as(t1c))
        return torch.cat([flair, t1c], 1)


class DUpsampling(nn.Module):
    def __init__(self, inplanes, scale):
        super().__init__()
        self.conv_3d = nn.Conv2d(inplanes, inplanes * scale ** 2, kernel_size=1, bias=False)
        self.scale = scale

    def forward(self, x):                                       # = BasicBlock.DUpsampling
        x = self.conv_3d(x)
        B, C, H, W = x.size()
        x = x.permute(0, 3, 2, 1).contiguous().view(B, W, H * self.scale, C // self.scale)
        x = x.permute(0, 2, 1, 3).contiguous().view(B, H * self.scale, W * self.scale,
                                                    C // self.scale ** 2)
        return x.permute(0, 3, 1, 2)


def sinusoid_table(n_position, d_hid):
    pos = np.arange(n_position)[:, None] / np.power(10000, 2 * (np.arange(d_hid) // 2) / d_hid)
    pos[:, 0::2] = np.sin(pos[:, 0::2])
    pos[:, 1::2] = np.cos(pos[:, 1::2])
    return torch.tensor(pos, dtype=torch.float32)[None]


class BFCM(nn.Module):
    """Transformer-based bimodal feature coupling module (BasicBlock.BFCM, method 'TF')"""

    def __init__(self, embedding_dim=512, volumn_size=16, nhead=4, num_layers=8, n_mod=2):
        super().__init__()
        self.d, self.patch_dim = embedding_dim, 2
        layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=nhead, batch_first=True,
                                           dim_feedforward=embedding_dim * 4)
        try:
            self.fusion_block = nn.TransformerEncoder(layer, num_layers=num_layers,
                                                      enable_nested_tensor=False)
        except TypeError:
            self.fusion_block = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(p=0.1)
        self.avgpool = nn.AdaptiveAvgPool2d((2, 2))
        self.upsample = DUpsampling(embedding_dim, volumn_size // self.patch_dim)
        self.register_buffer("pos", sinusoid_table(n_mod * 4, embedding_dim), persistent=False)

    def forward(self, contents):
        tok = torch.cat([self.avgpool(c).permute(0, 2, 3, 1).reshape(c.size(0), -1, self.d)
                         for c in contents], 1)
        out = self.fusion_block(self.dropout(tok + self.pos[:, :tok.size(1)]))
        n = self.patch_dim ** 2
        maps = torch.stack([self.upsample(out[:, n * i:n * (i + 1), :].reshape(
            out.size(0), self.patch_dim, self.patch_dim, self.d).permute(0, 3, 1, 2))
            for i in range(len(contents))])
        a = F.softmax(maps, dim=0)                              # modality attention (Eq. 4)
        fused = sum(c * a[i] for i, c in enumerate(contents))
        return fused, a


class GraphConvolution(nn.Module):
    def __init__(self, fin, fout):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(fin, fout))
        stdv = 1.0 / math.sqrt(fout)
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        return adj @ (x.float() @ self.weight.float())


def gen_A(counts_adj, counts_n, t, p):
    """GCN.gen_A: P = M / N (Eq. 5) → binarise at t → re-weight p → + I"""
    n = len(counts_n)
    nums = np.asarray(counts_n, np.float64)[:, None]
    adj = np.divide(np.asarray(counts_adj, np.float64), nums, out=np.zeros((n, n)),
                    where=nums > 0)
    adj = (adj >= t).astype(np.float64)
    adj = adj * p / (adj.sum(0, keepdims=True) + 1e-6)
    return adj + np.identity(n)


def gen_adj(A):
    D = torch.diag(torch.pow(A.sum(1).float(), -0.5))
    return (A @ D).t() @ D


class SSLMissNet(nn.Module):
    def __init__(self, emb, A, gen):
        super().__init__()
        self.resnet_t1c = resnet34_tv()
        self.resnet_flair = resnet34_tv()
        self.ssl = SSLNet(gen)
        self.fusion4 = BFCM(embedding_dim=512, volumn_size=S // 16)
        self.gc1 = GraphConvolution(emb.shape[1], 384)
        self.gc2 = GraphConvolution(384, 512)
        self.relu = nn.LeakyReLU(0.2)
        self.register_buffer("inp", torch.tensor(emb, dtype=torch.float32))
        self.register_buffer("adj", gen_adj(torch.tensor(A, dtype=torch.float32)))

    def train(self, mode=True):
        super().train(mode)
        if args.ssl_freeze == "paper":
            self.ssl.eval()                                     # frozen [P]
        return self

    @staticmethod
    def branch(net, x):
        x = net.relu(net.bn1(net.conv1(x)))                      # no max-pool [C]
        return net.layer4(net.layer3(net.layer2(net.layer1(x))))

    def complete(self, t1c, flair, md):
        """md per slice: −1 both present, 0 FLAIR missing, 1 T1C missing; the missing image
        (zeros) + mask → SSL reconstruction replaces it"""
        if not bool((md >= 0).any()):
            return t1c, flair
        mk = self.ssl.mask[1]
        if args.ssl_freeze == "paper":
            idx = torch.nonzero(md >= 0).flatten()
            m = md[idx]
            with torch.no_grad():
                fl = flair[idx] + (m == 0).view(-1, 1, 1, 1).to(flair.dtype) * mk
                tc = t1c[idx] + (m == 1).view(-1, 1, 1, 1).to(t1c.dtype) * mk
                rec = self.ssl(torch.cat([fl, tc], 1)).float()
            flair, t1c = flair.clone(), t1c.clone()
            j0, j1 = idx[m == 0], idx[m == 1]
            flair[j0] = rec[m == 0, :3]
            t1c[j1] = rec[m == 1, 3:]
            return t1c, flair
        # train.py: one slice at a time, decoder blocks and mask trainable, encoder frozen
        flair, t1c = flair.clone(), t1c.clone()
        for i in torch.nonzero(md >= 0).flatten().tolist():
            fl = flair[i] + (mk if int(md[i]) == 0 else 0)
            tc = t1c[i] + (mk if int(md[i]) == 1 else 0)
            rec = self.ssl(torch.cat([fl, tc], 0)[None]).float()
            if int(md[i]) == 0:
                flair[i] = rec[0, :3]
            else:
                t1c[i] = rec[0, 3:]
        return t1c, flair

    def label_features(self):
        x = self.relu(self.gc1(self.inp, self.adj))
        return self.gc2(x, self.adj)                            # (n_nodes, 512)

    def forward(self, t1c, flair, md):
        t1c, flair = self.complete(t1c, flair, md)
        c = [self.branch(self.resnet_t1c, t1c), self.branch(self.resnet_flair, flair)]
        fused, _ = self.fusion4(c)
        feat = F.adaptive_avg_pool2d(fused, 1).flatten(1)
        return feat.float() @ self.label_features().t()          # (B, n_nodes), Eq. 6


def ml_loss(logits, targets):
    """train.py ML_loss: Hill loss on negatives + focal-margin loss on positives, sum"""
    pred_pos = torch.sigmoid(logits - args.margin)
    pred_neg = torch.sigmoid(logits)
    focal_weight = ((1 - pred_pos) * targets + (1 - targets)) ** args.gamma
    los_pos = targets * torch.log(pred_pos)
    los_neg = (1 - targets) * -(args.lamb - pred_neg) * pred_neg ** 2
    return (-(los_pos + los_neg) * focal_weight).sum()


def add_weight_decay(model, weight_decay):
    """utils.add_weight_decay: no decay on 1-D weights and biases"""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim == 1 or name.endswith(".bias") else decay).append(p)
    return [{"params": no_decay, "weight_decay": 0.0},
            {"params": decay, "weight_decay": weight_decay}]


class EarlyStopping:
    """train.py / pretrain.py EarlyStopping, verbatim rule (higher score = better)"""

    def __init__(self, patience):
        self.patience, self.counter, self.best, self.stop = patience, 0, None, False

    def __call__(self, score):
        if self.best is None:
            self.best = score
        elif score < self.best:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        else:
            self.best, self.counter = score, 0

    def state(self):
        return {"patience": self.patience, "counter": self.counter, "best": self.best,
                "stop": self.stop}

    def load(self, s):
        self.patience, self.counter, self.best, self.stop = (s["patience"], s["counter"],
                                                             s["best"], s["stop"])


# ═════════════════════════════════════════════════════════════════════════════
# D. LABEL GRAPH (LGLM) — embeddings and co-occurrence statistics
# ═════════════════════════════════════════════════════════════════════════════
def authors_embeddings():
    raw = base64.b64decode("".join(AUTHORS_EMB_B64))
    if hashlib.sha256(raw).hexdigest()[:16] != AUTHORS_EMB_SHA:
        raise SystemExit("  STOP: embedded label vectors corrupted (sha mismatch)")
    E = np.frombuffer(raw, dtype="<f4").reshape(7, 300).astype(np.float64)
    if args.w2v:
        E2 = load_authors_pkl(args.w2v).astype(np.float32).astype(np.float64)
        if E2.shape != E.shape or not np.array_equal(E2, E):
            raise SystemExit(f"  STOP: {args.w2v} differs from the embedded vectors")
        log(f"   label vectors identical to {args.w2v}")
    return E


def load_authors_pkl(path):
    """the authors' numpy pickle, read with a whitelist (no arbitrary code)"""
    import pickle

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if module in ("numpy.core.multiarray", "numpy._core.multiarray") and \
                    name == "_reconstruct":
                from numpy.core import multiarray
                return multiarray._reconstruct
            if module == "numpy" and name in ("ndarray", "dtype"):
                return getattr(np, name)
            raise pickle.UnpicklingError(f"blocked {module}.{name}")

    with open(path, "rb") as f:
        return np.asarray(Safe(f).load())


def label_embeddings():
    if args.label_emb == "onehot":
        return np.eye(len(NODES))
    E = authors_embeddings()
    # rows: 0 IDH-mut, 1 IDH-wt, 2 codel, 3 intact, 4 oligodendroglioma, 5 astrocytoma, 6 GBM
    return np.stack([E[0], E[1], E[2], E[3], (E[4] + E[5]) / 2.0, E[6]])


def label_matrix(ctx, idx):
    """multi-hot node targets per patient (missing label → zeros for that task)"""
    L = np.zeros((len(idx), len(NODES)), np.float32)
    for r, i in enumerate(idx):
        for t in ctx.tasks:
            v = int(ctx.y[t][i])
            if v in (0, 1):
                L[r, NODE_OF[(t, v)]] = 1.0
    return L


def label_graph(ctx):
    L = label_matrix(ctx, ctx.train_idx).astype(np.float64)
    M = L.T @ L
    np.fill_diagonal(M, 0)
    N = L.sum(0)
    A = gen_A(M, N, args.gcn_t, args.gcn_p)
    write_json(os.path.join(args.out, "gcn_graph.json"),
               {"nodes": NODES, "counts_N": N.tolist(), "cooccurrence_M": M.tolist(),
                "A": np.round(A, 6).tolist(), "t": args.gcn_t, "p": args.gcn_p,
                "source": "training patients only", "embedding": args.label_emb})
    return A


# ═════════════════════════════════════════════════════════════════════════════
# E. METRICS
# ═════════════════════════════════════════════════════════════════════════════
def _ranks(P):
    from scipy.stats import rankdata
    return rankdata(np.asarray(P, dtype=np.float64), axis=-1)      # float64 ranks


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
    bs = ((R * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * (Y.shape[1] - n1))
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


def has_input(combo):
    return combo[0] == "1" or combo[1] == "1"                 # FLAIR or T1ce


def pattern_of(combo):
    """15 subsets → the four input situations of a T1C + FLAIR model"""
    tc, fl = combo[1] == "1", combo[0] == "1"
    return "both" if (tc and fl) else "t1c" if tc else "flair" if fl else "none"


def aggregate(aucs, with_input=False):
    def m(keys):
        v = [aucs[k] for k in keys if k in aucs and np.isfinite(aucs[k])]
        return float(np.mean(v)) if len(v) == len(keys) else float("nan")
    out = {"all4": aucs.get("1111", np.nan), "drop_one_mean": m(DROP_ONE),
           "mean15": m(COMBO_KEYS), "with_t1ce_mean": m(WITH_T1CE),
           "without_t1ce_mean": m(WITHOUT_T1CE)}
    if with_input:
        keys = [k for k in COMBO_KEYS if has_input(k)]
        out["mean_with_input"] = m(keys)
        out["n_no_input"] = len(COMBO_KEYS) - len(keys)
    return out


def paired_contrast(y, PA, PB, n_boot, seed):
    """ΔAUC = A − B per subset and aggregates; class-stratified paired bootstrap."""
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

    def row(obs, dist, a=np.nan, b=np.nan):
        dist = np.asarray(dist)
        p_one = (1 + np.sum(dist <= 0)) / (1 + len(dist))
        p_two = min(1.0, 2 * min((1 + np.sum(dist <= 0)), (1 + np.sum(dist >= 0)))
                    / (1 + len(dist)))
        return {"auc_a": a, "auc_b": b, "delta": float(obs),
                "lo": float(np.percentile(dist, 2.5)), "hi": float(np.percentile(dist, 97.5)),
                "p_one_sided_a_gt_b": float(p_one), "p_two_sided": float(p_two)}

    rows = [{"subset": c, "mods": MODS_LABEL[c], **row(d0[k], D[:, k], float(a0[k]),
                                                       float(b0[k]))}
            for k, c in enumerate(COMBO_KEYS)]
    rows += [{"subset": g, "mods": g, **row(g0[g], G[g], float(np.mean(a0[gi[g]])),
                                              float(np.mean(b0[gi[g]])))} for g in groups]
    return rows


# ═════════════════════════════════════════════════════════════════════════════
# F. PREDICTION — patient = mean over its slices of the per-task softmax [C test.py]
# ═════════════════════════════════════════════════════════════════════════════
def task_probs(logits):
    """softmax over each task's two nodes → P(our label 1)"""
    out = {}
    for t, (ip, ineg) in TASK_NODES.items():
        out[t] = F.softmax(logits[:, [ip, ineg]].float(), 1)[:, 0]
    return out


@torch.no_grad()
def predict(model, cache, idx, patterns=("both", "t1c", "flair", "none"), md_fixed=None):
    """{pattern: {task: (n,)}}; md_fixed (per patient −1/0/1) overrides the pattern for the
    'arm' pattern used by the paper_md validation"""
    model.eval()
    res = {pt: {t: np.zeros(len(idx), np.float32) for t in TASK_ORDER} for pt in patterns}
    for pt in patterns:
        if pt == "none":                       # identical (empty) input for every patient
            z = torch.zeros((1, 3, S, S), device=DEV)
            with autocast():
                lg = model(z, z, torch.full((1,), -1, device=DEV, dtype=torch.long))
            pr = task_probs(lg)
            for t in TASK_ORDER:
                res[pt][t][:] = float(pr[t][0])
            continue
        for j, i in enumerate(idx):
            sl = cache.items[i]["x"]
            md_i = {"both": -1, "t1c": 0, "flair": 1}.get(pt, -1)
            if pt == "arm":
                md_i = int(md_fixed[j])
            acc = {t: 0.0 for t in TASK_ORDER}
            for b0 in range(0, len(sl), args.eval_batch):
                t1c, flair = gpu_images(list(sl[b0:b0 + args.eval_batch]))
                if md_i == 0:
                    flair = torch.zeros_like(flair)
                elif md_i == 1:
                    t1c = torch.zeros_like(t1c)
                md = torch.full((len(t1c),), md_i, device=DEV, dtype=torch.long)
                with autocast():
                    lg = model(t1c, flair, md)
                pr = task_probs(lg)
                for t in TASK_ORDER:
                    acc[t] += float(pr[t].sum())
            for t in TASK_ORDER:
                res[pt][t][j] = acc[t] / len(sl)
    return res


def by_combo(pred):
    return {c: pred[pattern_of(c)] for c in COMBO_KEYS}


# ═════════════════════════════════════════════════════════════════════════════
# G. TRAINING
# ═════════════════════════════════════════════════════════════════════════════
class Ctx:
    """shared state of a run"""


def slice_index(cache, idx):
    return np.array([(i, k) for i in idx for k in range(cache.items[i]["n"])], dtype=np.int64)


def missing_assignment(ctx, arm):
    """per patient: −1 complete, 0 FLAIR missing, 1 T1C missing (paper_md: the paper's rate,
    half each, fixed per patient, seeded)"""
    md = -np.ones(len(ctx.ids), np.int64)
    rate = ARMS[arm]["miss"] if ARMS[arm]["miss"] is not None else args.miss_rate
    if rate > 0:
        rng = np.random.default_rng(args.train_seed + 7)
        for i in list(ctx.train_idx) + list(ctx.val_idx):
            if rng.random() < rate:
                md[i] = int(rng.random() < 0.5)
    return md


def pretrain(ctx):
    """self-supervised completion network, pretrain.py"""
    pdir = os.path.join(args.out, "pretrain")
    os.makedirs(pdir, exist_ok=True)
    cfg = {"version": "1", "pt_epochs": args.pt_epochs, "pt_batch": args.pt_batch,
           "pt_lr": args.pt_lr, "pt_patience": args.pt_patience, "pt_es": args.pt_es,
           "ssl_mask": args.ssl_mask, "img": S, "crop": args.crop, "pct": list(PCT),
           "slice_step": args.slice_step,
           "aug": not args.no_aug, "train_sha": ctx.train_sha, "seed": args.train_seed,
           "imagenet": not args.no_pretrained}
    guard_config(pdir, cfg)
    best_p, last_p = os.path.join(pdir, "best.pt"), os.path.join(pdir, "last.pt")
    if os.path.exists(os.path.join(pdir, "done.json")):
        log("[pretrain] finished earlier — skipped")
        return True
    seed_all(args.train_seed)
    gen = torch.Generator().manual_seed(args.train_seed)
    net = SSLNet(gen).to(DEV)
    opt = torch.optim.Adam(add_weight_decay(net, args.pt_lr), lr=args.pt_lr, weight_decay=0)
    sl = slice_index(ctx.cache, ctx.train_idx)
    spe = math.ceil(len(sl) / args.pt_batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.pt_lr, epochs=args.pt_epochs,
                                                steps_per_epoch=spe, pct_start=0.2)
    scaler = make_scaler()
    es = EarlyStopping(args.pt_patience)
    rng = np.random.default_rng(args.train_seed)
    start, best, hist, ep_h = 0, float("inf"), [], 0.0
    if os.path.exists(last_p):
        ck = load_pt(last_p)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        set_torch_rng(ck.get("torch_rng"))
        es.load(ck["es"])
        start, best, hist, ep_h = ck["epoch"], ck["best"], ck["history"], ck.get("ep_h", 0.0)
        log(f"[pretrain] resumed at epoch {start}/{args.pt_epochs} (best loss {best:.5f})")
    log(f"[pretrain] SSL completion network: {len(ctx.train_idx)} training patients, "
        f"{len(sl)} slices, batch {args.pt_batch} ({spe} steps/epoch), lr {args.pt_lr}, "
        f"OneCycle, ≤ {args.pt_epochs} epochs, masking '{args.ssl_mask}'")
    for ep in range(start, args.pt_epochs):
        if session_over(ep_h):
            log(f"[pretrain] session limit — stopped before epoch {ep + 1}; rerun with "
                f"--resume-from to continue")
            return False
        net.train()
        t_ep, tot = time.time(), 0.0
        perm = rng.permutation(len(sl))
        for b0 in range(0, len(perm), args.pt_batch):
            keys = sl[perm[b0:b0 + args.pt_batch]]
            t1c, flair = gpu_images([ctx.cache.items[i]["x"][k] for i, k in keys], rng)
            m_d = int(rng.choice([0, 1]))                  # random.choice([0, 1]) per batch
            with autocast():
                rec = net(net.masked_input(flair, t1c, m_d))
            loss = F.mse_loss(rec.float(), torch.cat([flair, t1c], 1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
        ep_loss = tot / spe
        ep_h = (time.time() - t_ep) / 3600
        rec_h = {"epoch": ep + 1, "loss": ep_loss, "lr": sched.get_last_lr()[0],
                 "sec": ep_h * 3600}
        if ep_loss < best:
            best = ep_loss
            save_pt(best_p, model=net.state_dict(), epoch=ep + 1, loss=ep_loss)
            rec_h["best"] = 1
        # pretrain.py: early_stopping(best_SSIM) with a higher-is-better rule
        es(best if args.pt_es == "code" else -best)
        hist.append(rec_h)
        SESSION["epochs"] += 1
        save_pt(last_p, model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                scaler=scaler.state_dict(), rng=rng.bit_generator.state, es=es.state(),
                torch_rng=torch_rng_state(), epoch=ep + 1, best=best, history=hist, ep_h=ep_h)
        pd.DataFrame(hist).to_csv(os.path.join(pdir, "history.csv"), index=False)
        if (ep + 1) % 5 == 0 or ep == start or es.stop:
            log(f"[pretrain] ep {ep + 1:>3}/{args.pt_epochs}  MSE {ep_loss:.5f}  best "
                f"{best:.5f}  {ep_h * 60:.1f} min" + ("  *best" if rec_h.get("best") else ""))
        if es.stop:
            log(f"[pretrain] early stopping ({args.pt_es} rule) after epoch {ep + 1}")
            break
    write_json(os.path.join(pdir, "done.json"), {"epochs": len(hist), "best_loss": best})
    log(f"[pretrain] done; best epoch loss {best:.5f}")
    return True


def build_model(ctx_A, emb):
    gen = torch.Generator().manual_seed(args.train_seed)
    model = SSLMissNet(emb, ctx_A, gen).to(DEV)
    p = os.path.join(args.out, "pretrain", "best.pt")
    if not os.path.exists(p):
        raise SystemExit(f"  STOP: {p} missing — run the pretrain stage first")
    model.ssl.load_state_dict(load_pt(p)["model"])
    if args.ssl_freeze == "paper":
        for q in model.ssl.parameters():
            q.requires_grad = False
    else:
        for q in model.ssl.encoder.parameters():               # train.py
            q.requires_grad = False
    return model


def trainable_state(model):
    sd = model.state_dict()
    if args.ssl_freeze == "paper":                             # frozen part = pretrain/best.pt
        sd = {k: v for k, v in sd.items() if not k.startswith("ssl.")}
    return sd


def load_into(model, sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("ssl.")] + list(unexpected)
    if bad:
        raise SystemExit(f"  STOP: checkpoint does not fit the model ({bad[:4]})")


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


def arm_config(ctx, arm):
    return {"version": "1", "arm": arm, "epochs": args.epochs, "batch": args.batch,
            "micro_batch": MB, "lr": args.lr, "patience": args.patience,
            "ssl_freeze": args.ssl_freeze, "ssl_mask": args.ssl_mask,
            "miss_rate": ARMS[arm]["miss"] if ARMS[arm]["miss"] is not None else args.miss_rate,
            "gcn": [args.gcn_t, args.gcn_p], "loss": [args.lamb, args.margin, args.gamma],
            "label_emb": args.label_emb, "img": S, "crop": args.crop, "pct": list(PCT),
            "slice_step": args.slice_step,
            "aug": not args.no_aug, "seed": args.train_seed, "train_sha": ctx.train_sha,
            "val_sha": ctx.val_sha, "lock_sha": ctx.lock_sha, "tasks": ctx.task_cols,
            "imagenet": not args.no_pretrained}


def val_index(model, ctx, md_val):
    """train.py selection index: (mean ACC + mean AUC) / 2 over the tasks, per patient"""
    pr = predict(model, ctx.cache, ctx.val_idx, patterns=("arm",), md_fixed=md_val)["arm"]
    accs, aucs, per = [], [], {}
    for t in ctx.tasks:
        yv = ctx.y[t][ctx.val_idx]
        m = yv >= 0
        if m.sum() >= 5 and len(np.unique(yv[m])) == 2:
            a = auc(yv[m], pr[t][m])
            c = float(((pr[t][m] >= 0.5).astype(int) == yv[m]).mean())   # arg-max decision
            aucs.append(a)
            accs.append(c)
            per[t] = a
    if not aucs:
        return float("nan"), per
    return (float(np.mean(accs)) + float(np.mean(aucs))) / 2, per


def train_arm(ctx, arm, A, emb):
    adir = os.path.join(args.out, arm)
    os.makedirs(adir, exist_ok=True)
    guard_config(adir, arm_config(ctx, arm))
    final_p, last_p, best_p = (os.path.join(adir, f) for f in ("final.pt", "last.pt", "best.pt"))
    if os.path.exists(final_p):
        log(f"[train] {arm}: finished earlier — skipped")
        return True
    k_arm = list(ARMS).index(arm)
    seed_all(args.train_seed + 100 * k_arm)
    model = build_model(A, emb)
    opt = torch.optim.Adam(add_weight_decay(model, args.lr), lr=args.lr, weight_decay=0)
    md_all = missing_assignment(ctx, arm)
    sl = slice_index(ctx.cache, ctx.train_idx)
    spe = math.ceil(len(sl) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=spe, pct_start=0.2)
    scaler = make_scaler()
    es = EarlyStopping(args.patience)
    rng = np.random.default_rng(args.train_seed + 100 * k_arm)
    Lall = torch.tensor(label_matrix(ctx, range(len(ctx.ids))), device=DEV)
    start, best_idx, best_ep, hist, ep_h = 0, 0.0, 0, [], 0.0
    if os.path.exists(last_p):
        ck = load_pt(last_p)
        load_into(model, ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        set_torch_rng(ck.get("torch_rng"))
        es.load(ck["es"])
        start, best_idx, best_ep, hist, ep_h = (ck["epoch"], ck["best_idx"], ck["best_epoch"],
                                               ck["history"], ck.get("ep_h", 0.0))
        log(f"[train] {arm}: resumed at epoch {start}/{args.epochs} (best index {best_idx:.4f} "
            f"at epoch {best_ep})")
    n_miss = int((md_all[ctx.train_idx] >= 0).sum())
    log(f"[train] {arm}: {ARMS[arm]['desc']}; {len(ctx.train_idx)} patients ({n_miss} with a "
        f"missing sequence), {len(sl)} slices, batch {args.batch} (micro {MB}), {spe} steps/"
        f"epoch, lr {args.lr}, ≤ {args.epochs} epochs, patience {args.patience}")
    md_val = md_all[ctx.val_idx]
    stopped = es.stop
    n_sat = sum(1 for _ in itertools.takewhile(lambda r: r.get("mean_sigmoid_neg", 0) > 0.98,
                                               reversed(hist)))
    for ep in range(start, args.epochs):
        if stopped:
            break
        if session_over(ep_h):
            log(f"[train] {arm}: session limit — stopped before epoch {ep + 1}; rerun with "
                f"--resume-from to continue")
            return False
        model.train()
        t_ep, tot = time.time(), 0.0
        ps = np.zeros(4)            # Σσ(logit) positives, n positives, Σσ negatives, n negatives
        perm = rng.permutation(len(sl))
        for b0 in range(0, len(perm), args.batch):
            keys = sl[perm[b0:b0 + args.batch]]
            t1c, flair = gpu_images([ctx.cache.items[i]["x"][k] for i, k in keys], rng)
            md = torch.tensor(md_all[keys[:, 0]], device=DEV)
            flair = torch.where((md == 0).view(-1, 1, 1, 1), torch.zeros_like(flair), flair)
            t1c = torch.where((md == 1).view(-1, 1, 1, 1), torch.zeros_like(t1c), t1c)
            tg = Lall[torch.from_numpy(keys[:, 0]).to(DEV)]
            opt.zero_grad(set_to_none=True)
            lsum = 0.0
            for m0 in range(0, len(keys), MB):
                s_ = slice(m0, m0 + MB)
                with autocast():
                    lg = model(t1c[s_], flair[s_], md[s_])
                loss = ml_loss(lg.float(), tg[s_])
                scaler.scale(loss).backward()
                lsum += float(loss.detach())
                with torch.no_grad():
                    pg, tt = torch.sigmoid(lg.float()), tg[s_]
                    ps += [float((pg * tt).sum()), float(tt.sum()),
                           float((pg * (1 - tt)).sum()), float((1 - tt).sum())]
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += lsum
        vi, per = val_index(model, ctx, md_val)
        p_pos, p_neg = ps[0] / max(ps[1], 1), ps[2] / max(ps[3], 1)
        rec = {"epoch": ep + 1, "loss": tot / spe, "lr": sched.get_last_lr()[0],
               "mean_sigmoid_pos": p_pos, "mean_sigmoid_neg": p_neg,
               "val_index": vi, **{f"val_auc_{t}": v for t, v in per.items()}}
        n_sat = n_sat + 1 if p_neg > 0.98 else 0
        if p_neg > 0.98:
            # the negative term (λ − p) p² has no gradient once σ → 1: every node "present"
            log(f"[warn] {arm} epoch {ep + 1}: mean σ(logit) of negative labels {p_neg:.3f} — "
                f"logits saturated, the ML loss gives ~no gradient (see history.csv)")
        if np.isfinite(vi) and best_idx < vi:                  # save_checkpoint(index='Best')
            best_idx, best_ep = vi, ep + 1
            save_pt(best_p, model=trainable_state(model), epoch=ep + 1, index=vi)
            rec["best"] = 1
        es(vi if np.isfinite(vi) else -np.inf)
        ep_h = (time.time() - t_ep) / 3600
        rec["sec"] = ep_h * 3600
        hist.append(rec)
        SESSION["epochs"] += 1
        save_pt(last_p, model=trainable_state(model), opt=opt.state_dict(),
                sched=sched.state_dict(), scaler=scaler.state_dict(),
                rng=rng.bit_generator.state, es=es.state(), torch_rng=torch_rng_state(),
                epoch=ep + 1, best_idx=best_idx,
                best_epoch=best_ep, history=hist, ep_h=ep_h)
        pd.DataFrame(hist).to_csv(os.path.join(adir, "history.csv"), index=False)
        if (ep + 1) % 5 == 0 or ep == start or rec.get("best") or es.stop:
            vt = " ".join("%s %.3f" % (t, v) for t, v in per.items())
            log(f"[train] {arm} ep {ep + 1:>3}/{args.epochs}  loss {rec['loss']:.2f}  "
                f"σ pos/neg {p_pos:.2f}/{p_neg:.2f}  {ep_h * 60:.1f} min  val[{vt}] index {vi:.3f}"
                + ("  *best" if rec.get("best") else ""))
        stopped = es.stop
        if stopped:
            log(f"[train] {arm}: early stopping after epoch {ep + 1}")
        if args.collapse_stop and n_sat >= args.collapse_stop and not stopped:
            write_json(os.path.join(adir, "collapse_stop.json"),
                       {"epoch": ep + 1, "mean_sigmoid_neg": p_neg, "lr": args.lr,
                        "best_epoch": best_ep})
            log(f"[train] {arm}: logits saturated for {n_sat} epochs in a row — training ended "
                f"by --collapse-stop (best checkpoint: epoch {best_ep}); disclose it")
            stopped = True
    save_pt(final_p, model=trainable_state(model), epoch=len(hist))
    if not os.path.exists(best_p):
        shutil.copy(final_p, best_p)
    log(f"[train] {arm}: done; best validation index {best_idx:.4f} at epoch {best_ep}")
    return True


# ═════════════════════════════════════════════════════════════════════════════
# H. INTERNAL (LOCK) EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
def arm_label(arm, ck):
    return f"sslmiss_{arm}" + ("" if ck == "best" else "_final")


INFERENCE_KEYS = {"img": "--img-size", "crop": "--crop", "pct": "--pct",
                  "label_emb": "--label-emb", "ssl_freeze": "--ssl-freeze",
                  "slice_step": "--slice-step"}


def check_inference_settings(arm):
    """settings that change what the trained model sees must match its training run"""
    p = os.path.join(args.out, arm, "run_config.json")
    if not os.path.exists(p):
        return
    with open(p) as f:
        cfg = json.load(f)
    now = {"img": S, "crop": args.crop, "pct": list(PCT), "label_emb": args.label_emb,
           "ssl_freeze": args.ssl_freeze, "slice_step": args.slice_step}
    bad = [f"{INFERENCE_KEYS[k]} {cfg[k]}" for k in now if k in cfg and cfg[k] != now[k]]
    if bad:
        raise SystemExit(f"  STOP: {arm} was trained with {', '.join(bad)} — pass the same "
                         f"settings for evaluation.")


def load_model(arm, ck, A, emb):
    p = os.path.join(args.out, arm, f"{ck}.pt")
    if not os.path.exists(p):
        return None, None
    check_inference_settings(arm)
    pl = load_pt(p)
    IMAGENET["on"] = False                  # every weight comes from the checkpoints
    try:
        m = build_model(A, emb)
    finally:
        IMAGENET["on"] = True
    load_into(m, pl["model"])
    m.eval()
    return m, int(pl.get("epoch", -1))


def cls_rows(label, set_name, ys, probs, thr, val_auc, keep=None, stratified=False):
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
                        "mods": MODS_LABEL[c], "input": "yes" if has_input(c) else "none",
                        "n": int(m.sum()), "n_pos": int((y[m] == 1).sum()),
                        "thr": thr[t][c], "val_auc": val_auc[t][c], "auc": auc(y[m], pp),
                        "auc_lo": lo, "auc_hi": hi, **thr_metrics(y[m], pp, thr[t][c])})
    return out


def summary_table(res, extra_cols=()):
    out = []
    for keys, r in res.groupby(["arm", "set", "task"] + list(extra_cols), sort=False):
        arm_l, st, t = keys[:3]
        r = r.set_index("combo")
        ag = aggregate(r.auc.to_dict(), with_input=True)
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


def evaluate(ctx, A, emb):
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
            model, ep = load_model(arm, ck, A, emb)
            if model is None:
                continue
            label = arm_label(arm, ck)
            log(f"[eval] {label} (epoch {ep}): validation + lock, 4 input situations → 15 "
                f"subsets")
            vp = by_combo(predict(model, ctx.cache, ctx.val_idx))
            lp = by_combo(predict(model, ctx.cache, ctx.lock_idx))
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
                rows += cls_rows(label, g, ys_lock, lp, thr, vauc, keep)
            pd.DataFrame([{"pid": ctx.ids[i], "site": "EGD" if ctx.site[i] == 0 else "UTSW",
                           "combo": c, "mods": MODS_LABEL[c], "task": t,
                           "y": int(ctx.y[t][i]), "prob": float(lp[c][t][j])}
                          for c in COMBO_KEYS for t in ctx.tasks
                          for j, i in enumerate(ctx.lock_idx)]
                         ).to_csv(os.path.join(args.out, f"ssl_probs_{label}_lock.csv"),
                                  index=False)
            write_json(p_thr, thr_all)
            res = pd.DataFrame(rows)
            res.to_csv(os.path.join(args.out, "ssl_lock_all_subsets.csv"), index=False)
            summary_table(res).to_csv(os.path.join(args.out, "ssl_summary.csv"), index=False)
            pd.DataFrame(val_rows).to_csv(os.path.join(args.out, "ssl_val_probs.csv"),
                                          index=False)
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
    if rows:
        report_lock(pd.DataFrame(rows))


def report_lock(res):
    pd.set_option("display.width", 220)
    summ = summary_table(res)
    print("\n" + "=" * 110)
    print("  LOCK — SSL-MISS-Net re-implementation (AUC; thresholds = validation Youden)")
    print("=" * 110)
    for st in ("lock", "lock_EGD", "lock_UTSW"):
        s = summ[summ.set == st]
        if s.empty:
            continue
        print(f"\n  {st}")
        print(s[["arm", "task", "n", "n_pos", "all4_auc", "all4_ci", "drop_one_mean", "mean15",
                 "with_t1ce_mean", "without_t1ce_mean", "mean_with_input", "n_no_input",
                 "worst_subset", "worst_auc"]].round(3).to_string(index=False))
    print("\n  Published (their data, slice-level CV, pathology type instead of grade; context "
          "only):")
    for k, v in PUBLISHED.items():
        print(f"    {k:<30} IDH {v['idh']:.2f}  1p/19q {v['codel']:.2f}  pathology type "
              f"{v['grade']:.2f}")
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
    m.to_csv(os.path.join(args.out, "ssl_vs_ours.csv"), index=False)
    print("\n  Lock AUC — SSL-MISS-Net arms vs our deep arm (same patients, same subsets)")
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
        log("[compare] --ours-probs not given — paired lock test skipped (use "
            "deep_lock_probs_final.csv from export_lock_probs.py)")
        return
    o = pd.read_csv(args.ours_probs, dtype={"pid": str, "combo": str})
    o["combo"] = o.combo.str.zfill(4)
    rows = []
    for arm in ARM_LIST:
        for ck in ("best", "final"):
            label = arm_label(arm, ck)
            fp = os.path.join(args.out, f"ssl_probs_{label}_lock.csv")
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
                    raise SystemExit(f"  STOP: labels differ between our and SSL-MISS-Net's "
                                     f"probability files for task {t} (e.g. {bad[:3]}).")
                y = lab_w.loc[pids].values.astype(int)
                keep = y >= 0
                pids = [p for p, k in zip(pids, keep) if k]
                y = y[keep]
                if any(c not in set(ot.combo) or c not in set(wt.combo) for c in COMBO_KEYS) \
                        or len(np.unique(y)) < 2:
                    log(f"[compare] {t} vs {label}: incomplete subsets or one class — skipped")
                    continue
                PA = np.stack([ot[ot.combo == c].set_index("pid").prob.loc[pids].values
                               for c in COMBO_KEYS])
                PB = np.stack([wt[wt.combo == c].set_index("pid").prob.loc[pids].values
                               for c in COMBO_KEYS])
                for r in paired_contrast(y, PA, PB, args.n_boot, args.seed):
                    rows.append({"task": t, "a": "ours_deep", "b": label, "n": len(y),
                                 "n_pos": int(y.sum()), **r})
    if not rows:
        log("[compare] no SSL-MISS-Net probability files found — run eval first")
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "ssl_paired_vs_ours_lock.csv"), index=False)
    print("\n  Paired ΔAUC on the lock: ours − SSL-MISS-Net (class-stratified bootstrap, "
          f"{args.n_boot} resamples; best-index checkpoints, every row in the CSV)")
    s = df[df.subset.isin(["ALL4", "Mean15", "with_T1ce(8)", "without_T1ce(7)", "drop_one(4)"])
           & ~df.b.str.endswith("_final")]
    print(s[["task", "b", "subset", "auc_a", "auc_b", "delta", "lo", "hi",
             "p_one_sided_a_gt_b", "p_two_sided"]].round(4).to_string(index=False))
    log(f"[compare] → {args.out}/ssl_paired_vs_ours_lock.csv")


# ═════════════════════════════════════════════════════════════════════════════
# J. EXTERNAL COHORT (UCSF-PDGM)
# ═════════════════════════════════════════════════════════════════════════════
def run_external():
    d = args.external_dir
    if not d:
        raise SystemExit("  STOP: --stages external needs --external-dir")
    paths = {f: os.path.join(args.out, f) for f in ("thresholds.json", "tasks.json",
                                                    "gcn_graph.json")}
    for p in paths.values():
        if not os.path.exists(p):
            raise SystemExit(f"  STOP: {p} missing — run the eval stage first and pass that "
                             f"output with --resume-from.")
    with open(paths["thresholds.json"]) as f:
        thr_all = json.load(f)
    with open(paths["tasks.json"]) as f:
        task_cols = json.load(f)
    with open(paths["gcn_graph.json"]) as f:
        g = json.load(f)
    A = np.array(g["A"])
    if g.get("embedding") != args.label_emb:
        raise SystemExit(f"  STOP: the run used --label-emb {g.get('embedding')}")
    emb = label_embeddings()
    lab = pd.read_csv(os.path.join(d, "labels.csv"), dtype={"patient_id": str, "brats21_id": str})
    cdir = os.path.join(d, "cases") if os.path.isdir(os.path.join(d, "cases")) else d
    have = {f[:-4] for f in os.listdir(cdir) if f.endswith(".npz") and not f.startswith(".")}
    ids = sorted(p for p in lab.patient_id if p in have)
    lab = lab.set_index("patient_id").loc[ids]
    cols = dict(task_cols)
    if args.codel_col and "codel" in cols:
        cols["codel"] = args.codel_col
    for t, c in cols.items():
        if c not in lab.columns:
            raise SystemExit(f"  STOP: {d}/labels.csv has no column '{c}' for task {t}.")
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
    cache = SliceCache([case_path(d, p) for p in ids], name)
    fb = cache.qc(range(len(ids)), name)
    if fb:
        log(f"   {len(fb)} patients without a usable mask → central brain slices: "
            f"{[ids[i] for i in fb][:10]}")
    ours = None
    if args.ours_ext_pred:
        ours = pd.read_csv(args.ours_ext_pred, dtype={"patient_id": str, "combo": str})
        ours["combo"] = ours.combo.astype(str)
        num = ours.combo.str.fullmatch(r"\d{1,4}")
        ours.loc[num, "combo"] = ours.loc[num, "combo"].str.zfill(4)
        log(f"   our predictions: {ours.patient_id.nunique()} patients — paired tests use the "
            f"intersection")
    rows, pred_rows, con_rows = [], [], []
    all_idx = list(range(len(ids)))
    for arm in ARM_LIST:
        for ck in ("best", "final"):
            label = arm_label(arm, ck)
            if label not in thr_all:
                log(f"[external] {label}: no thresholds — skipped")
                continue
            model, ep = load_model(arm, ck, A, emb)
            if model is None:
                continue
            log(f"[external] {label} (epoch {ep}) on {name}")
            px = by_combo(predict(model, cache, all_idx))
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
                                     "input": "yes" if has_input(c) else "none",
                                     "n": int(m.sum()), "n_pos": int(yy.sum()),
                                     "prevalence": float(yy.mean()), "auc": auc(yy, pp),
                                     "auc_lo": lo, "auc_hi": hi, "thr": th,
                                     **thr_metrics(yy, pp, th),
                                     "brier": float(np.mean((pp - yy) ** 2)),
                                     "mean_prob": float(pp.mean())})
                if ours is not None:
                    ot = ours[ours.task == t]
                    have_p = set(ot.patient_id)
                    ix = [i for i in np.where(y[t] >= 0)[0] if ids[i] in have_p]
                    pid_ok = [ids[i] for i in ix]
                    yy = y[t][ix]
                    if len(pid_ok) >= 10 and len(np.unique(yy)) == 2:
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
                                                     "n": len(yy), "n_pos": int(yy.sum()), **r})
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(os.path.join(args.out, f"ssl_{name}_metrics.csv"),
                                      index=False)
            pd.DataFrame(pred_rows, columns=["patient_id", "arm", "task", "combo", "prob"]) \
                .to_csv(os.path.join(args.out, f"ssl_{name}_predictions.csv"), index=False)
            if con_rows:
                pd.DataFrame(con_rows).to_csv(os.path.join(args.out, f"ssl_{name}_contrasts.csv"),
                                              index=False)
    if not rows:
        log("[external] nothing evaluated")
        return
    res = pd.DataFrame(rows)
    summ = summary_table(res, extra_cols=("subgroup",))
    summ.to_csv(os.path.join(args.out, f"ssl_{name}_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\n" + "=" * 110)
    print(f"  EXTERNAL {name.upper()} — SSL-MISS-Net re-implementation trained on pooled EGD + "
          f"UTSW dev, thresholds from internal validation")
    print("=" * 110)
    for sg in ("all", "tumour_in_crop", "not_brats21"):
        s = summ[summ.subgroup == sg]
        if len(s):
            print(f"\n  subgroup {sg}")
            print(s[["arm", "task", "n", "n_pos", "all4_auc", "all4_ci", "mean15",
                     "with_t1ce_mean", "without_t1ce_mean", "mean_with_input",
                     "worst_subset", "worst_auc"]].round(3).to_string(index=False))
    con = pd.DataFrame(con_rows)
    if len(con):
        print("\n  Paired ΔAUC (class-stratified bootstrap): ours − SSL-MISS-Net, "
              "SSL-MISS-Net − age_only (best-index checkpoints)")
        s = con[con.subset.isin(["ALL4", "Mean15", "with_T1ce(8)", "without_T1ce(7)"])
                & ~con.a.str.endswith("_final") & ~con.b.str.endswith("_final")]
        print(s[["task", "a", "b", "subset", "auc_a", "auc_b", "delta", "lo", "hi",
                 "p_one_sided_a_gt_b", "p_two_sided"]].round(4).to_string(index=False))
    print(f"\n  1p/19q column: {cols.get('codel')}")
    log(f"[external] → {args.out}/ssl_{name}_metrics.csv, _summary.csv, _predictions.csv"
        + (", _contrasts.csv" if len(con) else ""))


# ═════════════════════════════════════════════════════════════════════════════
# K. BENCHMARK
# ═════════════════════════════════════════════════════════════════════════════
def benchmark():
    name = torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu"
    n_tr, n_va = (int(v) for v in args.bench_slices.split(","))
    log(f"[benchmark] device {DEV} ({name}), AMP {AMP}, image {S}², batch {args.batch} "
        f"(micro {MB}); assumed slices: train {n_tr}, validation {n_va}")
    rng = np.random.default_rng(0)
    arrs = [rng.integers(0, 255, (2, 70, 70), dtype=np.uint8) for _ in range(args.batch)]
    gen = torch.Generator().manual_seed(0)

    def timeit(fn, n):
        for _ in range(2):
            fn()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        return (time.time() - t0) / n

    net = SSLNet(gen).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-5)
    scaler = make_scaler()
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def pt_step():
        t1c, flair = gpu_images(arrs[:args.pt_batch], rng)
        with autocast():
            rec = net(net.masked_input(flair, t1c, 0))
        loss = F.mse_loss(rec.float(), torch.cat([flair, t1c], 1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    t_pt = timeit(pt_step, 20)
    mem_pt = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else float("nan")
    h_pt = args.pt_epochs * math.ceil(n_tr / args.pt_batch) * t_pt / 3600
    log(f"[benchmark] pretraining {t_pt * 1000:.0f} ms/step (batch {args.pt_batch}), peak GPU "
        f"{mem_pt:.1f} GB → {h_pt:.1f} h for {args.pt_epochs} epochs (less if it stops early)")
    net = opt = None                                         # free before the next model
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    A = gen_A(np.ones((6, 6)) - np.eye(6), np.full(6, 10.0), args.gcn_t, args.gcn_p)
    model = SSLMissNet(np.random.default_rng(0).normal(size=(6, 300)), A, gen).to(DEV)
    for q in model.ssl.parameters():
        q.requires_grad = False
    opt = torch.optim.Adam(add_weight_decay(model, args.lr), lr=args.lr)
    scaler = make_scaler()
    tg = torch.zeros((args.batch, 6), device=DEV)
    tg[:, [0, 2, 4]] = 1
    model.train()

    def tr_step():
        t1c, flair = gpu_images(arrs, rng)
        md = torch.full((len(t1c),), -1, device=DEV, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        for m0 in range(0, len(t1c), MB):
            s_ = slice(m0, m0 + MB)
            with autocast():
                lg = model(t1c[s_], flair[s_], md[s_])
            scaler.scale(ml_loss(lg.float(), tg[s_])).backward()
        scaler.step(opt)
        scaler.update()

    t_tr = timeit(tr_step, 5)
    mem_tr = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else float("nan")
    model.eval()

    def ev_step():
        with torch.no_grad():
            t1c, flair = gpu_images(arrs[:min(args.eval_batch, len(arrs))])
            md = torch.full((len(t1c),), 0, device=DEV, dtype=torch.long)
            with autocast():
                model(t1c, flair, md)

    t_ev = timeit(ev_step, 5) / min(args.eval_batch, len(arrs))
    ep_h = (math.ceil(n_tr / args.batch) * t_tr + n_va * t_ev) / 3600
    log(f"[benchmark] training {t_tr:.2f} s/step (batch {args.batch}, micro {MB}), peak GPU "
        f"{mem_tr:.1f} GB; evaluation {t_ev * 1000:.1f} ms/slice → {ep_h * 60:.1f} min/epoch "
        f"→ {args.epochs * ep_h:.1f} h per arm for {args.epochs} epochs (less if it stops early)")
    if DEV.type == "cuda" and mem_tr > 13.5:
        log("[benchmark] above ~13.5 GB on a 15 GB T4 — use --micro-batch 16 or 8")
    log(f"[benchmark] lock + validation evaluation ≈ "
        f"{(140 + 61) * 70 * 3 * t_ev / 60:.0f} min per checkpoint (3 input situations)")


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
    ctx = Ctx()
    coh = make_synthetic(os.path.join(args.out, "_synthetic")) if args.selftest \
        else load_cohort()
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
    p_val = os.path.join(args.out, "ssl_val_ids.json")
    if os.path.exists(p_val) and not args.val_ids:
        with open(p_val) as f:
            val_ids = set(json.load(f))
    else:
        val_ids = split_val(ctx.ids, dev, ctx.site, ctx.y)
        write_json(p_val, sorted(val_ids))
    ctx.val_idx = [i for i in dev if ctx.ids[i] in val_ids]
    ctx.lock_sha = sha(sorted(coh["lock_ids"]))
    ctx.val_sha = sha(sorted(val_ids))
    ctx.cache = SliceCache(coh["paths"], "cohort")
    fb = {i for i in range(len(ctx.ids)) if ctx.cache.items[i]["fallback"]}
    ctx.train_idx = [i for i in dev if ctx.ids[i] not in val_ids and i not in fb]
    ctx.train_sha = sha(sorted(ctx.ids[i] for i in ctx.train_idx))
    log(f"cohort {len(ctx.ids)} (EGD {int((ctx.site == 0).sum())}, UTSW "
        f"{int((ctx.site == 1).sum())}): train {len(ctx.train_idx)}, validation "
        f"{len(ctx.val_idx)}, lock {len(ctx.lock_idx)}  [lock sha {ctx.lock_sha}, "
        f"validation sha {ctx.val_sha}]")
    if fb:
        log(f"   no usable tumour mask (< {args.min_mask_vox} voxels): "
            f"{[ctx.ids[i] for i in sorted(fb)]} — not used for training; central brain "
            f"slices if in validation/lock")
    for t in ctx.tasks:
        for nm, ix in (("train", ctx.train_idx), ("val", ctx.val_idx), ("lock", ctx.lock_idx)):
            v = ctx.y[t][ix]
            log(f"   {t:<6}{nm:<6} labelled {int((v >= 0).sum()):>4}  pos {int((v == 1).sum()):>4}"
                f"  missing {int((v < 0).sum()):>4}")
    ctx.cache.qc(dev + ctx.lock_idx, "cohort")
    write_json(os.path.join(args.out, "tasks.json"), ctx.task_cols)
    write_json(os.path.join(args.out, "cohort_meta.json"),
               {"script": SCRIPT_VERSION, "n": len(ctx.ids), "n_train": len(ctx.train_idx),
                "n_val": len(ctx.val_idx), "n_lock": len(ctx.lock_idx),
                "lock_sha": ctx.lock_sha, "val_sha": ctx.val_sha, "train_sha": ctx.train_sha,
                "train_slices": int(sum(ctx.cache.items[i]["n"] for i in ctx.train_idx)),
                "val_ids_source": args.val_ids or "GMMAS procedure, seed %d" % args.seed,
                "no_mask": [ctx.ids[i] for i in sorted(fb)]})
    pd.DataFrame({"pid": ctx.ids, "site": np.where(ctx.site == 0, "EGD", "UTSW"),
                  "split": ["lock" if i in set(ctx.lock_idx) else
                            "val" if ctx.ids[i] in val_ids else "train"
                            for i in range(len(ctx.ids))],
                  "n_slices": [ctx.cache.items[i]["n"] for i in range(len(ctx.ids))],
                  **{t: ctx.y[t] for t in ctx.tasks}}
                 ).to_csv(os.path.join(args.out, "ssl_labels_snapshot.csv"), index=False)
    return ctx


def selftest_inputs():
    rng = np.random.default_rng(5)
    snap = pd.read_csv(os.path.join(args.out, "ssl_labels_snapshot.csv"), dtype={"pid": str})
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


def main():
    os.makedirs(args.out, exist_ok=True)
    log(f"{SCRIPT_VERSION}; device {DEV}; AMP {AMP}; stages {STAGES}; arms {ARM_LIST}")
    if args.benchmark:
        benchmark()
        return
    copy_resume()
    need_data = any(s in STAGES for s in ("pretrain", "train", "eval"))
    ctx = build_context() if need_data else None
    if args.selftest:
        selftest_inputs()
    emb = label_embeddings()
    A = label_graph(ctx) if ctx is not None else None
    ok = True
    if "pretrain" in STAGES:
        ok = pretrain(ctx)
    if ok and "train" in STAGES:
        for arm in ARM_LIST:
            if not train_arm(ctx, arm, A, emb):
                ok = False
                break
    if "eval" in STAGES and ctx is not None:
        evaluate(ctx, A, emb)
    if "compare" in STAGES or ("eval" in STAGES and args.ours_probs):
        compare_lock()
    if "external" in STAGES:
        if ctx is not None:
            del ctx.cache
        run_external()
    log("done" if ok else "session ended early — resume with --resume-from")


if __name__ == "__main__":
    main()
