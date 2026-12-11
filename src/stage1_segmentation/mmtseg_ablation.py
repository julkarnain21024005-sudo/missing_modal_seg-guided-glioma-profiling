#!/usr/bin/env python
"""
MMTSeg ablation on BraTS 2018 - all-in-one runner (mmtseg_ablation.py)
=====================================================================

One command does everything; nothing has to be edited or started by hand.

  1. Installs missing Python packages (numpy, scipy, pandas, matplotlib, kagglehub).
  2. Downloads the preprocessed BraTS 2018 dataset (Kaggle: siamjsiam/mmtsegbrats2018,
     about 3 GB) into ./mmtseg_ablation/data inside the folder the script is started from
     (unless a complete copy is found), and checks every case file once.
  3. Preflight on the GPU: builds every arm, chooses its GPU memory mode, runs real training
     steps, checks that the fast inference path equals the literal masked forward, prints an ETA.
  4. Trains every arm with the same protocol and budget, one after another. Each arm runs in
     its own subprocess, so a crash in one arm cannot stop the others.
  5. Evaluates every arm on the validation (n = 29) and test (n = 57) splits, all 15 modality
     subsets, full-volume sliding window (128^3 windows, overlap 0.5): Dice, HD95 and bAHD
     (paper Eq. 16) for WT, TC and ET.
  6. Writes CSV tables (per patient, per subset, Mean-15 with patient-bootstrap CIs, paired
     differences versus the reference arm with Wilcoxon and Holm p-values), figures and logs,
     and prints every table.
"""
from __future__ import annotations

import os
import sys
import subprocess
import importlib
import importlib.util

SCRIPT_VERSION = "mmtseg_ablation 1.3 (2026-11-17)"

# =============================================================================
# 0. SETTINGS - the pre-specified protocol. Edit only this block, and only BEFORE
#    the first run: a run folder refuses a changed protocol on resume.
# =============================================================================
KAGGLE_DATASET = "siamjsiam/mmtsegbrats2018"   # preprocessed BraTS 2018 (mmtseg_preprocessed_v2)
WORK_ROOT_NAME = "mmtseg_ablation"             # outputs: <start folder>/mmtseg_ablation/
DATA_DIR = None             # optional: a folder that already contains the dataset (split_lists.json
                            # + cases/). None = look in ./mmtseg_ablation/data and below the start
                            # folder; if no suitable copy is found, download it from Kaggle.
EPOCHS_PER_ARM = 100                           # same budget for every arm (the paper used 1000)
TIME_BUDGET_HOURS = None    # optional, e.g. 96: instead of a fixed EPOCHS_PER_ARM, choose the
                            # epochs per arm (at most EPOCHS_PER_ARM, at least MIN_EPOCHS) so that
                            # all arms finish within this many hours on THIS GPU. Decided once from
                            # the preflight speed, before any training, then frozen.
MIN_EPOCHS = 30
ARMS = ["ours", "ufe_serial", "cmf_paper", "ufe_cmf_paper", "loss_gsl", "no_mfd", "no_skips",
        "no_clip", "ours_seed2"]               # trained in this order (finished arms are skipped)
SEED = 42
VAL_EVERY = 10              # quick validation (centre crop, Dice, 15 subsets) every N epochs
VAL_FULL_EVERY = 0          # > 0: FULL validation evaluation every N epochs during training (sliding
                            # window, all 15 subsets, Dice / HD95 / bAHD, as the final evaluation),
                            # printed per subset and saved (runs/<arm>/eval_val_eNNNN.csv,
                            # runs/<arm>/val_milestones.csv, results/val_milestones.csv).
                            # Monitoring only: the final model is still the last epoch.
KEEP_MILESTONE_WEIGHTS = True   # with VAL_FULL_EVERY: keep the weights of every milestone
                            # (runs/<arm>/milestones/eNNNN.pt, about 0.36 GB each)
LONG_RUN = dict(work_root_name="mmtseg_nomfd_1000ep", arms=["no_mfd"], epochs=1000,
                val_full_every=100)   # --long-run: the complete modified MMTSeg without L_MFD for
                            # 1000 epochs (as our final model), full validation every 100 epochs,
                            # in its own folder. Set REFERENCE_CKPT to our 1000-epoch model (WITH
                            # L_MFD): it is evaluated with the same code and is the reference of
                            # the paired comparison.
FORWARD_DESIGN = "cumulative"   # --study forward: "cumulative" | "add_one" | "both" (see 1.3)
FORWARD_ORDER = ("ufe", "cmf", "skips", "loss", "mfd", "clip")   # order of the cumulative steps
NUM_WORKERS = "auto"        # DataLoader workers; "auto" = from free RAM and CPU cores (0-4)
GPU_MEMORY_MODE = "auto"    # "auto": the fastest mode that fits this GPU, chosen per arm.
                            # Fixed: "none" | "block" | "segment" | "segment+block"
MAMBA_IMPL = "auto"         # "auto": official mamba-ssm if importable and verified, else the
                            # exact PyTorch port below (same parameters, same maths)
MAMBA_TRY_PIP = False       # True: try "pip install mamba-ssm causal-conv1d" first (Linux)
REFERENCE_CKPT = None       # optional: our 1000-epoch checkpoint, evaluated with the same code as
                            # a check of the evaluation pipeline (expected Mean-15 test Dice
                            # 87.58 / 79.10 / 57.92). A local path, or a file in a Kaggle
                            # dataset: "kaggle:<owner>/<dataset>/<file.pt>"
KEEP_LAST_CKPT = True       # keep each finished arm's last.pt (weights + optimizer, ~1.1 GB)
MAX_ATTEMPTS = 3            # automatic restarts of an arm after a crash (resumes)
MAX_RESOURCE_RETRIES = 6    # extra restarts after out-of-memory (GPU or RAM) with lower settings
N_BOOT = 2000               # bootstrap resamples (patients) for confidence intervals
QUICK_TEST = dict(epochs=2, max_train=6, max_eval=3, val_every=1, n_boot=200)   # --quick-test

# Fixed training protocol (paper Section IV-C and our training script v2-fixed)
LR_INIT = 1e-4
POLY_POWER = 0.9
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 1
CROP = 128
CH = (32, 64, 128, 256, 256)
ATTN_HEADS = 4
MLP_RATIO = 2
MFD_LAYERS = (2, 3, 4)      # encoder layers 3, 4, 5 (0-indexed skips)
SW_OVERLAP = 0.5            # sliding-window overlap at evaluation
EXPECTED_SPLIT = {"train": 199, "val": 29, "test": 57}
EXPECTED_SHAPE = (240, 240, 155)   # preprocessed volumes (4 modalities, full BraTS grid)

# =============================================================================
# 1. ABLATION ARMS
# =============================================================================
BASE_SPEC = dict(ufe="parallel", cmf="ours", skips=True, loss="ours", mfd_w=0.5, clip=1.0,
                 seed_offset=0, family=True, optional=False)
ARM_SPECS = {
    "ours": dict(
        change="reference (our modified MMTSeg)",
        detail=("UFE: MHSA || Mamba on one shared LN (Eq. 2). CMF: one self-attention || one "
                "Mamba over the 4N delta-masked tokens, averaged over modalities. Dseg with skip "
                "connections (delta-weighted mean of unimodal encoder features, 8^3-64^3). Loss: "
                "0.5 soft Dice + 0.5 BCE with boundary voxels x10. L_MFD = 0.5 x mean|F_M - F_m| "
                "(layers 3-5). Gradient clipping at global norm 1.0."),
        family=False),
    "ufe_serial": dict(
        ufe="serial", change="UFE serial Mamba->MHSA (paper Fig. 3a)",
        detail=("X = F' + Mamba(LN0(F')); F'' = X + MHSA(LN1(X)); F''' = F'' + MLP(LN2(F'')). "
                "Paper Fig. 3a and text ('serial connection', Mamba at the beginning).")),
    "cmf_paper": dict(
        cmf="paper_fig", change="CMF as paper Fig. 3b / Eqs. 4-8",
        detail=("Per modality: F = F''' x delta (Eq. 4); X = F + Mamba(LN(F)); pairwise cross-"
                "attention F(a<-b) = softmax(Q_a K_b^T / sqrt(d_k)) V_b with modality-specific "
                "Q/K/V projections of LN(X) (Eqs. 5-8), mean over the other available modalities, "
                "residual; LN-MLP residual; absent modalities zeroed; Conv3D (4C -> C, 3x3x3) "
                "fuses the four branches into F_fusion (Fig. 3b).")),
    "ufe_cmf_paper": dict(
        ufe="serial", cmf="paper_fig", change="UFE (Fig. 3a) + CMF (Fig. 3b) both as the paper",
        detail=("Both paper modules in our model: UFE serial (X = F' + Mamba(LN0 F'); F'' = X + "
                "MHSA(LN1 X); F''' = F'' + MLP(LN2 F'')) and CMF as Fig. 3b / Eqs. 4-8 (per-modality "
                "Mamba, pairwise cross-attention, LN-MLP, Conv3D fusion). Everything else as ours: "
                "Dseg skips, Dice + BCE boundary loss, L_MFD 0.5, gradient clipping.")),
    "loss_gsl": dict(
        loss="gsl", change="GSL loss (Celaya et al., paper ref. [12])",
        detail=("Every decoder: L = a(0.5 Dice + 0.5 BCE) + (1 - a)(1 - sum[D(1-(T+P))]^2 / "
                "sum D^2) per region, D = normalised signed distance map of the region in the "
                "training crop (ITK signed Maurer convention, as in the authors' MIST code), "
                "a linear 1 -> 0 over training (Celaya Eq. 14).")),
    "no_mfd": dict(
        mfd_w=0.0, change="without L_MFD (paper Eq. 14)",
        detail="L_total = L_um + L_mm + L_seg + L_layer; the multimodal teacher is then unused."),
    "no_skips": dict(
        skips=False, change="Dseg without skips (paper Fig. 2)",
        detail="Dseg decodes F_fusion only (upsample + conv blocks); deep supervision unchanged."),
    "no_clip": dict(
        clip=None, change="without gradient clipping",
        detail="No clip_grad_norm_; AMP GradScaler and the BCE input clamp unchanged."),
    "ours_seed2": dict(
        seed_offset=1, family=False, change="reference, second seed (noise floor)",
        detail="Identical to ours with seed + 1000 (other initialisation and augmentation stream)."),
    # ---- optional (not run unless added to ARMS) ----
    "cmf_paper_text": dict(
        cmf="paper_text", family=False, optional=True, change="CMF as paper text / Eq. 9",
        detail=("F_trans = concat_a(mean_b F(a<-b)) (Eqs. 5-8); F_conv = Mamba(Concat(F_CMF)) "
                "over channels; F_fusion = Conv3D(F_trans + F_conv) (Eq. 9 read as F_trans + "
                "F_conv).")),
    "mfd_w01": dict(mfd_w=0.1, family=False, optional=True, change="L_MFD weight 0.1",
                    detail="Earlier setting that collapsed near epoch 12 in our first runs."),
    "mfd_w1": dict(mfd_w=1.0, family=False, optional=True, change="L_MFD weight 1.0",
                   detail="Unit weight, as Eq. 1 is written."),
}
EVAL_ONLY_ARM = "ours_1000ep"   # name used for REFERENCE_CKPT

# ---- forward ablation (v1.3): the published model, then our modifications ADDED ----
FWD_COMPONENTS = ("ufe", "cmf", "skips", "loss", "mfd", "clip")   # canonical order (arm names)
FWD_KEY = {"ufe": "ufe", "cmf": "cmf", "skips": "skips", "loss": "loss", "mfd": "mfd_w",
           "clip": "clip"}
PAPER_SPEC = dict(ufe="serial", cmf="paper_fig", skips=False, loss="gsl", mfd_w=0.0, clip=None)
PAPER_ARM = "paper_base"
FWD_SHORT = {"ufe": "UFE", "cmf": "CMF", "skips": "skips", "loss": "loss", "mfd": "MFD",
             "clip": "clip"}
FWD_LABEL = {"ufe": "our UFE (MHSA || Mamba on one LN, Eq. 2)",
             "cmf": "our CMF (one self-attention || one Mamba over all 4N tokens)",
             "skips": "Dseg skip connections",
             "loss": "0.5 Dice + 0.5 boundary-weighted BCE instead of GSL",
             "mfd": "L_MFD in the total loss (weight 0.5)",
             "clip": "gradient clipping (global norm 1.0)"}
LOO_ARM = {"ufe": "ufe_serial", "cmf": "cmf_paper", "skips": "no_skips", "loss": "loss_gsl",
           "mfd": "no_mfd", "clip": "no_clip"}    # ours WITHOUT the modification (the ablation)
PAPER_DETAIL = ("MMTSeg as Kang et al. describe it: UFE serial Mamba -> MHSA (Fig. 3a); CMF as Fig. "
                "3b / Eqs. 4-8; Dseg decodes F_fusion only, no skips (Fig. 2); GSL in every "
                "decoder (Eqs. 10-13); L_total = L_um + L_mm + L_seg + L_layer (Eq. 14, no L_MFD); "
                "no gradient clipping. Training protocol, augmentation and AMP as every arm.")
_CORE_KEYS = ("ufe", "cmf", "skips", "loss", "mfd_w", "clip", "seed_offset")


def _fwd_comps_of(name):
    """The modifications added to the paper model in a generated forward arm ('paper_base',
    'pb_<components in canonical order>'); None for any other arm name."""
    if name == PAPER_ARM:
        return []
    if not str(name).startswith("pb_"):
        return None
    comps = name[3:].split("_")
    if (any(c not in FWD_COMPONENTS for c in comps) or len(set(comps)) != len(comps)
            or comps != [c for c in FWD_COMPONENTS if c in comps]):
        raise KeyError("malformed forward arm '%s' (pb_ + components in the order %s)"
                       % (name, "_".join(FWD_COMPONENTS)))
    return comps


def forward_spec(comps):
    s = dict(BASE_SPEC)
    s.update(PAPER_SPEC)
    for c in comps:
        s[FWD_KEY[c]] = BASE_SPEC[FWD_KEY[c]]
    return s


def forward_arm(comps):
    """Arm name of the paper model + `comps`. An existing arm with the identical configuration
    is reused (all six = 'ours', all but L_MFD = 'no_mfd', ...)."""
    comps = [c for c in FWD_COMPONENTS if c in set(comps)]
    want = forward_spec(comps)
    for name, d in ARM_SPECS.items():
        if d.get("optional"):
            continue
        s = dict(BASE_SPEC)
        s.update(d)
        if all(s[k] == want[k] for k in _CORE_KEYS):
            return name
    return PAPER_ARM if not comps else "pb_" + "_".join(comps)


def forward_components(arm):
    """Which of the six modifications an arm contains (relative to the paper model)."""
    s = arm_spec(arm)
    return [c for c in FWD_COMPONENTS if s[FWD_KEY[c]] == BASE_SPEC[FWD_KEY[c]]]


def forward_describe(arm):
    comps = forward_components(arm)
    return "paper MMTSeg" + "".join(" + " + FWD_SHORT[c] for c in comps)


def forward_plan(design, order):
    order = [str(c).strip() for c in order if str(c).strip()]
    if sorted(order) != sorted(FWD_COMPONENTS):
        raise SystemExit("ERROR: the forward order must list each of %s exactly once (got %s)"
                         % (", ".join(FWD_COMPONENTS), ", ".join(order)))
    if design not in ("cumulative", "add_one", "both"):
        raise SystemExit("ERROR: forward design must be cumulative, add_one or both (got %s)"
                         % design)
    cum = [forward_arm(order[:k]) for k in range(len(order) + 1)]
    one = [PAPER_ARM] + [forward_arm([c]) for c in order]
    arms = cum if design == "cumulative" else one if design == "add_one" else \
        list(dict.fromkeys(cum + one))
    return dict(design=design, order=order, arms=arms,
                cumulative=cum if design in ("cumulative", "both") else None,
                add_one=one if design in ("add_one", "both") else None)


def arm_spec(name):
    if name == EVAL_ONLY_ARM:
        s = dict(BASE_SPEC)
        s.update(change="our 1000-epoch model (evaluation check)", detail="REFERENCE_CKPT",
                 family=False, optional=True)
        return s
    comps = _fwd_comps_of(name)
    if comps is not None:                      # generated forward arm (v1.3)
        s = forward_spec(comps)
        s.update(change=("original MMTSeg (paper)" if not comps else "paper MMTSeg" + "".join(
                     " + " + FWD_SHORT[c] for c in comps)),
                 detail=PAPER_DETAIL + ("" if not comps else " Added (ours): " + "; ".join(
                     FWD_LABEL[c] for c in comps) + "."),
                 family=True, optional=False)
        return s
    if name not in ARM_SPECS:
        raise KeyError("unknown arm '%s'; known: %s" % (name, ", ".join(ARM_SPECS)))
    s = dict(BASE_SPEC)
    s.update(ARM_SPECS[name])
    return s


# =============================================================================
# 2. PACKAGE BOOTSTRAP (before the heavy imports; skipped in DataLoader workers)
# =============================================================================
def _have(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def _pip_install(pkgs, timeout=3600):
    """pip install into the running interpreter; tries plain, --user, --break-system-packages."""
    base = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    for extra in ([], ["--user"], ["--break-system-packages"]):
        cmd = base + extra + list(pkgs)
        print("[setup] pip install %s %s" % (" ".join(extra), " ".join(pkgs)), flush=True)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except Exception as e:  # timeout, no pip, ...
            print("[setup]   failed: %s" % e, flush=True)
            continue
        if r.returncode == 0:
            try:
                import site
                site.addsitedir(site.getusersitepackages())
            except Exception:
                pass
            importlib.invalidate_caches()
            return True
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        print("[setup]   pip exit %d: %s" % (r.returncode, " | ".join(msg[-3:])), flush=True)
    return False


def ensure_base_packages():
    need = [p for m, p in (("numpy", "numpy"), ("scipy", "scipy"), ("pandas", "pandas"),
                           ("matplotlib", "matplotlib")) if not _have(m)]
    if need:
        _pip_install(need)
    if not _have("torch"):
        print("\nERROR: PyTorch is not installed in this Python environment.\n"
              "Install the CUDA build that matches the GPU driver (https://pytorch.org/get-started),"
              "\nthen run this script again.", flush=True)
        raise SystemExit(2)


if __name__ != "__mp_main__":   # DataLoader workers (spawn) re-import this file: skip there
    ensure_base_packages()

# ---- heavy imports -----------------------------------------------------------
import gc
import json
import math
import time
import queue
import random
import shutil
import hashlib
import argparse
import datetime
import platform
import itertools
import threading
import traceback
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.checkpoint import checkpoint
from scipy import ndimage
from scipy.stats import wilcoxon
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

MODALITY_NAMES = ("FLAIR", "T1ce", "T1", "T2")
N_MOD = 4
N_CLS = 3
REGIONS = ("WT", "TC", "ET")
ALL_COMBOS = []
for _r in range(1, N_MOD + 1):
    for _idx in itertools.combinations(range(N_MOD), _r):
        ALL_COMBOS.append(tuple(1 if i in _idx else 0 for i in range(N_MOD)))
assert len(ALL_COMBOS) == 15
COMBO_KEYS = ["".join(str(v) for v in c) for c in ALL_COMBOS]
COMBO_NAMES = ["+".join(MODALITY_NAMES[i] for i in range(N_MOD) if c[i]) for c in ALL_COMBOS]
ALL4_KEY = "1111"

EXIT_OK, EXIT_DIVERGED, EXIT_OOM, EXIT_DATA, EXIT_INTERRUPT = 0, 10, 11, 12, 13
EXIT_RAM, EXIT_DISK = 14, 15


# =============================================================================
# 3. SMALL UTILITIES
# =============================================================================
def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(msg=""):
    print(msg, flush=True)


def hours(sec):
    return "%.1f h" % (sec / 3600.0)


def retry_io(fn, what, tries=60, wait=5.0, fatal=True):
    """Run a file write, retrying while the file is locked (Windows: a CSV left open in Excel).
    Non-fatal writes give up quietly after the retries; fatal ones raise."""
    for k in range(tries):
        try:
            return fn()
        except PermissionError as e:
            if k == 0:
                say("WARNING: cannot write %s (%s). Close it if it is open in another program; "
                    "retrying for %d s ..." % (what, e, int(tries * wait)))
            time.sleep(wait)
    if fatal:
        raise PermissionError("could not write %s" % what)
    say("WARNING: %s not updated (file locked)." % what)
    return None


def write_json(path, obj):
    def _w():
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)
        os.replace(tmp, path)
    retry_io(_w, path)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def ascii_table(rows, headers, aligns=None):
    """Plain ASCII table (printed in the notebook and the log)."""
    cols = len(headers)
    cells = [[str(h) for h in headers]] + [["" if v is None else str(v) for v in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(cols)]
    aligns = aligns or (["<"] + [">"] * (cols - 1))
    line = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    out = [line]
    for k, r in enumerate(cells):
        out.append("|" + "|".join(" " + format(r[i], aligns[i] + str(w[i])) + " "
                                  for i in range(cols)) + "|")
        if k == 0:
            out.append(line)
    out.append(line)
    return "\n".join(out)


def f1(v, nd=1):
    try:
        v = float(v)
    except Exception:
        return "-"
    return "-" if not math.isfinite(v) else ("%." + str(nd) + "f") % v


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:   # torch < 1.13 has no weights_only
        return torch.load(path, map_location=map_location)


def atomic_torch_save(obj, path):
    """Write to path.tmp, then rename: an interruption never leaves a broken checkpoint. A failed
    write (e.g. disk full) removes the partial file and re-raises."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        raise


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def autocast_ctx(device, enabled):
    """fp16 autocast on CUDA; a disabled context elsewhere."""
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return torch.autocast(device_type=device.type, enabled=False)


def no_autocast(device_type):
    return torch.autocast(device_type=device_type, enabled=False)


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def is_oom(e):
    """Out of GPU memory."""
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(e, oom_cls):
        return True
    if not isinstance(e, RuntimeError):
        return False
    s = str(e).lower()
    return ("out of memory" in s and "cuda" in s) or "status_alloc_failed" in s


_RAM_MSGS = ("defaultcpuallocator", "not enough memory", "cannot allocate memory", "bad_alloc",
             "is killed by signal", "exited unexpectedly", "paging file is too small",
             "unable to allocate", "no space left on device: '/dev/shm",
             "unable to write to file </torch_", "bus error")


def is_ram_error(e):
    """Out of system RAM (or shared memory): MemoryError, allocator failures, a DataLoader worker
    killed by the operating system, Windows 'paging file is too small' (error 1455)."""
    if isinstance(e, MemoryError):
        return True
    if getattr(e, "winerror", None) == 1455 or getattr(e, "errno", None) == 12:
        return True
    s = str(e).lower()
    return isinstance(e, (RuntimeError, OSError)) and any(m in s for m in _RAM_MSGS)


def is_disk_full(e):
    import errno as _errno
    s = str(e).lower()
    if "/dev/shm" in s or "</torch_" in s:
        return False                       # shared memory = RAM (is_ram_error)
    if isinstance(e, OSError) and getattr(e, "errno", None) == _errno.ENOSPC:
        return True
    if getattr(e, "winerror", None) in (39, 112):   # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL
        return True
    return any(m in s for m in ("no space left on device", "disk full", "file write failed",
                                "not enough space on the disk"))


def is_wsl():
    try:
        return "microsoft" in platform.release().lower() or os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop")
    except Exception:
        return False


def _cgroup_memory():
    """(limit, usage) of the container's memory cgroup in bytes, or (None, None)."""
    for lim_p, use_p in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                          "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            with open(lim_p) as f:
                lim = f.read().strip()
            with open(use_p) as f:
                use = int(f.read().strip())
            if lim == "max":
                return None, None
            lim = int(lim)
            if lim <= 0 or lim > 1 << 50:
                return None, None
            return lim, use
        except Exception:
            continue
    return None, None


def ram_status():
    """(available, total) system RAM in bytes as seen by this process (container limits
    included); (None, None) if it cannot be determined."""
    avail = total = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        avail, total = int(vm.available), int(vm.total)
    except Exception:
        pass
    if avail is None and os.name == "nt":
        try:
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                # commit limit matters on Windows (spawned workers each load the CUDA DLLs)
                avail = int(min(ms.ullAvailPhys, ms.ullAvailPageFile))
                total = int(ms.ullTotalPhys)
        except Exception:
            pass
    if avail is None and os.path.exists("/proc/meminfo"):
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k.strip()] = int(v.split()[0]) * 1024
            total = info.get("MemTotal")
            avail = info.get("MemAvailable", info.get("MemFree", 0) + info.get("Cached", 0)
                             + info.get("Buffers", 0))
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        lim, use = _cgroup_memory()
        if lim and (total is None or lim < total):
            total = lim
            free_cg = max(0, lim - use)
            avail = free_cg if avail is None else min(avail, free_cg)
    return avail, total


def process_rss(include_children=True):
    """Resident memory of this process (+ its children, e.g. DataLoader workers) in bytes."""
    try:
        import psutil
        p = psutil.Process()
        rss = p.memory_info().rss
        if include_children:
            for c in p.children(recursive=True):
                try:
                    rss += c.memory_info().rss
                except Exception:
                    pass
        return int(rss)
    except Exception:
        pass
    try:
        if os.path.exists("/proc/self/status"):
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def shm_free():
    """Free bytes in /dev/shm (Linux; DataLoader workers pass batches through it)."""
    try:
        if sys.platform.startswith("linux") and os.path.isdir("/dev/shm"):
            return shutil.disk_usage("/dev/shm").free
    except Exception:
        pass
    return None


def gb(v, nd=1):
    return "?" if v is None else ("%." + str(nd) + "f") % (v / 1e9)


def pid_alive(pid):
    try:
        pid = int(pid)
    except Exception:
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return code.value == 259                  # STILL_ACTIVE
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class Tee(object):
    """Copy everything printed to a log file (ASCII-safe on Windows consoles)."""

    def __init__(self, stream, path):
        self.stream = stream
        self.f = open(path, "a", encoding="utf-8", errors="replace")

    def write(self, s):
        try:
            self.stream.write(s)
        except UnicodeEncodeError:
            self.stream.write(s.encode("ascii", "replace").decode("ascii"))
        except Exception:
            pass
        try:
            self.f.write(s)
        except Exception:
            pass
        return len(s)

    def flush(self):
        for s in (self.stream, self.f):
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


# =============================================================================
# 4. MAMBA BLOCK
#    Official mamba_ssm.Mamba when available and verified; otherwise TorchMamba, a line-by-line
#    port of mamba_ssm.modules.mamba_simple.Mamba (v2.x): same parameters, names (state dicts
#    are interchangeable), initialisation and forward maths (selective_scan_ref, scan in fp32).
# =============================================================================
_MAMBA = {"impl": "torch"}


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """mamba_ssm.ops.selective_scan_interface.selective_scan_ref for real A and input-dependent
    B, C of shape (batch, d_state, L). Runs in fp32; returns u's dtype."""
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    B = B.float()
    C = C.float()
    x = A.new_zeros((batch, dim, dstate))
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    ys = []
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i]))
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * D[:, None]
    if z is not None:
        out = out * F.silu(z.float())   # the CUDA kernel applies SiLU(z) in fp32
    return out.to(dtype=dtype_in)


class TorchMamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001,
                 dt_max=0.1, dt_init="random", dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True,
                 bias=False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, bias=conv_bias, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        else:
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states):
        batch, seqlen, dim = hidden_states.shape
        # "b l d -> d (b l)", matmul, "d (b l) -> b d l" (as in mamba_simple.py)
        xz = self.in_proj.weight @ hidden_states.reshape(batch * seqlen, dim).t()
        xz = xz.reshape(-1, batch, seqlen).permute(1, 0, 2)
        if self.in_proj.bias is not None:
            xz = xz + self.in_proj.bias.to(dtype=xz.dtype)[:, None]
        A = -torch.exp(self.A_log.float())
        x, z = xz.chunk(2, dim=1)
        x = self.act(self.conv1d(x)[..., :seqlen])
        x_dbl = self.x_proj(x.permute(0, 2, 1).reshape(batch * seqlen, self.d_inner))
        dt, Bm, Cm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj.weight @ dt.t()
        dt = dt.reshape(self.d_inner, batch, seqlen).permute(1, 0, 2)
        Bm = Bm.reshape(batch, seqlen, self.d_state).permute(0, 2, 1).contiguous()
        Cm = Cm.reshape(batch, seqlen, self.d_state).permute(0, 2, 1).contiguous()
        with no_autocast(hidden_states.device.type):
            y = selective_scan_ref(x, dt, A, Bm, Cm, self.D.float(), z=z,
                                   delta_bias=self.dt_proj.bias.float(), delta_softplus=True)
        return self.out_proj(y.permute(0, 2, 1))


def make_mamba(d_model, d_state=16, d_conv=4, expand=2):
    if _MAMBA["impl"] == "official":
        from mamba_ssm import Mamba
        return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return TorchMamba(d_model, d_state, d_conv, expand)


def select_mamba_impl(requested, device):
    """Decide official vs PyTorch Mamba. Official only if it imports and matches TorchMamba on
    the GPU (forward and gradients) - otherwise the exact PyTorch port is used."""
    if requested == "torch" or device.type != "cuda":
        _MAMBA["impl"] = "torch"
        return "torch", "PyTorch port of mamba_ssm.Mamba (%s)" % (
            "requested" if requested == "torch" else "no CUDA")
    if not _have("mamba_ssm") and MAMBA_TRY_PIP and platform.system() == "Linux":
        _pip_install(["mamba-ssm", "causal-conv1d", "--no-build-isolation"], timeout=2400)
    try:
        from mamba_ssm import Mamba
        torch.manual_seed(0)
        off = Mamba(d_model=64).to(device)
        ref = TorchMamba(64).to(device)
        ref.load_state_dict(off.state_dict())
        xa = torch.randn(2, 70, 64, device=device, requires_grad=True)
        xb = xa.detach().clone().requires_grad_(True)
        ya, yb = off(xa), ref(xb)
        ya.square().sum().backward()
        yb.square().sum().backward()
        dy = (ya - yb).abs().max().item()
        dg = (xa.grad - xb.grad).abs().max().item()
        scale = max(1.0, yb.abs().max().item())
        if dy / scale < 1e-3 and dg < 1e-2 * max(1.0, xb.grad.abs().max().item()):
            _MAMBA["impl"] = "official"
            return "official", "official mamba_ssm (verified vs port: max |dy| %.1e)" % dy
        _MAMBA["impl"] = "torch"
        return "torch", "PyTorch port (official mamba_ssm differs: |dy| %.1e) " % dy
    except Exception as e:
        _MAMBA["impl"] = "torch"
        return "torch", "PyTorch port of mamba_ssm.Mamba (official unavailable: %s)" % (
            str(e).splitlines()[0][:120] if str(e) else type(e).__name__)


# =============================================================================
# 5. NETWORK (module and parameter names identical to our training script for "ours")
# =============================================================================
# GPU memory modes (gradient checkpointing). The computed values are bitwise identical in all
# modes; only memory and time differ. Activation memory of 'ours' measured for a 64^3 crop
# (fp32; x8 for 128^3) and time per step relative to 'none':
#   none           2.29 GB  1.00x  everything stored for the backward pass
#   block          1.03 GB  1.24x  every conv block recomputed in the backward pass (v1.0 'on')
#   segment        0.84 GB  1.38x  each network segment [E_M + D_M + loss], [E_m + D_m + loss]
#                                  x 4 and [Dseg + losses] keeps only its inputs and the outputs
#                                  used later, and is recomputed in the backward pass
#   segment+block  0.70 GB  1.57x  as segment, and inside each segment every block as well
MEM_LEVELS = ("none", "block", "segment", "segment+block")   # the order tried by "auto"
ALL_MEM_LEVELS = MEM_LEVELS
_MEM = {"level": "segment+block"}


def set_mem_level(level):
    if level not in ALL_MEM_LEVELS:
        raise ValueError("unknown GPU memory mode %r (use one of %s)" % (level, ALL_MEM_LEVELS))
    _MEM["level"] = level


def next_mem_level(level):
    """The next lower-memory mode, or None."""
    i = MEM_LEVELS.index(level)
    return MEM_LEVELS[i + 1] if i + 1 < len(MEM_LEVELS) else None


def set_grad_checkpoint(on):
    """v1.0 interface: True = block checkpointing, False = none."""
    set_mem_level("block" if on else "none")


def _maybe_checkpoint(fn, *args):
    """Block-level checkpoint (modes 'block' and 'segment+block')."""
    if _MEM["level"] in ("block", "segment+block") and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _segment(fn, *args):
    """Segment-level checkpoint (modes 'segment' and 'segment+block')."""
    if _MEM["level"] in ("segment", "segment+block") and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.InstanceNorm3d(out_ch, affine=True),
        nn.LeakyReLU(0.2, inplace=True),
    )


class Encoder3D(nn.Module):
    """Five conv blocks; returns skips [128^3, 64^3, 32^3, 16^3, 8^3] and the 4^3 bottleneck."""

    def __init__(self, in_ch, chs):
        super().__init__()
        self.enc = nn.ModuleList([
            _conv_block(in_ch, chs[0]), _conv_block(chs[0], chs[1]), _conv_block(chs[1], chs[2]),
            _conv_block(chs[2], chs[3]), _conv_block(chs[3], chs[4])])
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.enc):
            x = _maybe_checkpoint(layer, x)
            if i < 4:
                skips.append(x)
                x = self.pool(x)
        bottleneck = self.pool(x)
        skips.append(x)
        return skips, bottleneck


class _UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.conv = _conv_block(in_ch + skip_ch, out_ch)

    def _forward_impl(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))

    def forward(self, x, skip):
        return _maybe_checkpoint(self._forward_impl, x, skip)


class _UpBlockNoSkip(nn.Module):
    """Arm no_skips: upsample + conv block, no concatenation."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.conv = _conv_block(in_ch, out_ch)

    def _forward_impl(self, x):
        return self.conv(self.up(x))

    def forward(self, x, skip=None):
        return _maybe_checkpoint(self._forward_impl, x)


class Decoder3D(nn.Module):
    """U-shaped decoder of E_M (D_M) and of each E_m (D_m), with skips (unchanged in all arms)."""

    def __init__(self, chs, n_cls):
        super().__init__()
        self.up5 = _UpBlock(chs[4], chs[4], chs[3])
        self.up4 = _UpBlock(chs[3], chs[3], chs[2])
        self.up3 = _UpBlock(chs[2], chs[2], chs[1])
        self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                                 _conv_block(chs[0], chs[0]))
        self.head = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())

    def forward(self, bottleneck, skips):
        x = self.up5(bottleneck, skips[4])
        x = self.up4(x, skips[3])
        x = self.up3(x, skips[2])
        x = self.up2(x, skips[1])
        x = _maybe_checkpoint(self.up1, x)
        return self.head(x)


class UFE(nn.Module):
    """Unimodal Feature Enhancement.
    parallel (ours, Eq. 2): F'' = F' + MHSA[LN(F')] + Mamba[LN(F')]
    serial (paper Fig. 3a): X = F' + Mamba[LN0(F')];  F'' = X + MHSA[LN1(X)]
    both:                   F''' = F'' + MLP[LN2(F'')]   (Eq. 3)"""

    def __init__(self, d_model, n_heads=ATTN_HEADS, mlp_ratio=MLP_RATIO, mode="parallel"):
        super().__init__()
        assert mode in ("parallel", "serial")
        self.mode = mode
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)
        d_ff = d_model * mlp_ratio
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        if mode == "serial":
            self.norm0 = nn.LayerNorm(d_model)   # LN in front of the Mamba block (Fig. 3a)

    def forward(self, feat):
        B, C, H, W, D = feat.shape
        N = H * W * D
        x = feat.reshape(B, C, N).transpose(1, 2)
        if self.mode == "parallel":
            x_ln = self.norm1(x)
            attn_out, _ = self.mhsa(x_ln, x_ln, x_ln)
            mba_out = self.mamba(x_ln)
            x = x + attn_out + mba_out
        else:
            x = x + self.mamba(self.norm0(x))
            x_ln = self.norm1(x)
            attn_out, _ = self.mhsa(x_ln, x_ln, x_ln)
            x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x.transpose(1, 2).reshape(B, C, H, W, D)


class CMF(nn.Module):
    """Our CMF: delta-masked tokens of the 4 modalities concatenated (4N), one LN, one
    self-attention || one Mamba on the same sequence, summed, averaged over the modality groups."""

    def __init__(self, d_model, n_heads=ATTN_HEADS, n_mod=N_MOD):
        super().__init__()
        self.n_mod = n_mod
        self.norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.mamba = make_mamba(d_model)

    def forward(self, features, deltas):
        B, C, H, W, D = features[0].shape
        N = H * W * D
        seqs = []
        for m, feat in enumerate(features):
            s = feat.reshape(B, C, N).transpose(1, 2)
            seqs.append(s * deltas[:, m].view(B, 1, 1))
        x = torch.cat(seqs, dim=1)
        x_ln = self.norm(x)
        F_trans, _ = self.mhsa(x_ln, x_ln, x_ln)
        F_conv = self.mamba(x_ln)
        fused = (F_trans + F_conv).reshape(B, self.n_mod, N, C).mean(dim=1)
        return fused.transpose(1, 2).reshape(B, C, H, W, D)


class _CrossModalAttention(nn.Module):
    """Pairwise inter-modal attention, paper Eqs. 5-8: F(a<-b) = softmax(Q_a K_b^T / sqrt(d_k)) V_b
    with Q_a = LN(F_a) W_a^Q, K_b = LN(F_b) W_b^K, V_b = LN(F_b) W_b^V (modality-specific
    projections, multi-head). For each query modality a the pairwise results are averaged over
    the other AVAILABLE modalities b (delta_b = 1) and projected by W_a^O. No other modality
    available -> exactly zero (W^O has no bias)."""

    def __init__(self, d_model, n_heads, n_mod):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.n_mod = n_mod
        mk = lambda: nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_mod)])
        self.q, self.k, self.v, self.o = mk(), mk(), mk(), mk()

    def forward(self, H, deltas):
        B, N, C = H[0].shape
        shp = lambda t: t.reshape(B, N, self.h, self.dk).transpose(1, 2)   # (B, h, N, dk)
        Q = [shp(self.q[m](H[m])) for m in range(self.n_mod)]
        K = [shp(self.k[m](H[m])) for m in range(self.n_mod)]
        V = [shp(self.v[m](H[m])) for m in range(self.n_mod)]
        outs = []
        for a in range(self.n_mod):
            acc = None
            cnt = torch.zeros(B, device=H[0].device, dtype=torch.float32)
            for b in range(self.n_mod):
                if b == a:
                    continue
                att = torch.softmax((Q[a] @ K[b].transpose(-2, -1)) / math.sqrt(self.dk), dim=-1)
                fab = att.to(V[b].dtype) @ V[b]
                w = deltas[:, b].view(B, 1, 1, 1).to(fab.dtype)
                acc = fab * w if acc is None else acc + fab * w
                cnt = cnt + deltas[:, b].float()
            ctx = acc / cnt.clamp(min=1.0).view(B, 1, 1, 1).to(acc.dtype)
            outs.append(self.o[a](ctx.transpose(1, 2).reshape(B, N, C)))
        return outs


class CMFPaperFig(nn.Module):
    """Arm cmf_paper - CMF as drawn in paper Fig. 3b, with Eqs. 4-8:
    per modality m:  F_m = F'''_m x delta_m                     (Eq. 4)
                     X_m = F_m + Mamba_m(LN(F_m))               (Fig. 3b, residual)
                     Y_m = X_m + mean_b F(m<-b)                 (Eqs. 5-8 on LN(X), residual)
                     Z_m = (Y_m + MLP_m(LN(Y_m))) x delta_m     (Fig. 3b; absent -> 0)
    F_fusion = Conv3D(Concat_m Z_m)                             (Fig. 3b 'Conv 3D', 4C -> C)"""

    def __init__(self, d_model, n_heads=ATTN_HEADS, n_mod=N_MOD, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.n_mod = n_mod
        self.ln_mamba = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_mod)])
        self.mamba = nn.ModuleList([make_mamba(d_model) for _ in range(n_mod)])
        self.ln_attn = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_mod)])
        self.xattn = _CrossModalAttention(d_model, n_heads, n_mod)
        self.ln_mlp = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_mod)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(d_model, d_model * mlp_ratio), nn.GELU(),
                                                nn.Linear(d_model * mlp_ratio, d_model))
                                  for _ in range(n_mod)])
        self.fuse = nn.Conv3d(n_mod * d_model, d_model, kernel_size=3, padding=1)

    def forward(self, features, deltas):
        B, C, H, W, D = features[0].shape
        N = H * W * D
        X = []
        for m, f in enumerate(features):
            t = f.reshape(B, C, N).transpose(1, 2) * deltas[:, m].view(B, 1, 1)
            X.append(t + self.mamba[m](self.ln_mamba[m](t)))
        cross = self.xattn([self.ln_attn[m](X[m]) for m in range(self.n_mod)], deltas)
        Z = []
        for m in range(self.n_mod):
            y = X[m] + cross[m]
            y = y + self.mlp[m](self.ln_mlp[m](y))
            y = y * deltas[:, m].view(B, 1, 1).to(y.dtype)
            Z.append(y.transpose(1, 2).reshape(B, C, H, W, D))
        return self.fuse(torch.cat(Z, dim=1))


class CMFPaperText(nn.Module):
    """Optional arm cmf_paper_text - CMF as the paper text and Eq. 9 describe (two parallel
    branches): F_trans = Concat_a(delta_a x mean_b F(a<-b)) (Eqs. 5-8, LN(F'''));
    F_conv = Mamba(Concat(F_CMF)) over channels; F_fusion = Conv3D(F_trans + F_conv)."""

    def __init__(self, d_model, n_heads=ATTN_HEADS, n_mod=N_MOD):
        super().__init__()
        self.n_mod = n_mod
        self.ln = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_mod)])
        self.xattn = _CrossModalAttention(d_model, n_heads, n_mod)
        self.mamba = make_mamba(n_mod * d_model)
        self.fuse = nn.Conv3d(n_mod * d_model, d_model, kernel_size=3, padding=1)

    def forward(self, features, deltas):
        B, C, H, W, D = features[0].shape
        N = H * W * D
        T = [f.reshape(B, C, N).transpose(1, 2) * deltas[:, m].view(B, 1, 1)
             for m, f in enumerate(features)]
        cross = self.xattn([self.ln[m](T[m]) for m in range(self.n_mod)], deltas)
        F_trans = torch.cat([cross[m] * deltas[:, m].view(B, 1, 1).to(cross[m].dtype)
                             for m in range(self.n_mod)], dim=-1)
        F_conv = self.mamba(torch.cat(T, dim=-1))
        fsum = F_trans + F_conv
        return self.fuse(fsum.transpose(1, 2).reshape(B, self.n_mod * C, H, W, D))


class SegDecoder(nn.Module):
    """Dseg: 4^3 -> crop^3 with deep supervision on levels 1-4 (each upsampled to the crop).
    use_skips=True (ours): U-Net skips from the delta-weighted mean of unimodal encoder features.
    use_skips=False (arm no_skips, paper Fig. 2): decodes F_fusion only."""

    def __init__(self, chs, n_cls, crop, use_skips=True):
        super().__init__()
        self.use_skips = use_skips
        if use_skips:
            self.up5 = _UpBlock(chs[4], chs[4], chs[3])
            self.up4 = _UpBlock(chs[3], chs[3], chs[2])
            self.up3 = _UpBlock(chs[2], chs[2], chs[1])
            self.up2 = _UpBlock(chs[1], chs[1], chs[0])
        else:
            self.up5 = _UpBlockNoSkip(chs[4], chs[3])
            self.up4 = _UpBlockNoSkip(chs[3], chs[2])
            self.up3 = _UpBlockNoSkip(chs[2], chs[1])
            self.up2 = _UpBlockNoSkip(chs[1], chs[0])
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
                                 _conv_block(chs[0], chs[0]))
        self.head_final = nn.Sequential(nn.Conv3d(chs[0], n_cls, 1), nn.Sigmoid())
        self.ds_heads = nn.ModuleList([nn.Sequential(nn.Conv3d(chs[3 - i], n_cls, 1), nn.Sigmoid())
                                       for i in range(4)])
        self.upsample_to_full = nn.Upsample(size=(crop, crop, crop), mode="trilinear",
                                            align_corners=False)

    def forward(self, bottleneck, avg_skips, deep=True):
        s = avg_skips if self.use_skips else [None] * 5
        x5 = self.up5(bottleneck, s[4])
        x4 = self.up4(x5, s[3])
        x3 = self.up3(x4, s[2])
        x2 = self.up2(x3, s[1])
        x1 = _maybe_checkpoint(self.up1, x2)
        final = self.head_final(x1)
        if not deep:
            return final, []
        deep_outs = [self.upsample_to_full(self.ds_heads[0](x5)),
                     self.upsample_to_full(self.ds_heads[1](x4)),
                     self.upsample_to_full(self.ds_heads[2](x3)),
                     self.upsample_to_full(self.ds_heads[3](x2))]
        return final, deep_outs


class MMTSeg(nn.Module):
    def __init__(self, chs=CH, n_mod=N_MOD, n_cls=N_CLS, crop=CROP, ufe_mode="parallel",
                 cmf_mode="ours", use_skips=True):
        super().__init__()
        self.n_mod = n_mod
        self.enc_M = Encoder3D(n_mod, chs)
        self.dec_M = Decoder3D(chs, n_cls)
        self.enc_m = nn.ModuleList([Encoder3D(1, chs) for _ in range(n_mod)])
        self.dec_m = nn.ModuleList([Decoder3D(chs, n_cls) for _ in range(n_mod)])
        self.ufe = nn.ModuleList([UFE(chs[4], mode=ufe_mode) for _ in range(n_mod)])
        if cmf_mode == "ours":
            self.cmf = CMF(chs[4], n_mod=n_mod)
        elif cmf_mode == "paper_fig":
            self.cmf = CMFPaperFig(chs[4], n_mod=n_mod)
        elif cmf_mode == "paper_text":
            self.cmf = CMFPaperText(chs[4], n_mod=n_mod)
        else:
            raise ValueError(cmf_mode)
        self.seg_dec = SegDecoder(chs, n_cls, crop, use_skips=use_skips)
        self._mfd_layers = MFD_LAYERS

    def _mfd_loss(self, skips_M, skips_m_list):
        """L_MFD = sum_m sum_{l=3,4,5} mean|F_M^l - F_m^l| (our form of Eq. 1). The zero start
        has the dtype of the encoder features (level 0 is not needed and may be absent)."""
        loss = skips_M[self._mfd_layers[0]].new_zeros(1)
        for skips_m in skips_m_list:
            for l in self._mfd_layers:
                loss = loss + (skips_M[l] - skips_m[l]).abs().mean()
        return loss

    def _avg_skips(self, all_skips_m, delta):
        """delta-weighted mean of the unimodal skips. Level 0 (128^3) is not used by Dseg and is
        not computed (identical outputs, less memory)."""
        avg = [None]
        denom = delta.sum(1).clamp(min=1.0)
        for l in range(1, len(all_skips_m[0])):
            ref = all_skips_m[0][l]
            shape1 = [-1] + [1] * (ref.ndim - 1)
            acc = ref.new_zeros(ref.shape)
            for m in range(self.n_mod):
                acc = acc + all_skips_m[m][l] * delta[:, m].view(*shape1)
            avg.append(acc / denom.view(*shape1))
        return avg

    def forward(self, xm_list, xM, delta):
        skips_M, bot_M = self.enc_M(xM)
        seg_mm = self.dec_M(bot_M, skips_M)
        all_skips_m, all_bots_m, seg_um_list = [], [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            all_skips_m.append(sk)
            all_bots_m.append(bt)
            seg_um_list.append(self.dec_m[m](bt, sk))
        mfd = self._mfd_loss(skips_M, all_skips_m)
        enh = [self.ufe[m](all_bots_m[m]) for m in range(self.n_mod)]
        f_fusion = self.cmf(enh, delta)
        avg_sk = self._avg_skips(all_skips_m, delta) if self.seg_dec.use_skips else None
        seg, deep_sup = self.seg_dec(f_fusion, avg_sk)
        return {"seg": seg, "deep_sup": deep_sup, "seg_mm": seg_mm, "seg_um": seg_um_list,
                "mfd_loss": mfd}

    # ---- training: forward + loss terms in segments (used by every training step) ----
    def train_losses(self, xm_list, xM, delta, tgt, crit, dtm=None, alpha=1.0):
        """forward() followed by the loss terms of compute_losses(), organised as segments
            [E_M -> D_M -> L_mm]   [E_m -> D_m -> L_um,m] x 4   L_MFD   UFE -> CMF
            [Dseg -> L_seg, L_layer]
        Same operations on the same operands and the same summation order as forward() +
        compute_losses(), so the values are identical; with GPU memory mode 'segment' every
        [...] keeps only its inputs and the outputs that are used later (losses, the encoder
        features of MFD / the skip average, the bottleneck) and is recomputed in the backward
        pass. Returns the four loss terms, raw L_MFD and the main output (for the train Dice)."""
        lay = self._mfd_layers

        def branch_M(x):
            skips, bot = self.enc_M(x)
            l_mm = crit(self.dec_M(bot, skips), tgt, dtm, alpha)
            return (l_mm,) + tuple(skips[l] for l in lay)

        o = _segment(branch_M, xM)
        L_mm = o[0]
        skips_M = [None] * 5
        for l, t in zip(lay, o[1:]):
            skips_M[l] = t
        all_skips_m, bots, l_um = [], [], []
        for m in range(self.n_mod):
            def branch_m(x, m=m):
                skips, bot = self.enc_m[m](x)
                l = crit(self.dec_m[m](bot, skips), tgt, dtm, alpha)
                return (l, bot) + tuple(skips[1:])

            o = _segment(branch_m, xm_list[m])
            l_um.append(o[0])
            bots.append(o[1])
            all_skips_m.append([None] + list(o[2:]))   # level 0 is not used outside the branch
        L_um = sum(l_um)
        mfd = self._mfd_loss(skips_M, all_skips_m)
        enh = [self.ufe[m](bots[m]) for m in range(self.n_mod)]
        f_fusion = self.cmf(enh, delta)

        def dseg(f, *avg):
            seg, deep = self.seg_dec(f, [None] + list(avg) if avg else None)
            return (crit(seg, tgt, dtm, alpha), sum(crit(ds, tgt, dtm, alpha) for ds in deep),
                    seg)

        if self.seg_dec.use_skips:
            L_seg, L_layer, seg = _segment(dseg, f_fusion,
                                           *self._avg_skips(all_skips_m, delta)[1:])
        else:
            L_seg, L_layer, seg = _segment(dseg, f_fusion)
        return {"L_mm": L_mm, "L_um": L_um, "L_seg": L_seg, "L_layer": L_layer, "mfd_loss": mfd,
                "seg": seg}

    # ---- inference: E_m -> UFE -> CMF -> Dseg (E_M, D_M, D_m unused) ----
    @torch.no_grad()
    def encode_all(self, xm_list):
        """Unimodal skips (level 0 dropped: Dseg uses levels 1-4) and UFE features."""
        skips, enh = [], []
        for m in range(self.n_mod):
            sk, bt = self.enc_m[m](xm_list[m])
            sk[0] = None
            skips.append(sk)
            enh.append(self.ufe[m](bt))
        return skips, enh

    @torch.no_grad()
    def decode_combo(self, skips, enh, delta):
        f = self.cmf(enh, delta)
        avg = self._avg_skips(skips, delta) if self.seg_dec.use_skips else None
        seg, _ = self.seg_dec(f, avg, deep=False)
        return seg

    @torch.no_grad()
    def forward_inference(self, xm_list, delta):
        """Literal path of our evaluation scripts (caller masks the inputs by delta)."""
        skips, enh = self.encode_all(xm_list)
        return self.decode_combo(skips, enh, delta)


def build_model(spec, S):
    return MMTSeg(chs=tuple(S["ch"]), crop=S["crop"], ufe_mode=spec["ufe"], cmf_mode=spec["cmf"],
                  use_skips=spec["skips"])


# =============================================================================
# 6. LOSSES
# =============================================================================
def region_targets(seg):
    """BraTS regions from labels {0,1,2,4}: WT = >0, TC = {1,4}, ET = 4."""
    return torch.stack([seg > 0, (seg == 1) | (seg == 4), seg == 4], dim=1).float()


class DiceBoundaryBCE(nn.Module):
    """Our loss (class 'GSLoss' in the training script): 0.5 soft Dice + 0.5 BCE with
    boundary voxels weighted x10. BCE in fp32 with the input clamp (crash fix 2)."""

    def __init__(self, dice_w=0.5, bdr_w=0.5, smooth=1e-6):
        super().__init__()
        self.dice_w, self.bdr_w, self.smooth = dice_w, bdr_w, smooth

    def _dice(self, pred, tgt):
        B, C = pred.shape[:2]
        p = pred.reshape(B, C, -1)
        t = tgt.reshape(B, C, -1)
        num = (p * t).sum(-1) * 2 + self.smooth
        denom = p.sum(-1) + t.sum(-1) + self.smooth
        return (1.0 - num / denom).mean()

    def _boundary_bce(self, pred, tgt):
        with no_autocast(pred.device.type):
            pred = pred.float().clamp(min=1e-7, max=1 - 1e-7)
            tgt = tgt.float()
            dilated = F.max_pool3d(tgt, kernel_size=3, stride=1, padding=1)
            eroded = -F.max_pool3d(-tgt, kernel_size=3, stride=1, padding=1)
            boundary = (dilated - eroded).clamp(0, 1)
            weights = 1.0 + 9.0 * boundary
            return F.binary_cross_entropy(pred, tgt, weight=weights.detach(), reduction="mean")

    def forward(self, pred, tgt, dtm=None, alpha=None):
        return self.dice_w * self._dice(pred, tgt) + self.bdr_w * self._boundary_bce(pred, tgt)


class GeneralizedSurfaceLoss(nn.Module):
    """Arm loss_gsl. Generalized Surface Loss (Celaya, Riviere & Fuentes, arXiv:2302.03868; MMTSeg
    ref. [12]) as released by its authors (MIST, mist/loss_functions/losses/generalized_surface.py)
    adapted to sigmoid region outputs:
      region  = 0.5 * Dice + 0.5 * BCE,  Dice = mean_k sum(T-P)^2 / (sum T^2 + sum P^2 + 1e-6)
      surface = mean_k [1 - sum_i (D_i (1 - (T_i + P_i)))^2 / (sum_i D_i^2 + 1e-6)]
      L       = alpha * region + (1 - alpha) * surface,  alpha linear 1 -> 0 (Celaya Eq. 14)."""

    def forward(self, pred, tgt, dtm, alpha):
        with no_autocast(pred.device.type):
            P = pred.float().clamp(min=1e-7, max=1 - 1e-7)
            T = tgt.float()
            Dm = dtm.float()
            dims = (2, 3, 4)
            dice = ((T - P) ** 2).sum(dims) / ((T ** 2).sum(dims) + (P ** 2).sum(dims) + 1e-6)
            region = 0.5 * dice.mean() + 0.5 * F.binary_cross_entropy(P, T, reduction="mean")
            num = ((Dm * (1.0 - (T + P))) ** 2).sum(dims)
            den = (Dm ** 2).sum(dims) + 1e-6
            surface = (1.0 - num / den).mean()
            return alpha * region + (1.0 - alpha) * surface


def gsl_alpha(epoch, epochs):
    return 1.0 if epochs <= 1 else 1.0 - (epoch - 1) / float(epochs - 1)


_S26 = None


def _struct26():
    global _S26
    if _S26 is None:
        _S26 = ndimage.generate_binary_structure(3, 3)
    return _S26


def gsl_dtm(seg):
    """Normalised signed distance maps (3, D, H, W) for WT, TC, ET of a training crop.
    Equal to SimpleITK.SignedMaurerDistanceMap (inside negative, contour 0, voxel units) followed by
    MIST's normalisation (interior / max interior distance, exterior / max exterior distance).
    Empty region in the crop -> 1 everywhere (MIST convention)."""
    regs = (seg > 0, (seg == 1) | (seg == 4), seg == 4)
    out = np.ones((3,) + tuple(seg.shape), dtype=np.float32)
    for k, T in enumerate(regs):
        if not T.any():
            continue
        eroded = ndimage.binary_erosion(T, structure=_struct26(), border_value=1)
        contour = T & ~eroded
        if not contour.any():            # region fills the whole crop: no boundary inside
            out[k] = -1.0
            continue
        dist = ndimage.distance_transform_edt(~contour).astype(np.float32)
        in_max = float(dist[T].max()) if T.any() else 0.0
        out_vals = dist[~T]
        ex_max = float(out_vals.max()) if out_vals.size else 0.0
        in_max = in_max if in_max > 0 else 1.0
        ex_max = ex_max if ex_max > 0 else 1.0
        out[k] = np.where(T, -dist / in_max, dist / ex_max)
    return out


def compute_losses(out, tgt, spec, crit, dtm=None, alpha=1.0):
    """L_total = w * L_MFD + L_um + L_mm + L_seg + L_layer (same order as the training script)
    from the outputs of MMTSeg.forward()."""
    L_mm = crit(out["seg_mm"], tgt, dtm, alpha)
    L_um = sum(crit(su, tgt, dtm, alpha) for su in out["seg_um"])
    L_seg = crit(out["seg"], tgt, dtm, alpha)
    L_layer = sum(crit(ds, tgt, dtm, alpha) for ds in out["deep_sup"])
    return combine_losses(L_mm, L_um, L_seg, L_layer, out["mfd_loss"], spec)


def combine_losses(L_mm, L_um, L_seg, L_layer, mfd_raw, spec):
    if spec["mfd_w"] > 0:
        L_mfd = spec["mfd_w"] * mfd_raw
        total = L_mfd + L_um + L_mm + L_seg + L_layer
    else:
        L_mfd = mfd_raw.detach() * 0.0
        total = L_um + L_mm + L_seg + L_layer
    return {"total": total, "L_mfd": L_mfd.detach(), "mfd_raw": mfd_raw.detach(),
            "L_um": L_um.detach(), "L_mm": L_mm.detach(), "L_seg": L_seg.detach(),
            "L_layer": L_layer.detach()}


def make_criterion(spec):
    return GeneralizedSurfaceLoss() if spec["loss"] == "gsl" else DiceBoundaryBCE(0.5, 0.5)


# =============================================================================
# 7. DATA (augmentation identical to the training script; seeded per epoch and patient)
# =============================================================================
def load_case(cases_dir, pid):
    """x float32 (4, H, W, D); seg (H, W, D) labels in their stored integer type. Same values
    as v1.0, without its extra full-volume copies (x.astype, seg -> int64: about 0.2 GB per
    case and DataLoader worker); training crops are converted to int64 in augment_sample."""
    with np.load(os.path.join(cases_dir, pid + ".npz")) as d:
        x = d["x"]
        seg = d["seg"]
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    if not np.issubdtype(seg.dtype, np.integer):
        seg = seg.astype(np.int64)
    return x, seg


def _random_crop(x, seg, target, rng):
    H, W, D = x.shape[1:]
    assert H >= target and W >= target and D >= target, "volume %s < %d^3" % (x.shape, target)
    h0 = int(rng.integers(0, H - target + 1))
    w0 = int(rng.integers(0, W - target + 1))
    d0 = int(rng.integers(0, D - target + 1))
    return (x[:, h0:h0 + target, w0:w0 + target, d0:d0 + target],
            seg[h0:h0 + target, w0:w0 + target, d0:d0 + target])


def _center_crop(x, seg, target):
    H, W, D = x.shape[1:]
    h0, w0, d0 = (H - target) // 2, (W - target) // 2, (D - target) // 2
    return (x[:, h0:h0 + target, w0:w0 + target, d0:d0 + target],
            seg[h0:h0 + target, w0:w0 + target, d0:d0 + target])


def _random_rotate_3d(x, seg, max_angle_deg=15.0, probability=0.3, rng=None):
    if rng.random() > probability:
        return x, seg
    angle = float(rng.uniform(-max_angle_deg, max_angle_deg))
    axis = int(rng.integers(0, 3))
    a = np.deg2rad(angle)
    c, s = float(np.cos(a)), float(np.sin(a))
    if axis == 0:
        R = [[1, 0, 0], [0, c, -s], [0, s, c]]
    elif axis == 1:
        R = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    else:
        R = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    theta = torch.from_numpy(np.hstack([np.array(R, np.float32),
                                        np.zeros((3, 1), np.float32)])).unsqueeze(0)
    H, W, D = x.shape[1:]
    grid = F.affine_grid(theta, (1, 1, H, W, D), align_corners=False)
    x_rot = F.grid_sample(torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0), grid,
                          mode="bilinear", padding_mode="zeros",
                          align_corners=False).squeeze(0).numpy()
    seg_rot = F.grid_sample(torch.from_numpy(seg.astype(np.float32)).unsqueeze(0).unsqueeze(0),
                            grid, mode="nearest", padding_mode="zeros",
                            align_corners=False).squeeze().numpy().astype(np.int64)
    return x_rot.astype(np.float32), seg_rot


def augment_sample(x, seg, crop, rng):
    """Crop -> rotation (p 0.3) -> intensity scale/shift on brain voxels -> flips -> modality
    subset; exactly the order and draws of BraTS2018Dataset.__getitem__ in the training script."""
    x, seg = _random_crop(x, seg, crop, rng)
    seg = seg.astype(np.int64)          # int64 as in the training script (crop only)
    x, seg = _random_rotate_3d(x, seg, rng=rng)
    for m in range(N_MOD):
        if x[m].max() > 0:
            brain = x[m] != 0
            x[m][brain] = x[m][brain] * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.1, 0.1))
    for ax in (1, 2, 3):
        if rng.random() > 0.5:
            x = np.flip(x, ax).copy()
            seg = np.flip(seg, ax - 1).copy()
    combo = ALL_COMBOS[int(rng.integers(len(ALL_COMBOS)))]
    return x, seg, combo


class TrainCases(Dataset):
    """Item key = (epoch, index). The augmentation RNG is seeded by (seed, epoch, index), so every
    arm sees the same crops/augmentations/subsets and a resumed epoch is identical."""

    def __init__(self, ids, cases_dir, crop, seed, with_dtm):
        self.ids = list(ids)
        self.cases_dir = cases_dir
        self.crop = crop
        self.seed = int(seed)
        self.with_dtm = with_dtm

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        epoch, idx = key
        rng = np.random.default_rng([self.seed, int(epoch), int(idx)])
        x, seg = load_case(self.cases_dir, self.ids[idx])
        x, seg, combo = augment_sample(x, seg, self.crop, rng)
        item = {"x": torch.from_numpy(np.ascontiguousarray(x)),
                "seg": torch.from_numpy(np.ascontiguousarray(seg)),
                "delta": torch.tensor(combo, dtype=torch.float32), "pid": self.ids[idx]}
        if self.with_dtm:
            item["dtm"] = torch.from_numpy(gsl_dtm(seg))
        return item


class EpochSampler(Sampler):
    def __init__(self, n, seed):
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        perm = np.random.default_rng([self.seed, self.epoch, 7919]).permutation(self.n)
        return iter([(self.epoch, int(i)) for i in perm])

    def __len__(self):
        return self.n


def collate_train(batch):
    out = {"x": torch.stack([b["x"] for b in batch]),
           "seg": torch.stack([b["seg"] for b in batch]),
           "delta": torch.stack([b["delta"] for b in batch]),
           "pid": [b["pid"] for b in batch]}
    if "dtm" in batch[0]:
        out["dtm"] = torch.stack([b["dtm"] for b in batch])
    return out


def plan_workers(setting, with_dtm=False, cap=None):
    """Number of DataLoader workers and the reason. "auto": at most 4 and CPU cores - 2, and only
    as many as the free RAM allows (about 1 GB per worker on Linux, 2 GB with the 'spawn' start
    of Windows/macOS where every worker loads PyTorch again; +0.4 GB for the GSL distance maps;
    3 GB stay free) and /dev/shm allows (Linux, batches are passed through it). 0 = the main
    process loads the data (slower, least memory). cap: limit after a RAM problem."""
    cpu = os.cpu_count() or 2
    if setting not in (None, "auto"):
        n, why = max(0, int(setting)), "NUM_WORKERS"
    else:
        n, why = max(1, min(4, cpu - 2)), "%d CPU cores" % cpu
        avail, _ = ram_status()
        if avail is not None:
            spawn = os.name == "nt" or sys.platform == "darwin"
            per = (2.0 if spawn else 1.0) + (0.4 if with_dtm else 0.0)
            by_ram = int(max(0.0, avail / 1e9 - 3.0) // per)
            if by_ram < n:
                n, why = by_ram, "%.1f GB RAM free" % (avail / 1e9)
        sf = shm_free()
        if sf is not None and n > 0 and int(sf // 0.4e9) < n:
            n, why = int(sf // 0.4e9), "/dev/shm %.2f GB free" % (sf / 1e9)
    if cap is not None and int(cap) < n:
        n, why = int(cap), "reduced after a RAM problem"
    return n, why


def resolve_num_workers(setting):
    """v1.0 interface."""
    return plan_workers(setting)[0]


# =============================================================================
# 8. METRICS (Dice, HD95, bAHD Eq. 16) - full volume, computed on the bounding box of
#    prediction U reference (+2 voxel margin): identical results, much faster.
# =============================================================================
_S6 = None


def _struct6():
    global _S6
    if _S6 is None:
        _S6 = ndimage.generate_binary_structure(3, 1)
    return _S6


def _bbox_union(a, b, margin=2):
    u = a | b
    sl = []
    for ax in range(3):
        other = tuple(j for j in range(3) if j != ax)
        nz = np.flatnonzero(u.any(axis=other))
        sl.append(slice(max(0, int(nz[0]) - margin), min(u.shape[ax], int(nz[-1]) + 1 + margin)))
    return tuple(sl)


def region_metrics(pred, gt, diag):
    """Dice; HD95 = 95th percentile of the symmetric surface distances (6-connected borders, as
    MedPy); bAHD (paper Eq. 16) = (sum_{g in G} d(g,S) + sum_{s in S} d(s,G)) / (2|G|) over all
    voxels. Both empty: Dice 1, HD95 0, bAHD 0. Exactly one empty (failure): Dice 0, HD95 =
    volume diagonal, bAHD undefined (NaN; reported as fail rate)."""
    s = int(np.count_nonzero(pred))
    g = int(np.count_nonzero(gt))
    if g == 0 and s == 0:
        return dict(status="both_empty", gt_vox=0, pred_vox=0, inter_vox=0, dice=1.0, hd95=0.0,
                    bahd=0.0, gtos=0.0, stog=0.0)
    if g == 0 or s == 0:
        return dict(status="fp" if g == 0 else "fn", gt_vox=g, pred_vox=s, inter_vox=0, dice=0.0,
                    hd95=float(diag), bahd=float("nan"), gtos=float("nan"), stog=float("nan"))
    sl = _bbox_union(pred, gt)
    P = pred[sl]
    G = gt[sl]
    inter = int(np.count_nonzero(P & G))
    dP = ndimage.distance_transform_edt(~P)
    dG = ndimage.distance_transform_edt(~G)
    gtos = float(dP[G].sum())
    stog = float(dG[P].sum())
    Ps = P ^ ndimage.binary_erosion(P, structure=_struct6())
    Gs = G ^ ndimage.binary_erosion(G, structure=_struct6())
    d1 = ndimage.distance_transform_edt(~Gs)[Ps]
    d2 = ndimage.distance_transform_edt(~Ps)[Gs]
    hd95 = float(np.percentile(np.concatenate([d1, d2]), 95))
    return dict(status="ok", gt_vox=g, pred_vox=s, inter_vox=inter, dice=2.0 * inter / (s + g),
                hd95=hd95, bahd=(gtos + stog) / (2.0 * g), gtos=gtos, stog=stog)


def dice_np(p, g):
    s, t = int(np.count_nonzero(p)), int(np.count_nonzero(g))
    if s == 0 and t == 0:
        return 1.0
    return 2.0 * int(np.count_nonzero(p & g)) / (s + t)


@torch.no_grad()
def dice_scores(pred, seg, smooth=1e-6):
    """Training Dice of the main output (as printed by the training script)."""
    p = (pred >= 0.5).float()
    t = region_targets(seg)

    def _d(pp, tt):
        B = pp.shape[0]
        pp = pp.reshape(B, -1)
        tt = tt.reshape(B, -1)
        return ((2 * (pp * tt).sum(1) + smooth) / (pp.sum(1) + tt.sum(1) + smooth)).mean().item()
    return {"WT": _d(p[:, 0], t[:, 0]), "TC": _d(p[:, 1], t[:, 1]), "ET": _d(p[:, 2], t[:, 2])}


# =============================================================================
# 9. INFERENCE (fast path: encoders + UFE once per window, CMF + Dseg per subset; equals the
#    literal masked forward because CMF and the skip average multiply features by delta)
# =============================================================================
def window_starts(dim, roi, overlap):
    stride = max(1, int(round(roi * (1.0 - overlap))))
    if dim <= roi:
        return [0]
    st = list(range(0, dim - roi + 1, stride))
    if st[-1] != dim - roi:
        st.append(dim - roi)
    return st


@torch.no_grad()
def predict_all_combos(model, x_np, roi, overlap, device, amp, acc_cpu=False):
    """Full-volume sliding-window prediction (uniform averaging of sigmoid outputs) for all 15
    subsets. Returns the masks bit-packed along the last axis, uint8 (15, 3, H, W, ceil(D/8))
    (1/8 of the RAM of bool; unpack_mask restores one mask). acc_cpu: keep the sums (1.6 GB for
    a 240x240x155 volume) in system RAM instead of GPU memory - the same float32 additions in
    the same order, so the masks are identical."""
    C, H, W, D = x_np.shape
    x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device)
    pads = [max(0, roi - s) for s in (H, W, D)]
    if any(pads):
        x = F.pad(x, (0, pads[2], 0, pads[1], 0, pads[0]))
    Hp, Wp, Dp = x.shape[1:]
    acc = torch.device("cpu") if acc_cpu else device
    prob = torch.zeros((len(ALL_COMBOS), N_CLS, Hp, Wp, Dp), dtype=torch.float32, device=acc)
    cnt = torch.zeros((Hp, Wp, Dp), dtype=torch.float32, device=acc)
    deltas = [torch.tensor([c], dtype=torch.float32, device=device) for c in ALL_COMBOS]
    for h in window_starts(Hp, roi, overlap):
        for w in window_starts(Wp, roi, overlap):
            for d in window_starts(Dp, roi, overlap):
                xw = x[:, h:h + roi, w:w + roi, d:d + roi].unsqueeze(0)
                with autocast_ctx(device, amp):
                    skips, enh = model.encode_all([xw[:, m:m + 1] for m in range(N_MOD)])
                    for ci, dl in enumerate(deltas):
                        p = model.decode_combo(skips, enh, dl)
                        prob[ci, :, h:h + roi, w:w + roi, d:d + roi] += p[0].float().to(acc)
                        del p
                cnt[h:h + roi, w:w + roi, d:d + roi] += 1.0
                del skips, enh
    prob /= cnt
    out = np.empty((len(ALL_COMBOS), N_CLS, H, W, (D + 7) // 8), dtype=np.uint8)
    for ci in range(len(ALL_COMBOS)):
        out[ci] = np.packbits((prob[ci, :, :H, :W, :D] >= 0.5).cpu().numpy(), axis=-1)
    del prob, cnt, x
    return out


def unpack_mask(packed, depth):
    """One bool mask (H, W, D) from predict_all_combos' bit-packed output."""
    return np.unpackbits(packed, axis=-1, count=depth).astype(bool)


@torch.no_grad()
def fastpath_check(model, x_crop, device, combos=("1000", "0110", "1111")):
    """max |p_fast - p_literal| on one window in fp32 (literal = inputs multiplied by delta, as in
    our evaluation scripts)."""
    model.eval()
    xt = torch.from_numpy(np.ascontiguousarray(x_crop)).unsqueeze(0).to(device)
    xm = [xt[:, m:m + 1] for m in range(N_MOD)]
    skips, enh = model.encode_all(xm)
    worst = 0.0
    for key in combos:
        dl = torch.tensor([[int(c) for c in key]], dtype=torch.float32, device=device)
        p_fast = model.decode_combo(skips, enh, dl)
        p_lit = model.forward_inference([xm[m] * dl[:, m].view(1, 1, 1, 1, 1)
                                         for m in range(N_MOD)], dl)
        worst = max(worst, float((p_fast - p_lit).abs().max()))
    return worst


@torch.no_grad()
def quick_val(model, ids, cases_dir, crop, device, amp):
    """Monitoring only: centre crop, Dice per subset and region. Returns (15, 3) means in %."""
    model.eval()
    res = np.zeros((len(ids), len(ALL_COMBOS), 3))
    for i, pid in enumerate(ids):
        x, seg = load_case(cases_dir, pid)
        x, seg = _center_crop(x, seg, crop)
        gts = (seg > 0, np.isin(seg, (1, 4)), seg == 4)
        xt = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(device)
        with autocast_ctx(device, amp):
            skips, enh = model.encode_all([xt[:, m:m + 1] for m in range(N_MOD)])
            for ci, combo in enumerate(ALL_COMBOS):
                dl = torch.tensor([combo], dtype=torch.float32, device=device)
                pb = (model.decode_combo(skips, enh, dl)[0].float() >= 0.5).cpu().numpy()
                for r in range(3):
                    res[i, ci, r] = dice_np(pb[r], gts[r])
    model.train()
    return 100.0 * res.mean(axis=0)


# =============================================================================
# 10. PATHS, SETTINGS, STATUS
# =============================================================================
PROTOCOL_KEYS = ("epochs", "seed", "crop", "ch", "lr", "poly", "wd", "batch", "sw_overlap",
                 "split_hash", "max_train", "max_eval")


class Paths(object):
    def __init__(self, work, data_root=None, results_name="results"):
        self.work = os.path.abspath(work)
        self.data = os.path.abspath(data_root) if data_root else os.path.join(self.work, "data")
        self.runs = os.path.join(self.work, "runs")
        self.results = os.path.join(self.work, results_name)
        self.logs = os.path.join(self.work, "logs")
        self.settings = os.path.join(self.work, "settings.json")
        self.preflight = os.path.join(self.work, "preflight.json")
        self.lock = os.path.join(self.work, "RUN.lock")
        for d in (self.work, self.data, self.runs, self.results, self.logs):
            os.makedirs(d, exist_ok=True)

    def arm(self, arm):
        d = os.path.join(self.runs, arm)
        os.makedirs(d, exist_ok=True)
        return d


def read_status(paths, arm):
    return read_json(os.path.join(paths.arm(arm), "status.json"), {"state": "new", "epoch": 0})


def write_status(paths, arm, **kw):
    st = read_status(paths, arm)
    st.update(kw)
    st["updated"] = now()
    write_json(os.path.join(paths.arm(arm), "status.json"), st)


def load_split(S):
    with open(S["split_file"], "r", encoding="utf-8") as f:
        sp = json.load(f)
    out = {k: list(sp[k]) for k in ("train", "val", "test")}
    if S.get("max_train"):
        out["train"] = out["train"][:int(S["max_train"])]
    if S.get("max_eval"):
        out["val"] = out["val"][:int(S["max_eval"])]
        out["test"] = out["test"][:int(S["max_eval"])]
    return out


# =============================================================================
# 11. WORKER: TRAIN ONE ARM, THEN EVALUATE IT
# =============================================================================
def _device(S):
    if S.get("device") == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        say("ERROR: no CUDA GPU visible to PyTorch (torch %s, CUDA build %s)."
            % (torch.__version__, torch.version.cuda))
        raise SystemExit(EXIT_DATA)
    return torch.device("cuda")


def _limit_gpu_memory(device):
    """Cap PyTorch at the memory free at start (minus a reserve): on Windows this turns a silent
    spill into system RAM (very slow) into a clean out-of-memory error that the runner handles."""
    if device.type != "cuda":
        return None
    try:
        free, total = torch.cuda.mem_get_info()
        frac = max(0.5, min(0.95, (free - 0.6e9) / float(total)))
        torch.cuda.set_per_process_memory_fraction(frac)
        return frac * total
    except Exception:
        return None


_SIM = {"oom": int(os.environ.get("MMTSEG_ABL_SIM_OOM", "0") or 0),            # test hooks for
        "eval_oom": int(os.environ.get("MMTSEG_ABL_SIM_EVAL_OOM", "0") or 0)}  # the fallbacks


def _forward_backward(model, batch, scaler, spec, crit, alpha, device, amp):
    """Forward pass, losses and backward pass of one training step (no optimizer step, so an
    error here leaves the weights unchanged). The gradients of the previous step are released
    after the forward pass, as in the training script (optimizer.zero_grad there)."""
    x = batch["x"].to(device, non_blocking=True)
    seg = batch["seg"].to(device, non_blocking=True)
    dlt = batch["delta"].to(device, non_blocking=True)
    dtm = batch["dtm"].to(device, non_blocking=True) if "dtm" in batch else None
    xm = [x[:, m:m + 1] for m in range(N_MOD)]
    tgt = region_targets(seg)
    with autocast_ctx(device, amp):
        P = model.train_losses(xm, x, dlt, tgt, crit, dtm, alpha)
        L = combine_losses(P["L_mm"], P["L_um"], P["L_seg"], P["L_layer"], P["mfd_loss"], spec)
    if _SIM["oom"] > 0 and _MEM["level"] == "none":
        _SIM["oom"] -= 1
        raise RuntimeError("CUDA out of memory. (simulated by MMTSEG_ABL_SIM_OOM)")
    loss = L["total"]
    finite = bool(torch.isfinite(loss.detach()).all().item())
    model.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    return L, P["seg"].detach(), seg, finite


def _optimizer_step(model, optimizer, scaler, spec):
    p = os.environ.get("MMTSEG_ABL_SIM_STEP_OOM")      # test hook: one OOM in the optimizer step
    if p and not os.path.exists(p) and _PARENT["pid"]:
        open(p, "w").close()
        raise RuntimeError("CUDA out of memory. (simulated by MMTSEG_ABL_SIM_STEP_OOM)")
    scaler.unscale_(optimizer)
    max_norm = float(spec["clip"]) if spec["clip"] else float("inf")
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
    scale_before = scaler.get_scale() if scaler.is_enabled() else 1.0
    if scaler.is_enabled() or math.isfinite(gnorm):
        scaler.step(optimizer)
    scaler.update()
    skipped = bool(scaler.is_enabled() and scaler.get_scale() < scale_before)
    return gnorm, skipped


def _step_result(L, pred, seg, finite, gnorm, skipped, spec):
    d = dice_scores(pred.float(), seg)
    r = {k: float(v.float().sum().item()) for k, v in L.items() if k != "total"}
    r.update(loss=float(L["total"].detach().float().sum().item()), finite=finite, gnorm=gnorm,
             clipped=bool(spec["clip"] and math.isfinite(gnorm) and gnorm > float(spec["clip"])),
             skipped=skipped, WT=d["WT"], TC=d["TC"], ET=d["ET"])
    return r


def _train_step(model, batch, optimizer, scaler, spec, crit, alpha, device, amp, on_oom=None):
    """One training step. on_oom(level) -> new level: called after an out-of-GPU-memory error in
    the forward/backward pass; the same iteration is then repeated in the new memory mode
    (weights, optimizer and scaler are untouched before the optimizer step)."""
    while True:
        oom_msg = None
        try:
            L, pred, seg, finite = _forward_backward(model, batch, scaler, spec, crit, alpha,
                                                     device, amp)
        except Exception as e:
            if on_oom is None or not is_oom(e):
                raise
            oom_msg = str(e).splitlines()[0][:150] if str(e) else type(e).__name__
        if oom_msg is None:
            break
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        on_oom(oom_msg)          # switches the memory mode or raises SystemExit(EXIT_OOM)
    gnorm, skipped = _optimizer_step(model, optimizer, scaler, spec)
    return _step_result(L, pred, seg, finite, gnorm, skipped, spec)


_PARENT = {"pid": None}


def parent_alive():
    """False when the orchestrator that launched this worker has died (e.g. the Jupyter kernel
    crashed): the worker then stops instead of training on unattended."""
    pp = _PARENT["pid"]
    if not pp:
        return True
    if os.name == "nt":
        return pid_alive(pp)
    return os.getppid() == pp


def _params_finite(model):
    return all(bool(torch.isfinite(p).all().item()) for p in model.parameters())


def _probe_level(model, batch, spec, crit, device, amp, level):
    """Peak GPU memory (bytes) of a training step in this memory mode, measured on a second
    forward+backward pass (the gradients of the first are alive during its forward pass, as in
    training; no optimizer step, weights unchanged). None = out of memory."""
    set_mem_level(level)
    scaler = make_scaler(amp)
    peak, oom = None, False
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    try:
        _forward_backward(model, batch, scaler, spec, crit, 1.0, device, amp)  # + cuDNN autotune
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _forward_backward(model, batch, scaler, spec, crit, 1.0, device, amp)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    except Exception as e:
        if not is_oom(e):
            raise
        oom = True
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    return None if oom else peak


def choose_mem_level(model, batch, spec, crit, device, amp, limit_bytes, resumed, mode="auto",
                     start=None):
    """GPU memory mode for training. mode "auto": the first of MEM_LEVELS (from 'start', the
    lowest mode that an earlier out-of-memory error left) whose measured peak + the Adam state
    (if not yet allocated) + 0.4 GB fits into 92% of the usable GPU memory. A fixed mode is
    used as is (or 'start' if an out-of-memory error already moved it). Returns (level, report)
    with report = {mode: peak bytes or None (out of memory)}."""
    if mode not in (None, "auto"):
        lvl = start or mode
        set_mem_level(lvl)
        return lvl, {}
    levels = list(MEM_LEVELS[MEM_LEVELS.index(start):] if start in MEM_LEVELS else MEM_LEVELS)
    if device.type != "cuda":
        set_mem_level(levels[0])
        return levels[0], {}
    adam = 0 if resumed else 2 * sum(p.numel() * 4 for p in model.parameters())
    cap = limit_bytes or torch.cuda.get_device_properties(0).total_memory
    report = {}
    for lvl in levels:
        peak = _probe_level(model, batch, spec, crit, device, amp, lvl)
        report[lvl] = peak
        if peak is not None and peak + adam + 0.4e9 <= 0.92 * cap:
            set_mem_level(lvl)
            return lvl, report
    ran = [l for l in levels if report.get(l) is not None]
    lvl = ran[-1] if ran else levels[-1]     # tight: the lowest-memory mode (OOM -> handled)
    set_mem_level(lvl)
    return lvl, report


def _mem_report(report):
    return ", ".join("%s %s" % (k, "OOM" if v is None else gb(v) + " GB") for k, v in report.items())


def _checkpoint_payload(model, optimizer, scaler, epoch, history, cfg, extra=None):
    d = {"epoch": int(epoch), "model": model.state_dict(), "optim": optimizer.state_dict(),
         "scaler": scaler.state_dict(), "history": history, "config": cfg}
    if extra:
        d.update(extra)
    return d


def _history_csv(path, history):
    if history:
        retry_io(lambda: pd.DataFrame(history).to_csv(path, index=False), path, tries=3,
                 wait=1.0, fatal=False)


def _make_loader(ds, sampler, S, nw, device):
    kw = dict(persistent_workers=True, prefetch_factor=2) if nw > 0 else {}
    return DataLoader(ds, batch_size=S["batch"], sampler=sampler, num_workers=nw,
                      collate_fn=collate_train, pin_memory=device.type == "cuda",
                      drop_last=False, **kw)


def check_disk(path, need_gb, what):
    """Stop cleanly (exit code EXIT_DISK) instead of failing in the middle of a save."""
    try:
        free = shutil.disk_usage(path).free
    except Exception:
        return
    if free < need_gb * 1e9:
        say("ERROR: only %.1f GB free on the disk of %s; %s needs about %.0f GB. Free some space "
            "and run again (everything finished so far is kept)." % (free / 1e9, path, what,
                                                                     need_gb))
        raise SystemExit(EXIT_DISK)


def _sim_ram_failure():
    """Test hook: MMTSEG_ABL_SIM_RAM=<marker file> -> one simulated 'worker killed' error."""
    p = os.environ.get("MMTSEG_ABL_SIM_RAM")
    if p and not os.path.exists(p):
        open(p, "w").close()
        raise RuntimeError("DataLoader worker (pid 99999) is killed by signal: Killed. "
                           "(simulated by MMTSEG_ABL_SIM_RAM)")


def train_arm(arm, S, paths, rt):
    spec = arm_spec(arm)
    device = _device(S)
    amp = device.type == "cuda"
    adir = paths.arm(arm)
    seed = int(S["seed"]) + 1000 * int(spec["seed_offset"])
    epochs = int(S["epochs"])
    split = load_split(S)
    cfg = {k: S[k] for k in PROTOCOL_KEYS}
    cfg.update(arm=arm, spec={k: spec[k] for k in ("ufe", "cmf", "skips", "loss", "mfd_w",
                                                     "clip", "seed_offset")}, seed_eff=seed,
               script=SCRIPT_VERSION)
    cfg_path = os.path.join(adir, "run_config.json")
    old = read_json(cfg_path)
    if old is not None:
        diff = [k for k in cfg if k != "script" and json.dumps(old.get(k), sort_keys=True)
                != json.dumps(cfg[k], sort_keys=True)]
        if diff:
            say("ERROR [%s]: this run folder was started with a different protocol (%s). Use a "
                "new WORK_ROOT_NAME or delete %s." % (arm, ", ".join(diff), adir))
            raise SystemExit(EXIT_DATA)
    else:
        write_json(cfg_path, cfg)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    limit = _limit_gpu_memory(device)
    model = build_model(spec, S).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # last.pt (weights + Adam, written as .tmp next to the previous one) + final.pt
    n_ms_keep = len(milestone_epochs(S)) if S.get("keep_milestones", KEEP_MILESTONE_WEIGHTS) else 0
    check_disk(adir, n_params * 4 * (3 * 2 + 1 + n_ms_keep) / 1e9 + 0.2,
               "training an arm (checkpoints)")
    optimizer = torch.optim.Adam(model.parameters(), lr=S["lr"], betas=(0.9, 0.999),
                                 weight_decay=S["wd"])
    scaler = make_scaler(amp)
    crit = make_criterion(spec)
    history, start_epoch = [], 1
    last_path = os.path.join(adir, "last.pt")
    final_path = os.path.join(adir, "final.pt")
    if os.path.exists(last_path):
        ck = torch_load(last_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optim"])
        try:
            scaler.load_state_dict(ck["scaler"])
        except Exception:
            pass
        history = list(ck.get("history", []))
        start_epoch = int(ck["epoch"]) + 1
        say("[%s] resumed from last.pt: continuing at epoch %d/%d" % (arm, start_epoch, epochs))
        del ck
        gc.collect()

    ms_epochs = milestone_epochs(S)
    keep_ms = bool(S.get("keep_milestones", KEEP_MILESTONE_WEIGHTS))

    def run_milestone(e):
        """Full validation at epoch e (weights of epoch e are in the model)."""
        if keep_ms:
            mp = os.path.join(adir, "milestones", "e%04d.pt" % e)
            if not os.path.exists(mp):
                os.makedirs(os.path.dirname(mp), exist_ok=True)
                sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                atomic_torch_save({"model": sd, "epoch": e, "arm": arm, "config": cfg,
                                   "mamba_impl": _MAMBA["impl"]}, mp)
                del sd
        model.zero_grad(set_to_none=True)
        _optimizer_state_to(optimizer, torch.device("cpu"))
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t_ms = time.time()
        try:
            dfm = evaluate_split(model, arm, _ms_split(e), split["val"], S, paths, device, amp,
                                 table=False)
        finally:
            _optimizer_state_to(optimizer, device)
            model.train()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print_milestone_table(arm, e, epochs, subset_summary(dfm), dfm["pid"].nunique())
        milestone_report(paths, arm, S, len(split["val"]))
        say("[%s]   full validation took %s; training continues" % (arm, hours(time.time() - t_ms)))

    if ms_epochs and start_epoch > 1 and (start_epoch - 1) in ms_epochs and not _eval_complete(
            os.path.join(adir, "eval_%s.csv" % _ms_split(start_epoch - 1)), len(split["val"])):
        say("[%s] the full validation of epoch %d was interrupted - finishing it first"
            % (arm, start_epoch - 1))
        run_milestone(start_epoch - 1)

    st = read_status(paths, arm)
    with_dtm = spec["loss"] == "gsl"
    nw, nw_why = plan_workers(S["num_workers"], with_dtm, st.get("workers_cap"))
    ds = TrainCases(split["train"], S["cases_dir"], S["crop"], seed, with_dtm)
    sampler = EpochSampler(len(ds), seed)

    # ---- GPU memory mode (probed on this GPU, before the DataLoader workers start) ----
    mode = S.get("gpu_memory_mode", "auto")
    start = st.get("mem_level_min")
    if mode == "cycle":                       # self-test: every mode in turn
        arms = list(S.get("arms") or [arm])
        mode = ALL_MEM_LEVELS[(arms.index(arm) if arm in arms else 0) % len(ALL_MEM_LEVELS)]
    if mode == "auto" and not start:
        pf = ((rt.get("arms") or {}).get(arm) or {}).get("mem_level")
        start = pf if pf in MEM_LEVELS else None
    if start_epoch <= epochs:
        probe_batch = collate_train([TrainCases(split["train"][:1], S["cases_dir"], S["crop"], seed,
                                                with_dtm)[(1, 0)]])
        level, report = choose_mem_level(model, probe_batch, spec, crit, device, amp, limit,
                                         start_epoch > 1, mode, start)
        del probe_batch
        mem_msg = level + (" (probed: %s)" % _mem_report(report) if report else "")
    else:
        level = start or ("none" if mode == "auto" else mode)
        set_mem_level(level)
        mem_msg = level
    write_status(paths, arm, mem_level=level, workers=nw)
    loader = _make_loader(ds, sampler, S, nw, device)

    def on_oom(msg):
        cur = _MEM["level"]
        nxt = next_mem_level(cur)
        if nxt is None:
            say("[%s] out of GPU memory even in the lowest-memory mode '%s' (%s)." % (arm, cur, msg))
            write_status(paths, arm, oom_exhausted=True)
            raise SystemExit(EXIT_OOM)
        say("[%s] out of GPU memory in mode '%s' -> switching to '%s' and repeating this "
            "iteration (identical maths, slower)." % (arm, cur, nxt))
        set_mem_level(nxt)
        write_status(paths, arm, mem_level=nxt, mem_level_min=nxt)

    avail, total = ram_status()
    say("")
    say("=" * 100)
    say("[%s] %s   (%s)" % (arm, spec["change"], now()))
    say("  %s" % spec["detail"])
    say("  params %.2f M | device %s | AMP %s | Mamba: %s" % (n_params / 1e6, device, amp,
                                                            rt.get("mamba_impl", _MAMBA["impl"])))
    say("  GPU memory mode: %s | usable GPU memory %s GB" % (mem_msg, gb(limit)))
    say("  DataLoader workers: %d (%s) | RAM free %s of %s GB" % (nw, nw_why, gb(avail), gb(total)))
    say("  epochs %d (start %d) | seed %d | train %d / val %d / test %d | LR %.0e poly %.1f | "
        "wd %.0e | batch %d" % (epochs, start_epoch, seed, len(split["train"]), len(split["val"]),
                                len(split["test"]), S["lr"], S["poly"], S["wd"], S["batch"]))
    say("=" * 100)
    write_status(paths, arm, state="training", epoch=start_epoch - 1, params=n_params,
                 change=spec["change"])

    stop_after = int(os.environ.get("MMTSEG_ABL_STOP_AFTER_EPOCH", "0") or 0)
    model.train()
    diverged_at = None
    t_arm = time.time()
    for epoch in range(start_epoch, epochs + 1):
        sampler.set_epoch(epoch)
        lr = S["lr"] * (1 - (epoch - 1) / float(epochs)) ** S["poly"]
        for g in optimizer.param_groups:
            g["lr"] = lr
        alpha = gsl_alpha(epoch, epochs) if spec["loss"] == "gsl" else float("nan")
        acc = {k: 0.0 for k in ("loss", "L_mfd", "mfd_raw", "L_um", "L_mm", "L_seg", "L_layer",
                                "WT", "TC", "ET")}
        n = n_fin = nonfinite = skipped = clipped = 0
        gn_sum, gn_max, wait = 0.0, 0.0, 0.0
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tl = time.time()
        for it, batch in enumerate(loader):
            wait += time.time() - tl
            if epoch == start_epoch and it == 0:
                _sim_ram_failure()
            r = _train_step(model, batch, optimizer, scaler, spec, crit,
                            alpha if spec["loss"] == "gsl" else 1.0, device, amp,
                            on_oom=on_oom if device.type == "cuda" or _SIM["oom"] else None)
            del batch
            n += 1
            if r["finite"]:
                n_fin += 1
                for k in acc:
                    acc[k] += r[k]
            else:
                nonfinite += 1
            skipped += int(r["skipped"])
            clipped += int(r["clipped"])
            if math.isfinite(r["gnorm"]):
                gn_sum += r["gnorm"]
                gn_max = max(gn_max, r["gnorm"])
            if (it + 1) % 25 == 0 and not parent_alive():
                say("[%s] the controlling process has stopped - exiting (epoch %d is redone on "
                    "resume)." % (arm, epoch))
                raise SystemExit(EXIT_INTERRUPT)
            if epoch == start_epoch and (it + 1) in (10, 40):
                per_it = (time.time() - t0) / (it + 1)
                rest = per_it * (len(ds) * (epochs - epoch + 1) - (it + 1))
                say("[%s]   speed %.2f s/iteration -> %.1f min/epoch, this arm about %s more "
                    "(training only)" % (arm, per_it, per_it * len(ds) / 60.0, hours(rest)))
            tl = time.time()
        ep_time = time.time() - t0
        means = {k: (v / n_fin if n_fin else float("nan")) for k, v in acc.items()}
        avail, _ = ram_status()
        rss = process_rss()
        row = {"arm": arm, "epoch": epoch, "lr": lr, "alpha": alpha}
        row.update(means)
        row.update(iters=n, nonfinite=nonfinite, amp_skipped=skipped,
                   gnorm_mean=gn_sum / max(1, n - nonfinite), gnorm_max=gn_max,
                   frac_clipped=clipped / max(1, n), epoch_s=ep_time, data_wait_s=wait,
                   peak_mem_gb=(torch.cuda.max_memory_allocated() / 1e9
                                if device.type == "cuda" else 0.0),
                   mem_mode=_MEM["level"], workers=nw,
                   ram_free_gb=(avail / 1e9 if avail is not None else float("nan")),
                   ram_run_gb=(rss / 1e9 if rss is not None else float("nan")))
        ok = _params_finite(model) and nonfinite <= 0.5 * max(1, n)
        if not ok:
            diverged_at = epoch
            row["diverged"] = True
            history.append(row)
            _history_csv(os.path.join(adir, "history.csv"), history)
            say("[%s] DIVERGED at epoch %d (non-finite loss in %d/%d iterations or non-finite "
                "weights). Training stops; the last finite weights (epoch %d) are evaluated."
                % (arm, epoch, nonfinite, n, epoch - 1))
            break
        if (epoch % int(S["val_every"]) == 0) or epoch == epochs:
            v = quick_val(model, split["val"], S["cases_dir"], S["crop"], device, amp)
            m15 = v.mean(axis=0)
            a4 = v[COMBO_KEYS.index(ALL4_KEY)]
            row.update(val_WT=m15[0], val_TC=m15[1], val_ET=m15[2], val_all4_WT=a4[0],
                       val_all4_TC=a4[1], val_all4_ET=a4[2])
        history.append(row)
        atomic_torch_save(_checkpoint_payload(model, optimizer, scaler, epoch, history, cfg),
                          last_path)
        _history_csv(os.path.join(adir, "history.csv"), history)
        write_status(paths, arm, state="training", epoch=epoch)
        el = time.time() - t_arm
        done_ep = epoch - start_epoch + 1
        eta = el / done_ep * (epochs - epoch)
        msg = ("[%s] ep %3d/%d lr %.1e%s | loss %.3f (mfd %.3f um %.3f mm %.3f seg %.3f layer "
               "%.3f) | train Dice WT %.1f TC %.1f ET %.1f | |g| %.2f max %.1f clip %d%% | "
               "skip %d nonfinite %d | %.0f s (wait %.0f s) | GPU %.1f GB %s | RAM free %s GB, "
               "run %s GB | ETA %s"
               % (arm, epoch, epochs, lr, ("" if spec["loss"] != "gsl" else " a %.2f" % alpha),
                  means["loss"], means["L_mfd"], means["L_um"], means["L_mm"], means["L_seg"],
                  means["L_layer"], 100 * means["WT"], 100 * means["TC"], 100 * means["ET"],
                  row["gnorm_mean"], gn_max, round(100 * row["frac_clipped"]), skipped,
                  nonfinite, ep_time, wait, row["peak_mem_gb"], _MEM["level"], gb(avail),
                  gb(rss), hours(eta)))
        say(msg)
        if "val_WT" in row:
            say("[%s]   quick val (centre crop, n=%d) Mean-15 Dice WT %.1f TC %.1f ET %.1f | "
                "ALL4 %.1f / %.1f / %.1f" % (arm, len(split["val"]), row["val_WT"],
                                             row["val_TC"], row["val_ET"], row["val_all4_WT"],
                                             row["val_all4_TC"], row["val_all4_ET"]))
        if epoch in ms_epochs:
            run_milestone(epoch)
        if not parent_alive():
            say("[%s] the controlling process has stopped - exiting after saving epoch %d."
                % (arm, epoch))
            raise SystemExit(EXIT_INTERRUPT)
        if stop_after and epoch >= stop_after and epoch < epochs:
            say("[%s] MMTSEG_ABL_STOP_AFTER_EPOCH=%d: simulated interruption." % (arm, stop_after))
            raise SystemExit(EXIT_INTERRUPT)
        if avail is not None and avail < 1.0e9 and nw > 0 and epoch < epochs:
            new = nw // 2
            say("[%s] only %s GB of RAM free -> DataLoader workers %d -> %d" % (arm, gb(avail),
                                                                                nw, new))
            del loader
            gc.collect()
            nw = new
            loader = _make_loader(ds, sampler, S, nw, device)
            write_status(paths, arm, workers=nw, workers_cap=nw)

    # ---- final weights (last finite epoch) ----
    del loader
    gc.collect()
    if diverged_at is not None:
        if os.path.exists(last_path):
            ck = torch_load(last_path, map_location="cpu")
            model.load_state_dict(ck["model"])
            last_ok = int(ck["epoch"])
            del ck
        else:
            last_ok = 0
    else:
        last_ok = epochs
    if not os.path.exists(final_path) or diverged_at is not None:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        atomic_torch_save({"model": sd, "epoch": last_ok, "arm": arm, "config": cfg,
                           "diverged_at": diverged_at, "mamba_impl": _MAMBA["impl"]}, final_path)
        del sd
    train_h = sum(float(h.get("epoch_s", 0.0)) for h in history) / 3600.0
    write_status(paths, arm, state="trained", epoch=last_ok, diverged_at=diverged_at,
                 train_hours=train_h, params=n_params)
    say("[%s] training finished (%s; weights of epoch %d, %.1f h of training)"
        % (arm, "DIVERGED at %d" % diverged_at if diverged_at else "complete", last_ok, train_h))
    model.zero_grad(set_to_none=True)       # gradients are not needed for the evaluation
    optimizer = None                       # (frees Adam; not "del": run_milestone refers to it)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, diverged_at


def evaluate_split(model, arm, split_name, ids, S, paths, device, amp, table=True):
    """Sliding-window evaluation of one split; per-patient rows appended to eval_<split>.csv
    (an interrupted evaluation resumes at the next patient). GPU inference runs in a thread so
    that the CPU metrics of one patient overlap with the GPU work on the next."""
    out_csv = os.path.join(paths.arm(arm), "eval_%s.csv" % split_name)
    done = set()
    if os.path.exists(out_csv):
        try:
            prev = pd.read_csv(out_csv, dtype={"combo": str, "pid": str},
                               float_precision="round_trip")
            cnt = prev.groupby("pid").size()
            done = set(cnt[cnt == len(ALL_COMBOS) * 3].index)
            if len(done) < prev["pid"].nunique():   # a partially written patient: rewrite file
                prev[prev["pid"].isin(done)].to_csv(out_csv, index=False)
        except Exception:
            done = set()
    todo = [p for p in ids if p not in done]
    model.eval()
    acc_cpu = {"on": bool(read_status(paths, arm).get("eval_acc_cpu"))}
    say("[%s] evaluating %s: %d patients (%d already done), 15 subsets, sliding window %d^3 / "
        "overlap %.1f%s" % (arm, split_name, len(ids), len(ids) - len(todo), S["crop"],
                            S["sw_overlap"], " (sums in system RAM)" if acc_cpu["on"] else ""))
    q = queue.Queue(maxsize=1)

    def predict(x):
        """Sliding-window masks; out of GPU memory -> the same computation with the sums in
        system RAM (identical masks), kept for the rest of this arm."""
        while True:
            failed = False
            try:
                if _SIM["eval_oom"] > 0 and not acc_cpu["on"]:
                    _SIM["eval_oom"] -= 1
                    raise RuntimeError("CUDA out of memory. (simulated by MMTSEG_ABL_SIM_EVAL_OOM)")
                return predict_all_combos(model, x, S["crop"], S["sw_overlap"], device, amp,
                                          acc_cpu=acc_cpu["on"])
            except Exception as e:
                if not is_oom(e) or acc_cpu["on"]:
                    raise
                failed = True
            if failed:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                acc_cpu["on"] = True
                write_status(paths, arm, eval_acc_cpu=True)
                say("[%s]   out of GPU memory in the sliding-window sums -> they are kept in "
                    "system RAM from now on (identical results, a little slower)" % arm)

    def producer():
        try:
            for pid in todo:
                x, seg = load_case(S["cases_dir"], pid)
                t = time.time()
                masks = predict(x)
                del x
                q.put((pid, seg, masks, time.time() - t))
            q.put(None)
        except BaseException as e:   # passed to the main thread
            q.put(("__error__", e, traceback.format_exc()))

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    k = len(ids) - len(todo)
    while True:
        item = q.get()
        if item is None:
            break
        if item[0] == "__error__":
            if is_oom(item[1]) or is_ram_error(item[1]) or is_disk_full(item[1]):
                say(item[2])
                raise item[1]
            raise RuntimeError("inference failed:\n" + item[2])
        pid, seg, masks, t_gpu = item
        if not parent_alive():
            say("[%s] the controlling process has stopped - exiting." % arm)
            raise SystemExit(EXIT_INTERRUPT)
        t = time.time()
        gts = (seg > 0, np.isin(seg, (1, 4)), seg == 4)
        diag = math.sqrt(float(sum(s * s for s in seg.shape)))
        depth = seg.shape[2]
        rows = []
        for ci, key in enumerate(COMBO_KEYS):
            for r, reg in enumerate(REGIONS):
                m = region_metrics(unpack_mask(masks[ci, r], depth), gts[r], diag)
                row = {"arm": arm, "split": split_name, "pid": pid, "combo": key,
                       "subset": COMBO_NAMES[ci], "region": reg}
                row.update(m)
                rows.append(row)
        df = pd.DataFrame(rows)
        retry_io(lambda: df.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv),
                                   index=False), out_csv)
        k += 1
        m15 = df.groupby("region")["dice"].mean()
        say("[%s]   %s %3d/%d %-22s Mean-15 Dice WT %5.1f TC %5.1f ET %5.1f | GPU %.1f s, "
            "metrics %.1f s" % (arm, split_name, k, len(ids), pid, 100 * m15["WT"],
                                100 * m15["TC"], 100 * m15["ET"], t_gpu, time.time() - t))
        del masks
        if os.environ.get("MMTSEG_ABL_STOP_IN_EVAL") == split_name and not done and k == 1 \
                and k < len(ids):                    # test hook: first attempt only
            say("[%s] MMTSEG_ABL_STOP_IN_EVAL=%s: simulated interruption." % (arm, split_name))
            raise SystemExit(EXIT_INTERRUPT)
    th.join(timeout=60)
    df = pd.read_csv(out_csv, dtype={"combo": str, "pid": str})
    if table:
        print_split_table(df, arm, split_name)
    return df


# ---- full validation during training (VAL_FULL_EVERY) ----
def milestone_epochs(S):
    """Epochs with a full validation evaluation during training. The last epoch is not one:
    the final evaluation after training covers it (and is reported with the milestones)."""
    vfe = int(S.get("val_full_every") or 0)
    return list(range(vfe, int(S["epochs"]), vfe)) if vfe > 0 else []


def _ms_split(epoch):
    return "val_e%04d" % int(epoch)


def _eval_complete(path, n_ids):
    if not os.path.exists(path):
        return False
    try:
        d = pd.read_csv(path, dtype={"pid": str, "combo": str})
    except Exception:
        return False
    cnt = d.groupby("pid").size()
    return int((cnt == len(ALL_COMBOS) * len(REGIONS)).sum()) >= n_ids


def subset_summary(df):
    """Per subset and region: mean Dice (%; failures count 0), bAHD mean and median over the
    defined cases (failures excluded, as in the result tables), HD95 median, failures."""
    rows = []
    for (key, reg), g in df.groupby(["combo", "region"]):
        defined = g[g["status"].isin(["ok", "both_empty"])]
        rows.append(dict(combo=key, subset=COMBO_NAMES[COMBO_KEYS.index(key)], region=reg,
                         n=int(g["pid"].nunique()), dice_mean=100 * g["dice"].mean(),
                         bahd_mean=defined["bahd"].mean(), bahd_median=defined["bahd"].median(),
                         hd95_median=g["hd95"].median(), n_fp=int((g["status"] == "fp").sum()),
                         n_fn=int((g["status"] == "fn").sum())))
    return pd.DataFrame(rows)


def _ms_mean15(ss):
    """Mean-15 (mean over the 15 subsets of the per-subset values) per region."""
    out = {}
    for reg in REGIONS:
        g = ss[ss["region"] == reg]
        for c in ("dice_mean", "bahd_mean", "bahd_median"):
            out[(c, reg)] = float(np.nanmean(g[c].values)) if len(g) else float("nan")
        out[("fail", reg)] = int(g["n_fp"].sum() + g["n_fn"].sum()) if len(g) else 0
    return out


def print_milestone_table(arm, epoch, epochs, ss, n):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rows = []
        for key, name in zip(COMBO_KEYS, COMBO_NAMES):
            sub = ss[ss["combo"] == key].set_index("region")
            if sub.empty:
                continue
            r = [key, name]
            r += [f1(sub.loc[reg, "dice_mean"], 1) for reg in REGIONS]
            r += [f1(sub.loc[reg, "bahd_mean"], 2) for reg in REGIONS]
            r += [f1(sub.loc[reg, "bahd_median"], 2) for reg in REGIONS]
            r.append("%d" % int(sub.loc["ET", "n_fp"] + sub.loc["ET", "n_fn"]))
            rows.append(r)
        m = _ms_mean15(ss)
        rows.append(["MEAN-15", ""] + [f1(m[("dice_mean", reg)], 1) for reg in REGIONS]
                    + [f1(m[("bahd_mean", reg)], 2) for reg in REGIONS]
                    + [f1(m[("bahd_median", reg)], 2) for reg in REGIONS]
                    + ["%d" % m[("fail", "ET")]])
    say("")
    say("[%s] FULL VALIDATION at epoch %d/%d (n=%d; sliding window, all 15 subsets): Dice %% "
        "(mean) | bAHD Eq.16 mm, mean and median over the defined cases | ET failures"
        % (arm, epoch, epochs, n))
    say(ascii_table(rows, ["subset", "modalities", "Dice WT", "TC", "ET", "bAHD mean WT", "TC",
                           "ET", "bAHD median WT", "TC", "ET", "ET fail"]))


def milestone_report(paths, arm, S, n_val, verbose=True):
    """All full-validation milestones of an arm so far (plus the final epoch once its validation
    evaluation is complete) -> runs/<arm>/val_milestones.csv and a Mean-15 progress table,
    with REFERENCE_CKPT's validation Mean-15 as a reference line when it was evaluated."""
    adir = paths.arm(arm)
    frames = []
    for e in milestone_epochs(S):
        pth = os.path.join(adir, "eval_%s.csv" % _ms_split(e))
        if _eval_complete(pth, n_val):
            ss = subset_summary(pd.read_csv(pth, dtype={"combo": str, "pid": str}))
            ss.insert(0, "epoch", e)
            frames.append(ss)
    pf = os.path.join(adir, "eval_val.csv")
    if _eval_complete(pf, n_val):
        last = read_status(paths, arm).get("epoch") or int(S["epochs"])
        ss = subset_summary(pd.read_csv(pf, dtype={"combo": str, "pid": str}))
        ss.insert(0, "epoch", int(last))
        frames.append(ss)
    if not frames:
        return None
    ms = pd.concat(frames, ignore_index=True)
    ms.insert(0, "arm", arm)
    retry_io(lambda: ms.to_csv(os.path.join(adir, "val_milestones.csv"), index=False),
             "val_milestones.csv")
    if verbose:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            rows = []
            for e, g in ms.groupby("epoch"):
                m = _ms_mean15(g)
                rows.append(["%d" % e] + [f1(m[("dice_mean", r)], 1) for r in REGIONS]
                            + [f1(m[("bahd_mean", r)], 2) for r in REGIONS]
                            + [f1(m[("bahd_median", r)], 2) for r in REGIONS]
                            + ["%d" % m[("fail", "ET")]])
            rp = os.path.join(paths.runs, EVAL_ONLY_ARM, "eval_val.csv")
            if arm != EVAL_ONLY_ARM and _eval_complete(rp, n_val):
                m = _ms_mean15(subset_summary(pd.read_csv(rp, dtype={"combo": str, "pid": str})))
                rows.append(["ref*"] + [f1(m[("dice_mean", r)], 1) for r in REGIONS]
                            + [f1(m[("bahd_mean", r)], 2) for r in REGIONS]
                            + [f1(m[("bahd_median", r)], 2) for r in REGIONS]
                            + ["%d" % m[("fail", "ET")]])
        say("")
        say("[%s] validation Mean-15 by epoch (n=%d, full evaluation)%s" % (
            arm, n_val, "; ref* = REFERENCE_CKPT (our 1000-epoch model with L_MFD)"
            if rows and rows[-1][0] == "ref*" else ""))
        say(ascii_table(rows, ["epoch", "Dice WT", "TC", "ET", "bAHD mean WT", "TC", "ET",
                               "bAHD median WT", "TC", "ET", "ET fail"]))
    return ms


def _optimizer_state_to(optimizer, device):
    """Move Adam's moment buffers (not the step counters) to device - exact, frees GPU memory
    for an evaluation during training."""
    for st in optimizer.state.values():
        for k, v in list(st.items()):
            if torch.is_tensor(v) and k != "step":
                st[k] = v.to(device)


def print_split_table(df, arm, split_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        _print_split_table(df, arm, split_name)


def _print_split_table(df, arm, split_name):
    rows = []
    for key, name in zip(COMBO_KEYS, COMBO_NAMES):
        sub = df[df["combo"] == key]
        r = [key, name]
        for metric, agg in (("dice", "mean"), ("hd95", "median"), ("bahd", "median")):
            for reg in REGIONS:
                v = sub[sub["region"] == reg][metric]
                val = v.mean() if agg == "mean" else v.median()
                r.append(f1(100 * val if metric == "dice" else val, 1 if metric == "dice" else 2))
        et = sub[sub["region"] == "ET"]
        r.append("%d" % int(et["status"].isin(["fp", "fn"]).sum()))
        rows.append(r)
    m = ["MEAN-15", ""]
    for metric, agg in (("dice", "mean"), ("hd95", "median"), ("bahd", "median")):
        for reg in REGIONS:
            vals = []
            for key in COMBO_KEYS:
                v = df[(df["combo"] == key) & (df["region"] == reg)][metric]
                vals.append(v.mean() if agg == "mean" else v.median())
            val = float(np.nanmean(vals))
            m.append(f1(100 * val if metric == "dice" else val, 1 if metric == "dice" else 2))
    m.append("%d" % int(df[df["region"] == "ET"]["status"].isin(["fp", "fn"]).sum()))
    rows.append(m)
    say("")
    say("[%s] %s (n=%d): Dice %% (mean) | HD95 mm (median) | bAHD Eq.16 mm (median, defined) | "
        "ET failures" % (arm, split_name, df["pid"].nunique()))
    say(ascii_table(rows, ["subset", "modalities", "Dice WT", "TC", "ET", "HD95 WT", "TC", "ET",
                           "bAHD WT", "TC", "ET", "ET fail"]))


def worker_main(arm, S, paths, rt, eval_ckpt=None):
    _PARENT["pid"] = os.getppid()
    device = _device(S)
    amp = device.type == "cuda"
    _MAMBA["impl"] = rt.get("mamba_impl", "torch")
    if _MAMBA["impl"] == "official" and not _have("mamba_ssm"):
        _MAMBA["impl"] = "torch"
    st = read_status(paths, arm)
    diverged = st.get("diverged_at")
    if eval_ckpt:                      # evaluation-only arm (REFERENCE_CKPT)
        spec = arm_spec(arm)
        _limit_gpu_memory(device)
        model = build_model(spec, S).to(device)
        ck = torch_load(eval_ckpt, map_location="cpu")
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            say("ERROR [%s]: checkpoint does not match the 'ours' architecture (missing %d, "
                "unexpected %d keys, e.g. %s)" % (arm, len(missing), len(unexpected),
                                                  (list(missing) + list(unexpected))[:3]))
            raise SystemExit(EXIT_DATA)
        write_status(paths, arm, state="trained", epoch=int(ck.get("epoch", 0) or 0)
                     if isinstance(ck, dict) else 0, change=spec["change"],
                     params=sum(p.numel() for p in model.parameters()),
                     ckpt_sha256=file_sha256(eval_ckpt))
        say("[%s] evaluating checkpoint %s (epoch %s)" % (arm, eval_ckpt,
                                                         ck.get("epoch", "?") if isinstance(ck, dict) else "?"))
        del ck, sd
    elif st.get("state") in ("trained", "evaluated") and os.path.exists(
            os.path.join(paths.arm(arm), "final.pt")):
        spec = arm_spec(arm)
        _limit_gpu_memory(device)
        model = build_model(spec, S).to(device)
        ck = torch_load(os.path.join(paths.arm(arm), "final.pt"), map_location="cpu")
        model.load_state_dict(ck["model"])
        del ck
        say("[%s] training already finished; evaluating final.pt" % arm)
    else:
        model, diverged = train_arm(arm, S, paths, rt)
    gc.collect()
    split = load_split(S)
    for sp in ("val", "test"):
        evaluate_split(model, arm, sp, split[sp], S, paths, device, amp)
        if sp == "val" and milestone_epochs(S) and not eval_ckpt:
            milestone_report(paths, arm, S, len(split["val"]))
    write_status(paths, arm, state="evaluated")
    if not S.get("keep_last", KEEP_LAST_CKPT):
        lp = os.path.join(paths.arm(arm), "last.pt")
        if os.path.exists(lp) and os.path.exists(os.path.join(paths.arm(arm), "final.pt")):
            os.remove(lp)
    say("[%s] done (%s)" % (arm, now()))
    return EXIT_DIVERGED if diverged else EXIT_OK


def _note_oom(paths, arm):
    """After an out-of-GPU-memory exit: make the restarted worker use less memory (training: the
    next memory mode; evaluation: sums in system RAM), or mark that nothing is left to try."""
    try:
        st = read_status(paths, arm)
        if st.get("state") in ("trained", "evaluated"):
            write_status(paths, arm, **({"oom_exhausted": True} if st.get("eval_acc_cpu")
                                        else {"eval_acc_cpu": True}))
        else:
            nxt = next_mem_level(_MEM["level"])
            write_status(paths, arm, **({"mem_level_min": nxt} if nxt else {"oom_exhausted": True}))
    except Exception:
        pass


# =============================================================================
# 12. PREFLIGHT (GPU check, Mamba choice, every arm: one real training step + fast-path check)
# =============================================================================
def preflight_main(S, paths):
    device = _device(S)
    amp = device.type == "cuda"
    rt = {"time": now(), "python": sys.version.split()[0], "torch": torch.__version__,
          "cuda_build": torch.version.cuda, "platform": platform.platform(), "arms": {}}
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        rt.update(gpu=prop.name, gpu_total_gb=total / 1e9, gpu_free_gb=free / 1e9,
                  capability="%d.%d" % (prop.major, prop.minor),
                  cudnn=torch.backends.cudnn.version())
        say("GPU: %s | %.1f GB total, %.1f GB free | compute %s | torch %s | CUDA %s | cuDNN %s"
            % (prop.name, total / 1e9, free / 1e9, rt["capability"], torch.__version__,
               torch.version.cuda, rt["cudnn"]))
        if free < 0.8 * total:
            say("NOTE: %.1f GB of GPU memory is used by other programs (display, browser, other "
                "notebooks); closing them leaves more for training." % ((total - free) / 1e9))
    avail, tot = ram_status()
    rt.update(ram_free_gb=None if avail is None else avail / 1e9,
              ram_total_gb=None if tot is None else tot / 1e9, wsl=is_wsl())
    nw_plan = {g: plan_workers(S["num_workers"], g) for g in (False, True)}
    say("RAM: %s GB free of %s GB%s | DataLoader workers: %d (%s), GSL arm %d"
        % (gb(avail), gb(tot), " (WSL2 virtual machine)" if rt["wsl"] else "",
           nw_plan[False][0], nw_plan[False][1], nw_plan[True][0]))
    if avail is not None and avail < 4e9:
        say("WARNING: little free RAM (%.1f GB). Close other programs; the data is then loaded "
            "with fewer worker processes (slower)." % (avail / 1e9))
    impl, msg = select_mamba_impl(S["mamba_impl"], device)
    rt["mamba_impl"] = impl
    rt["mamba_msg"] = msg
    say("Mamba: " + msg)
    limit = _limit_gpu_memory(device)
    rt["gpu_usable_gb"] = None if limit is None else limit / 1e9
    split = load_split(S)
    x_val, _ = load_case(S["cases_dir"], split["val"][0])
    x_win, _ = _center_crop(x_val, np.zeros(x_val.shape[1:], np.int64), S["crop"])
    rows = []
    for ai, arm in enumerate(S["arms"]):
        spec = arm_spec(arm)
        info = {"ok": False}
        t_arm = time.time()
        model = opt = scaler = batch = None
        try:
            torch.manual_seed(0)
            model = build_model(spec, S).to(device)
            info["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
            info["fastpath_maxdiff"] = fastpath_check(model, x_win, device)
            model.train()
            crit = make_criterion(spec)
            batch = collate_train([TrainCases(split["train"][:1], S["cases_dir"], S["crop"], 0,
                                              spec["loss"] == "gsl")[(1, 0)]])
            mode = S.get("gpu_memory_mode", "auto")
            if mode == "cycle":
                mode = ALL_MEM_LEVELS[ai % len(ALL_MEM_LEVELS)]
            level, report = choose_mem_level(model, batch, spec, crit, device, amp, limit, False,
                                             mode, None)
            info["mem_probe_gb"] = {k: (None if v is None else v / 1e9) for k, v in report.items()}
            # timed training steps (an out-of-memory error here -> next mode, steps repeated)
            while True:
                failed = None
                try:
                    opt = torch.optim.Adam(model.parameters(), lr=1e-6)
                    scaler = make_scaler(amp)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    ts = []
                    for i in range(4):
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        t = time.time()
                        r = _train_step(model, batch, opt, scaler, spec, crit, 0.5, device, amp)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        ts.append(time.time() - t)
                    break
                except Exception as e:
                    if not is_oom(e):
                        raise
                    failed = str(e).splitlines()[0][:100]
                opt = scaler = None
                model.zero_grad(set_to_none=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                nxt = next_mem_level(_MEM["level"])
                if nxt is None:
                    raise RuntimeError("out of GPU memory in every memory mode (%s)" % failed)
                set_mem_level(nxt)
            info["mem_level"] = _MEM["level"]
            info["loss_finite"] = bool(r["finite"])
            info["iter_s"] = float(np.mean(ts[1:]))
            info["peak_train_gb"] = (torch.cuda.max_memory_allocated() / 1e9
                                     if device.type == "cuda" else 0.0)
            if ai == 0:
                model.eval()
                xv = x_val
                t = time.time()
                xw = torch.from_numpy(np.ascontiguousarray(x_win)).unsqueeze(0).to(device)
                with torch.no_grad(), autocast_ctx(device, amp):
                    sk, en = model.encode_all([xw[:, m:m + 1] for m in range(N_MOD)])
                    for c in ALL_COMBOS:
                        model.decode_combo(sk, en, torch.tensor([c], dtype=torch.float32,
                                                                device=device))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                n_win = 1
                for dim in xv.shape[1:]:
                    n_win *= len(window_starts(dim, S["crop"], S["sw_overlap"]))
                rt["eval_s_per_patient"] = (time.time() - t) * n_win + 4.0
                del sk, en, xw
            tol = 1e-4
            info["ok"] = bool(info["loss_finite"] and info["fastpath_maxdiff"] <= tol)
            if info["fastpath_maxdiff"] > tol:
                info["error"] = "fast inference path differs from the literal forward"
        except Exception as e:
            info["error"] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else "")
            info["traceback"] = traceback.format_exc()
            say(info["traceback"])
        model = opt = scaler = batch = None
        info["preflight_s"] = time.time() - t_arm
        rt["arms"][arm] = info
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rows.append([arm, "ok" if info["ok"] else "FAILED", f1(info.get("params_M"), 2),
                     ("%.1e" % info["fastpath_maxdiff"]) if "fastpath_maxdiff" in info else "-",
                     info.get("mem_level", "-"), f1(info.get("peak_train_gb"), 1),
                     f1(info.get("iter_s"), 2), info.get("error", "")[:60]])
    say("")
    say(ascii_table(rows, ["arm", "status", "params M", "fast-path diff", "GPU memory mode",
                           "peak GB", "s/iter", "note"]))
    say("GPU memory modes (identical results): none = fastest; block / segment / segment+block ="
        " gradient checkpointing, about 1.25x / 1.4x / 1.6x the time per iteration.")
    write_json(paths.preflight, rt)
    return 0 if all(v["ok"] for v in rt["arms"].values()) else 1


# =============================================================================
# 13. RESULTS: STATISTICS, TABLES, FIGURES
# =============================================================================
def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if len(ok) == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def _mean15_boot(mat, n_boot, seed, use_median=False):
    """mat (patients x 15). Point = mean over subsets of the per-subset mean (or median) over
    patients (NaN = undefined, ignored); CI = patient bootstrap."""
    f = np.nanmedian if use_median else np.nanmean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        point = float(np.nanmean(f(mat, axis=0)))
        n = mat.shape[0]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = np.nanmean(f(mat[idx], axis=1), axis=1)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def _paired(a, b, n_boot, seed):
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    if d.size < 3:
        return dict(n=int(d.size), delta=float("nan"), lo=float("nan"), hi=float("nan"),
                    p=float("nan"))
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = float("nan")
    return dict(n=int(d.size), delta=float(d.mean()), lo=float(lo), hi=float(hi), p=p)


def _matrix(df, arm, split, region, metric):
    sub = df[(df["arm"] == arm) & (df["split"] == split) & (df["region"] == region)]
    if sub.empty:
        return None
    piv = sub.pivot(index="pid", columns="combo", values=metric).reindex(columns=COMBO_KEYS)
    return piv.sort_index()


def aggregate(paths, arms, ref="ours", n_boot=N_BOOT, verbose=True, expected=None,
              family_arms=None):
    """Collect every evaluated arm, write the result CSVs and figures, print the tables.
    family_arms: the arms of the Holm family (default: the arms' own 'family' flags)."""
    frames, hist = [], []
    for arm in arms:
        for sp in ("val", "test"):
            p = os.path.join(paths.runs, arm, "eval_%s.csv" % sp)
            if os.path.exists(p):
                frames.append(pd.read_csv(p, dtype={"combo": str, "pid": str}))
        hp = os.path.join(paths.runs, arm, "history.csv")
        if os.path.exists(hp):
            hist.append(pd.read_csv(hp))
    if hist:
        pd.concat(hist, ignore_index=True).to_csv(
            os.path.join(paths.results, "training_history_all.csv"), index=False)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    complete = {}
    for (arm, sp), g in df.groupby(["arm", "split"]):
        need = (expected or {}).get(sp)
        complete[(arm, sp)] = (g["pid"].nunique() == need) if need else True
    df.to_csv(os.path.join(paths.results, "per_patient_metrics.csv"), index=False)

    # ---- per subset ----
    rows = []
    for (arm, sp, key, reg), g in df.groupby(["arm", "split", "combo", "region"]):
        defined = g[g["status"].isin(["ok", "both_empty"])]
        rows.append(dict(arm=arm, split=sp, combo=key, subset=COMBO_NAMES[COMBO_KEYS.index(key)],
                         region=reg, n=len(g), dice_mean=100 * g["dice"].mean(),
                         dice_median=100 * g["dice"].median(), hd95_mean=g["hd95"].mean(),
                         hd95_median=g["hd95"].median(), bahd_mean=defined["bahd"].mean(),
                         bahd_median=defined["bahd"].median(),
                         n_fp=int((g["status"] == "fp").sum()), n_fn=int((g["status"] == "fn").sum())))
    per_sub = pd.DataFrame(rows)
    if ref in set(per_sub["arm"]):
        base = per_sub[per_sub["arm"] == ref].set_index(["split", "combo", "region"])["dice_mean"]
        per_sub["dice_delta_vs_ref"] = [
            r.dice_mean - base.get((r.split, r.combo, r.region), np.nan)
            for r in per_sub.itertuples()]
    per_sub.to_csv(os.path.join(paths.results, "per_subset_metrics.csv"), index=False)

    # ---- Mean-15 summary with bootstrap CIs ----
    summ = []
    ordered = [a for a in arms if a in set(df["arm"])]
    for arm in ordered:
        st = read_status(paths, arm)
        spec = arm_spec(arm)
        for sp in ("val", "test"):
            for ri, reg in enumerate(REGIONS):
                md = _matrix(df, arm, sp, reg, "dice")
                if md is None:
                    continue
                mh = _matrix(df, arm, sp, reg, "hd95")
                mb = _matrix(df, arm, sp, reg, "bahd")
                seed = 1000 + ri
                d = _mean15_boot(100 * md.values, n_boot, seed)
                hm = _mean15_boot(mh.values, n_boot, seed)
                hmed = _mean15_boot(mh.values, n_boot, seed, use_median=True)
                bm = _mean15_boot(mb.values, n_boot, seed)
                bmed = _mean15_boot(mb.values, n_boot, seed, use_median=True)
                g = df[(df["arm"] == arm) & (df["split"] == sp) & (df["region"] == reg)]
                summ.append(dict(
                    arm=arm, change=spec["change"], split=sp, region=reg, n=md.shape[0],
                    complete=complete.get((arm, sp), False), status=st.get("state"),
                    diverged_at=st.get("diverged_at"), epochs=st.get("epoch"),
                    train_hours=st.get("train_hours"), params_M=(st.get("params") or 0) / 1e6,
                    dice_mean15=d[0], dice_lo=d[1], dice_hi=d[2],
                    dice_all4=100 * float(md[ALL4_KEY].mean()),
                    hd95_mean15=hm[0], hd95_mean15_lo=hm[1], hd95_mean15_hi=hm[2],
                    hd95_median15=hmed[0], hd95_median15_lo=hmed[1], hd95_median15_hi=hmed[2],
                    bahd_mean15=bm[0], bahd_mean15_lo=bm[1], bahd_mean15_hi=bm[2],
                    bahd_median15=bmed[0], bahd_median15_lo=bmed[1], bahd_median15_hi=bmed[2],
                    fail_rate=100 * float(g["status"].isin(["fp", "fn"]).mean()),
                    n_fp=int((g["status"] == "fp").sum()), n_fn=int((g["status"] == "fn").sum())))
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(paths.results, "summary_mean15.csv"), index=False)

    # ---- paired differences versus the reference (per-patient Mean-15) ----
    pair_rows = []
    if ref in ordered:
        for sp in ("val", "test"):
            for ri, reg in enumerate(REGIONS):
                for metric in ("dice", "hd95", "bahd"):
                    mr = _matrix(df, ref, sp, reg, metric)
                    if mr is None:
                        continue
                    for arm in ordered:
                        if arm == ref:
                            continue
                        ma = _matrix(df, arm, sp, reg, metric)
                        if ma is None:
                            continue
                        common = mr.index.intersection(ma.index)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", category=RuntimeWarning)
                            a = np.nanmean(ma.loc[common].values, axis=1)
                            b = np.nanmean(mr.loc[common].values, axis=1)
                        scale = 100.0 if metric == "dice" else 1.0
                        r = _paired(scale * a, scale * b, n_boot * 5, 2000 + ri)
                        fam_ = (arm in family_arms) if family_arms is not None \
                            else bool(arm_spec(arm)["family"])
                        pair_rows.append(dict(split=sp, region=reg, metric=metric, arm=arm,
                                              reference=ref, change=arm_spec(arm)["change"],
                                              family=bool(fam_), **r))
    paired = pd.DataFrame(pair_rows)
    if not paired.empty:
        paired["p_holm"] = np.nan
        for (sp, reg, metric), g in paired.groupby(["split", "region", "metric"]):
            fam = g[g["family"]]
            if len(fam):
                paired.loc[fam.index, "p_holm"] = holm(fam["p"].values)
    paired.to_csv(os.path.join(paths.results, "paired_vs_reference.csv"), index=False)

    # ---- the main ablation table (test split) ----
    main_rows, printable = [], []
    for arm in ordered:
        s = summary[(summary["arm"] == arm) & (summary["split"] == "test")]
        if s.empty:
            continue
        row = {"arm": arm, "change": arm_spec(arm)["change"], "status": s.iloc[0]["status"],
               "complete": bool(s.iloc[0]["complete"]), "n_test": int(s.iloc[0]["n"]),
               "epochs": s.iloc[0]["epochs"], "diverged_at": s.iloc[0]["diverged_at"],
               "params_M": round(float(s.iloc[0]["params_M"]), 2),
               "train_hours": s.iloc[0]["train_hours"]}
        pr = [arm]
        for reg in REGIONS:
            x = s[s["region"] == reg].iloc[0]
            row["Dice_%s" % reg] = round(x["dice_mean15"], 2)
            row["Dice_%s_CI" % reg] = "%.2f-%.2f" % (x["dice_lo"], x["dice_hi"])
            pr.append("%.1f [%.1f, %.1f]" % (x["dice_mean15"], x["dice_lo"], x["dice_hi"]))
        for reg in REGIONS:
            if arm != ref and not paired.empty:
                q = paired[(paired["split"] == "test") & (paired["region"] == reg)
                           & (paired["metric"] == "dice") & (paired["arm"] == arm)]
            else:
                q = pd.DataFrame()
            if len(q):
                q = q.iloc[0]
                row["dDice_%s" % reg] = round(q["delta"], 2)
                row["dDice_%s_CI" % reg] = "%.2f-%.2f" % (q["lo"], q["hi"])
                row["p_%s" % reg] = q["p"]
                row["p_holm_%s" % reg] = q["p_holm"]
                star = ("*" if (np.isfinite(q["p_holm"]) and q["p_holm"] < 0.05) else "")
                pr.append("%+.2f%s" % (q["delta"], star))
            else:
                pr.append("ref" if arm == ref else "-")
        for reg in REGIONS:
            x = s[s["region"] == reg].iloc[0]
            row["HD95med_%s" % reg] = round(x["hd95_median15"], 2)
            row["bAHDmed_%s" % reg] = round(x["bahd_median15"], 3)
            row["fail_%s" % reg] = round(x["fail_rate"], 2)
        pr.append("%s/%s/%s" % tuple(f1(row["HD95med_%s" % r], 1) for r in REGIONS))
        pr.append("%s/%s/%s" % tuple(f1(row["bAHDmed_%s" % r], 2) for r in REGIONS))
        pr.append(f1(row["fail_ET"], 1))
        pr.append(("diverged@%s" % row["diverged_at"]) if row["diverged_at"] not in (None, "")
                  and str(row["diverged_at"]) != "nan" else ("" if row["complete"] else "partial"))
        main_rows.append(row)
        printable.append(pr)
    main = pd.DataFrame(main_rows)
    main.to_csv(os.path.join(paths.results, "ablation_main_table_test.csv"), index=False)
    if verbose and printable:
        say("")
        say("ABLATION - BraTS 2018 test set, Mean-15 over the 15 modality subsets (Dice %, "
            "95% patient-bootstrap CI)")
        say("dDice = arm - %s, per-patient Mean-15, paired; * = Holm-adjusted Wilcoxon p < 0.05 "
            "(family: the requested ablations)" % ref)
        say(ascii_table(printable, ["arm", "Dice WT", "Dice TC", "Dice ET", "dWT", "dTC", "dET",
                                    "HD95 med", "bAHD med", "ET fail %", "note"]))
        if "ours_seed2" in ordered and not paired.empty:
            q = paired[(paired["split"] == "test") & (paired["metric"] == "dice")
                       & (paired["arm"] == "ours_seed2")]
            if len(q):
                say("Seed-to-seed variation of the reference (ours_seed2 - ours, Mean-15 Dice): "
                    + ", ".join("%s %+.2f" % (r.region, r.delta) for r in q.itertuples())
                    + " pp. Ablation differences of this size or smaller cannot be told apart "
                      "from training noise.")
    try:
        make_figures(paths, df, summary, paired, per_sub, ordered, ref)
    except Exception as e:
        say("(figures skipped: %s)" % e)
    # ---- full validation during training (VAL_FULL_EVERY) ----
    ms_frames = []
    for arm in arms:
        mp = os.path.join(paths.runs, arm, "val_milestones.csv")
        if os.path.exists(mp):
            ms_frames.append(pd.read_csv(mp, dtype={"combo": str}))
    if ms_frames:
        msdf = pd.concat(ms_frames, ignore_index=True)
        msdf.to_csv(os.path.join(paths.results, "val_milestones.csv"), index=False)
        m15 = []
        for (a_, e_), g in msdf.groupby(["arm", "epoch"]):
            m = _ms_mean15(g)
            r_ = {"arm": a_, "epoch": int(e_)}
            for reg in REGIONS:
                r_.update({"dice_%s" % reg: m[("dice_mean", reg)],
                           "bahd_mean_%s" % reg: m[("bahd_mean", reg)],
                           "bahd_median_%s" % reg: m[("bahd_median", reg)]})
            r_["et_failures"] = m[("fail", "ET")]
            m15.append(r_)
        pd.DataFrame(m15).to_csv(os.path.join(paths.results, "val_milestones_mean15.csv"),
                                 index=False)
        try:
            milestone_figure(paths, msdf, df[df["split"] == "val"], ref)
        except Exception as e:
            say("(milestone figure skipped: %s)" % e)
    return main


PAPER_MEAN15 = {"dice": (87.50, 72.58, 64.63), "bahd": (4.14, 6.24, 3.75)}   # Kang et al.,
# Table III (Dice, %) and Table I (bAHD, mm), "Avg" over the 15 subsets, WT / TC / ET
PAPER_BAHD = {   # Table I (mm, WT / TC / ET) per subset, keys FLAIR T1ce T1 T2 (paper columns
    # re-mapped from its order T2, T1ce, T1, FLAIR, ...; identical to mmtseg_eval_v3.py)
    "0001": (4.45, 9.06, 5.01), "0100": (7.15, 7.48, 4.49), "0010": (8.42, 14.24, 6.08),
    "1000": (2.77, 6.68, 3.92), "0101": (3.93, 4.80, 3.35), "0110": (6.45, 6.66, 3.64),
    "1010": (3.10, 6.97, 5.60), "0011": (4.89, 7.00, 5.67), "1001": (2.67, 5.65, 3.58),
    "1100": (3.11, 3.93, 2.57), "1110": (3.35, 4.08, 2.53), "1011": (2.85, 6.03, 2.93),
    "1101": (2.94, 3.53, 2.27), "0111": (3.34, 3.72, 2.49), "1111": (2.79, 3.86, 2.19)}


def print_paper_comparison(paths, arms):
    """Test Mean-15 of the arms next to the published MMTSeg numbers."""
    p = os.path.join(paths.results, "summary_mean15.csv")
    if not os.path.exists(p):
        return
    sm = pd.read_csv(p)
    sm = sm[sm["split"] == "test"]
    rows = [["Kang et al. (published)", ""] + ["%.2f" % v for v in PAPER_MEAN15["dice"]]
            + ["%.2f" % v for v in PAPER_MEAN15["bahd"]] + ["-"] * 3]
    for a in arms:
        g = sm[sm["arm"] == a].set_index("region")
        if len(g) < len(REGIONS):
            continue
        st = read_status(paths, a)
        rows.append([a, "%s" % (st.get("epoch") or "")]
                    + ["%.2f" % g.loc[r, "dice_mean15"] for r in REGIONS]
                    + ["%.2f" % g.loc[r, "bahd_mean15"] for r in REGIONS]
                    + ["%.2f" % g.loc[r, "bahd_median15"] for r in REGIONS])
    if len(rows) < 2:
        return
    cols = ["model", "epochs"] + ["dice_%s" % r for r in REGIONS] + ["bahd_mean_%s" % r for r in
                                                                     REGIONS] + \
        ["bahd_median_%s" % r for r in REGIONS]
    retry_io(lambda: pd.DataFrame(rows, columns=cols).replace("-", np.nan).to_csv(
        os.path.join(paths.results, "paper_comparison.csv"), index=False), "paper_comparison.csv")
    ps = os.path.join(paths.results, "per_subset_metrics.csv")
    if os.path.exists(ps):                       # per subset: paper Table I bAHD next to ours
        q = pd.read_csv(ps, dtype={"combo": str})
        q = q[(q["split"] == "test") & (q["arm"].isin(arms))]
        out = []
        for key, name in zip(COMBO_KEYS, COMBO_NAMES):
            r = {"combo": key, "subset": name}
            for i, reg in enumerate(REGIONS):
                r["paper_bahd_%s" % reg] = PAPER_BAHD[key][i]
                for a in arms:
                    g = q[(q["arm"] == a) & (q["combo"] == key) & (q["region"] == reg)]
                    if len(g):
                        r["%s_dice_%s" % (a, reg)] = float(g["dice_mean"].iloc[0])
                        r["%s_bahd_mean_%s" % (a, reg)] = float(g["bahd_mean"].iloc[0])
            out.append(r)
        retry_io(lambda: pd.DataFrame(out).to_csv(
            os.path.join(paths.results, "paper_comparison_per_subset.csv"), index=False),
            "paper_comparison_per_subset.csv")
    say("")
    say("TEST Mean-15 versus the published MMTSeg (BraTS 2018; the paper's split is not public, so "
        "this comparison is descriptive):")
    say(ascii_table(rows, ["model", "epochs", "Dice WT", "TC", "ET", "bAHD mean WT", "TC", "ET",
                           "bAHD median WT", "TC", "ET"]))
    say("bAHD: Eq. 16, mean over the defined cases (failures excluded). The paper's bAHD values are "
        "not reproducible from its own Eq. 16 (e.g. WT 4.14 mm at Dice 87.5 vs our 0.54 mm at Dice "
        "87.6): compare Dice with the paper, bAHD only between our own rows.")


def milestone_figure(paths, msdf, val_df, ref):
    """Validation Mean-15 Dice and mean bAHD per region against the epoch, one line per arm;
    dashed: the reference arm's final validation Mean-15 (e.g. REFERENCE_CKPT)."""
    from matplotlib.figure import Figure
    arms = [a for a in msdf["arm"].unique()]
    fig = Figure(figsize=(13, 6.6), facecolor=SURF)
    axs = fig.subplots(2, 3)
    refm = None
    if ref in set(val_df["arm"]) and ref not in arms:
        refm = _ms_mean15(subset_summary(val_df[val_df["arm"] == ref]))
    for ri, reg in enumerate(REGIONS):
        for row, (col, lab) in enumerate((("dice_mean", "Dice % (Mean-15)"),
                                          ("bahd_mean", "bAHD mm, mean (Mean-15)"))):
            ax = axs[row, ri]
            _style_axis(ax)
            for ai, arm in enumerate(arms):
                g = msdf[(msdf["arm"] == arm) & (msdf["region"] == reg)]
                m = g.groupby("epoch")[col].apply(lambda v: float(np.nanmean(v.values)))
                ax.plot(m.index, m.values, marker="o", ms=4, lw=1.6,
                        color=PALETTE[ai % len(PALETTE)], label=arm)
            if refm is not None:
                ax.axhline(refm[(col, reg)], color=INK2, ls="--", lw=1.1,
                           label="%s (final)" % ref)
            ax.set_title("%s - %s" % (reg, lab), color=INK, fontsize=9.5)
            if row == 1:
                ax.set_xlabel("epoch", color=INK2, fontsize=9)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=max(1, len(l)), frameon=False, fontsize=9)
    fig.suptitle("Full validation during training (n=%d, sliding window, 15 subsets)"
                 % val_df["pid"].nunique() if len(val_df) else "Full validation during training",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(os.path.join(paths.results, "val_milestones.png"), dpi=150)


PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def _style_axis(ax):
    ax.set_facecolor(SURF)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def make_figures(paths, df, summary, paired, per_sub, arms, ref):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    # (1) forest plot of dDice versus the reference (test)
    if paired is not None and not paired.empty:
        q = paired[(paired["split"] == "test") & (paired["metric"] == "dice")]
        others = [a for a in arms if a != ref and a in set(q["arm"])]
        if others:
            fig = Figure(figsize=(11, 0.45 * len(others) + 1.6), facecolor=SURF)
            FigureCanvasAgg(fig)
            for k, reg in enumerate(REGIONS):
                ax = fig.add_subplot(1, 3, k + 1)
                _style_axis(ax)
                ax.axvline(0, color=BASE, linewidth=1.2)
                for yi, arm in enumerate(others[::-1]):
                    r = q[(q["arm"] == arm) & (q["region"] == reg)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    col = PALETTE[0] if bool(r.get("family", arm_spec(arm)["family"])) \
                        else MUTED
                    sig = np.isfinite(r["p_holm"]) and r["p_holm"] < 0.05
                    ax.plot([r["lo"], r["hi"]], [yi, yi], color=col, linewidth=2)
                    ax.plot([r["delta"]], [yi], "o", markersize=8, color=col,
                            markerfacecolor=col if sig else SURF, markeredgewidth=2)
                ax.set_yticks(range(len(others)))
                ax.set_yticklabels(others[::-1] if k == 0 else [], color=INK, fontsize=9)
                ax.set_title(reg, color=INK, fontsize=11)
                ax.set_xlabel("dDice vs %s (pp, Mean-15)" % ref, color=INK2, fontsize=9)
            fig.text(0.01, 0.01, "Test set; 95% bootstrap CI over patients. Filled: Holm-adjusted "
                     "Wilcoxon p < 0.05. Grey: seed replicate / optional arms (not in the family).",
                     color=INK2, fontsize=8)
            fig.tight_layout(rect=(0, 0.05, 1, 1))
            fig.savefig(os.path.join(paths.results, "ablation_forest_test.png"), dpi=150)

    # (2) heatmap of per-subset dDice versus the reference (test)
    if per_sub is not None and "dice_delta_vs_ref" in per_sub:
        t = per_sub[(per_sub["split"] == "test") & (per_sub["arm"] != ref)]
        others = [a for a in arms if a != ref and a in set(t["arm"])]
        if others:
            vmax = max(1.0, float(np.nanmax(np.abs(t["dice_delta_vs_ref"].values))))
            cmap = LinearSegmentedColormap.from_list("div", ["#c43c3b", "#f0efec", "#1c5cab"])
            fig = Figure(figsize=(15, 1.0 + 0.42 * len(others) * 3), facecolor=SURF)
            FigureCanvasAgg(fig)
            for k, reg in enumerate(REGIONS):
                ax = fig.add_subplot(3, 1, k + 1)
                M = np.array([[t[(t["arm"] == a) & (t["region"] == reg) & (t["combo"] == c)]
                               ["dice_delta_vs_ref"].mean() for c in COMBO_KEYS] for a in others])
                im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
                for i in range(M.shape[0]):
                    for j in range(M.shape[1]):
                        if np.isfinite(M[i, j]):
                            txt = "%.1f" % M[i, j]
                            ax.text(j, i, "0.0" if txt == "-0.0" else txt, ha="center",
                                    va="center", fontsize=7,
                                    color="#ffffff" if abs(M[i, j]) > 0.6 * vmax else INK)
                ax.set_yticks(range(len(others)))
                ax.set_yticklabels(others, fontsize=8, color=INK)
                ax.set_xticks(range(len(COMBO_KEYS)))
                ax.set_xticklabels(COMBO_NAMES if k == 2 else [], rotation=45, ha="right",
                                   fontsize=7, color=INK2)
                ax.set_title("%s: dDice (pp) vs %s per subset, test" % (reg, ref), color=INK,
                             fontsize=10, loc="left")
                fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
            fig.tight_layout()
            fig.savefig(os.path.join(paths.results, "delta_heatmap_test.png"), dpi=150)

    # (3) training curves
    hp = os.path.join(paths.results, "training_history_all.csv")
    if os.path.exists(hp):
        h = pd.read_csv(hp)
        fig = Figure(figsize=(14, 7.5), facecolor=SURF)
        FigureCanvasAgg(fig)
        panels = [("loss", "training loss (total)"), ("val_WT", "quick val Mean-15 Dice WT (%)"),
                  ("val_TC", "quick val Mean-15 Dice TC (%)"), ("val_ET", "quick val Mean-15 Dice ET (%)")]
        for k, (col, title) in enumerate(panels):
            ax = fig.add_subplot(2, 2, k + 1)
            _style_axis(ax)
            for i, arm in enumerate([a for a in arms if a in set(h["arm"])]):
                g = h[h["arm"] == arm]
                if col not in g:
                    continue
                g = g[np.isfinite(g[col].astype(float))]
                if g.empty:
                    continue
                ax.plot(g["epoch"], g[col], color=PALETTE[i % 8],
                        linestyle="-" if i < 8 else "--", linewidth=1.6,
                        marker="o" if col != "loss" else None, markersize=3, label=arm)
            ax.set_title(title, color=INK, fontsize=10, loc="left")
            ax.set_xlabel("epoch", color=INK2, fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if k == 0:
                ax.legend(fontsize=8, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(paths.results, "training_curves.png"), dpi=150)


# =============================================================================
# 13b. FORWARD ABLATION REPORT (v1.3): from the published model to ours
# =============================================================================
def _evaluated(paths, arm):
    st = read_json(os.path.join(paths.runs, arm, "status.json"), {}) or {}
    return st.get("state") == "evaluated"


def _pp15(df, arm, sp, reg, metric):
    """Per-patient Mean-15 (mean over the subsets in which the metric is defined)."""
    m = _matrix(df, arm, sp, reg, metric)
    if m is None:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        v = np.nanmean(m.values, axis=1)
    return pd.Series(v * (100.0 if metric == "dice" else 1.0), index=m.index)


def _pair_arms(df, a, b, sp, reg, metric, n_boot, seed):
    """Arm a minus arm b, paired over patients on the per-patient Mean-15."""
    A, B = _pp15(df, a, sp, reg, metric), _pp15(df, b, sp, reg, metric)
    if A is None or B is None:
        return None
    common = A.index.intersection(B.index)
    return _paired(A.loc[common].values, B.loc[common].values, n_boot, seed)


def _dstr(d, p_holm, nd=2):
    if d is None or not np.isfinite(d):
        return "-"
    return ("%+." + str(nd) + "f%s") % (d, "*" if (p_holm is not None and np.isfinite(p_holm)
                                                  and p_holm < 0.05) else "")


def forward_report(paths, S, verbose=True):
    """Roadmap from the paper model to ours (cumulative design) and the effect of every
    modification in two contexts: ADDED to the paper model (add_one design, or its roadmap
    step) and REMOVED from ours (the ablation arms in runs/, when they are evaluated)."""
    p = os.path.join(paths.results, "per_patient_metrics.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype={"combo": str, "pid": str})
    have = set(df["arm"])
    frames = [df]
    for a in list(LOO_ARM.values()) + ["ours", "ours_seed2"]:
        if a in have or not _evaluated(paths, a):
            continue
        for sp in ("val", "test"):
            q = os.path.join(paths.runs, a, "eval_%s.csv" % sp)
            if os.path.exists(q):
                frames.append(pd.read_csv(q, dtype={"combo": str, "pid": str}))
    df = pd.concat(frames, ignore_index=True)
    have = set(df["arm"])
    nb = int(S.get("n_boot", N_BOOT)) * 5
    order = list(S.get("forward_order") or FORWARD_ORDER)
    cum = list(S.get("forward_cumulative") or [])
    add_one = list(S.get("forward_add_one") or [])
    sp_ = os.path.join(paths.results, "summary_mean15.csv")
    summ = pd.read_csv(sp_) if os.path.exists(sp_) else pd.DataFrame(columns=["arm"])

    # ---- (1) roadmap (cumulative design) ----
    R = pd.DataFrame()
    if cum:
        rows = []
        for k, arm in enumerate(cum):
            added = "paper MMTSeg" if k == 0 else "+ " + FWD_SHORT[order[k - 1]]
            for sp in ("val", "test"):
                for ri, reg in enumerate(REGIONS):
                    rec = dict(step=k, added=added, arm=arm, split=sp, region=reg,
                               evaluated=arm in have)
                    x = summ[(summ["arm"] == arm) & (summ["split"] == sp)
                             & (summ["region"] == reg)] if len(summ) else summ
                    if len(x):
                        x = x.iloc[0]
                        rec.update({c: x[c] for c in (
                            "dice_mean15", "dice_lo", "dice_hi", "hd95_median15", "bahd_mean15",
                            "bahd_median15", "fail_rate", "complete", "diverged_at",
                            "train_hours", "params_M") if c in x.index})
                    for metric in ("dice", "bahd"):
                        for tag, other in (("step", cum[k - 1] if k else None),
                                           ("vs_paper", cum[0] if k else None)):
                            if other is None or arm not in have or other not in have:
                                continue
                            r = _pair_arms(df, arm, other, sp, reg, metric, nb,
                                           3000 + 10 * k + ri)
                            if r:
                                rec.update({"%s_%s" % (tag, metric): r["delta"],
                                            "%s_%s_lo" % (tag, metric): r["lo"],
                                            "%s_%s_hi" % (tag, metric): r["hi"],
                                            "%s_%s_p" % (tag, metric): r["p"]})
                    rows.append(rec)
        R = pd.DataFrame(rows)
        for col in [c for c in R.columns if c.endswith("_p")]:
            R[col + "_holm"] = np.nan
            for _, g in R.groupby(["split", "region"]):
                g2 = g[g[col].notna()]
                if len(g2):
                    R.loc[g2.index, col + "_holm"] = holm(g2[col].values)
        R.to_csv(os.path.join(paths.results, "forward_roadmap.csv"), index=False)

    # ---- (2) each modification in two contexts ----
    eff = []
    for c in order:
        one = forward_arm([c])
        k = order.index(c) + 1 if cum else None
        for sp in ("val", "test"):
            for ri, reg in enumerate(REGIONS):
                rec = dict(component=c, modification=FWD_LABEL[c], split=sp, region=reg)
                for metric in ("dice", "bahd"):
                    ctx = []
                    if add_one and one in have and PAPER_ARM in have:
                        ctx.append(("paper", one, PAPER_ARM))
                    if cum and k is not None and cum[k] in have and cum[k - 1] in have:
                        ctx.append(("roadmap", cum[k], cum[k - 1]))
                    if "ours" in have and LOO_ARM[c] in have:
                        ctx.append(("ours", "ours", LOO_ARM[c]))
                    for name, a, b in ctx:
                        r = _pair_arms(df, a, b, sp, reg, metric, nb, 5000 + ri)
                        if r:
                            rec.update({"%s_%s" % (name, metric): r["delta"],
                                        "%s_%s_lo" % (name, metric): r["lo"],
                                        "%s_%s_hi" % (name, metric): r["hi"],
                                        "%s_%s_p" % (name, metric): r["p"]})
                eff.append(rec)
    E = pd.DataFrame(eff)
    for col in [c for c in E.columns if c.endswith("_p")]:
        E[col + "_holm"] = np.nan
        for _, g in E.groupby(["split", "region"]):
            g2 = g[g[col].notna()]
            if len(g2):
                E.loc[g2.index, col + "_holm"] = holm(g2[col].values)
    E.to_csv(os.path.join(paths.results, "forward_component_effects.csv"), index=False)

    noise = None
    if "ours" in have and "ours_seed2" in have:
        noise = {reg: _pair_arms(df, "ours_seed2", "ours", "test", reg, "dice", nb, 7000)
                 for reg in REGIONS}

    if verbose:
        _forward_print(R, E, cum, order, noise, S)
    try:
        _forward_figures(paths, R, E, cum, order)
    except Exception as e:
        say("(forward figures skipped: %s)" % e)
    return R, E


def _forward_print(R, E, cum, order, noise, S):
    say("")
    say("FORWARD ABLATION (v1.3) - from the published MMTSeg to ours, BraTS 2018 test, Mean-15 "
        "over the 15 modality subsets")
    say("paper MMTSeg = UFE Fig. 3a, CMF Fig. 3b, no Dseg skips, GSL, Eq. 14 without L_MFD, no "
        "clipping; every arm %s epochs, same protocol, split and random numbers."
        % S.get("epochs"))
    if len(R):
        t = R[R["split"] == "test"]
        rows1, rows2 = [], []
        for k, arm in enumerate(cum):
            g = t[t["step"] == k].set_index("region")
            if g.empty or not bool(g["evaluated"].iloc[0]):
                rows1.append([k, g["added"].iloc[0] if len(g) else "", arm, "not yet trained",
                              "", "", "", "", "", ""])
                continue

            def gv(reg, col):
                return g.loc[reg, col] if col in g.columns else np.nan
            note = ""
            dv = gv("WT", "diverged_at")
            if isinstance(dv, (int, float, np.integer, np.floating)) and np.isfinite(dv):
                note = "diverged@%d" % int(dv)
            elif isinstance(dv, str) and dv not in ("", "nan", "None"):
                note = "diverged@%s" % dv
            rows1.append([k, g["added"].iloc[0], arm]
                         + ["%.1f [%.1f, %.1f]" % (gv(r, "dice_mean15"), gv(r, "dice_lo"),
                                                  gv(r, "dice_hi")) for r in REGIONS]
                         + [_dstr(gv(r, "step_dice"), gv(r, "step_dice_p_holm")) if k else "-"
                            for r in REGIONS] + [note])
            rows2.append([k, g["added"].iloc[0]]
                         + [_dstr(gv(r, "vs_paper_dice"), gv(r, "vs_paper_dice_p_holm")) if k
                            else "-" for r in REGIONS]
                         + ["%s/%s/%s" % tuple(f1(gv(r, "hd95_median15"), 1) for r in REGIONS),
                            "%s/%s/%s" % tuple(f1(gv(r, "bahd_mean15"), 2) for r in REGIONS),
                            "%s/%s/%s" % tuple(f1(gv(r, "bahd_median15"), 2) for r in REGIONS),
                            f1(gv("ET", "fail_rate"), 1),
                            "%s/%s/%s" % tuple(_dstr(gv(r, "step_bahd"), gv(r, "step_bahd_p_holm"))
                                               if k else "-" for r in REGIONS)])
        say("Roadmap (cumulative, order %s). Dice %% [95%% patient-bootstrap CI]; step dDice = "
            "this row - the row above (paired per patient; * Holm-adjusted Wilcoxon p < 0.05 over "
            "the %d steps)" % (" > ".join(FWD_SHORT[c] for c in order), len(order)))
        say(ascii_table(rows1, ["step", "added", "arm", "Dice WT", "Dice TC", "Dice ET", "step dWT",
                                "dTC", "dET", "note"]))
        if rows2:
            say("Same roadmap: change vs the paper model (Dice pp), HD95 median, bAHD Eq. 16 mean "
                "and median (mm, defined cases), ET failures, step change of the mean bAHD "
                "(negative = better)")
            say(ascii_table(rows2, ["step", "added", "vs paper dWT", "dTC", "dET", "HD95 med",
                                    "bAHD mean", "bAHD med", "ET fail %", "step dbAHD"]))
    if len(E):
        t = E[E["split"] == "test"]
        ctxs = [(c, lab) for c, lab in (("paper", "added to paper MMTSeg"),
                                        ("roadmap", "at its roadmap step"),
                                        ("ours", "in ours (ours - ours w/o it)"))
                if "%s_dice" % c in t.columns]
        if ctxs:
            rows = []
            for c in order:
                g = t[t["component"] == c].set_index("region")
                rows.append([FWD_SHORT[c]] + ["/".join(
                    _dstr(g.loc[r, "%s_dice" % cx] if "%s_dice" % cx in g.columns else np.nan,
                          g.loc[r, "%s_dice_p_holm" % cx] if "%s_dice_p_holm" % cx in g.columns
                          else np.nan, 1) for r in REGIONS) for cx, _ in ctxs])
            say("Effect of each modification on Mean-15 Dice (pp, WT/TC/ET; positive = it helps; "
                "* Holm over the 6 modifications)")
            say(ascii_table(rows, ["modification"] + [lab for _, lab in ctxs]))
    if noise:
        say("Seed-to-seed variation of ours (ours_seed2 - ours, Mean-15 Dice): "
            + ", ".join("%s %+.2f" % (reg, noise[reg]["delta"]) for reg in REGIONS if noise[reg])
            + " pp - differences of this size are within training noise.")


def _forward_figures(paths, R, E, cum, order):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if len(R):
        t = R[(R["split"] == "test") & R["evaluated"]]
        if len(t) and "dice_mean15" in t.columns:
            fig = Figure(figsize=(13, 7), facecolor=SURF)
            FigureCanvasAgg(fig)
            labels = ["paper"] + ["+" + FWD_SHORT[c] for c in order]
            for j, reg in enumerate(REGIONS):
                g = t[t["region"] == reg].sort_values("step")
                ax = fig.add_subplot(2, 3, j + 1)
                _style_axis(ax)
                ax.errorbar(g["step"], g["dice_mean15"],
                            yerr=[g["dice_mean15"] - g["dice_lo"], g["dice_hi"] - g["dice_mean15"]],
                            color=PALETTE[j], marker="o", capsize=3, linewidth=1.8)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels([], fontsize=8)
                ax.set_title("%s - Mean-15 Dice (%%)" % reg, color=INK, fontsize=11)
                ax2 = fig.add_subplot(2, 3, j + 4)
                _style_axis(ax2)
                ax2.axhline(0, color=BASE, linewidth=1.2)
                if "step_dice" in g.columns:
                    h = g[g["step"] > 0]
                    for _, r in h.iterrows():
                        if not np.isfinite(r.get("step_dice", np.nan)):
                            continue
                        sig = np.isfinite(r.get("step_dice_p_holm", np.nan)) and \
                            r["step_dice_p_holm"] < 0.05
                        ax2.plot([r["step"], r["step"]], [r["step_dice_lo"], r["step_dice_hi"]],
                                 color=PALETTE[j], linewidth=2)
                        ax2.plot([r["step"]], [r["step_dice"]], "o", markersize=8,
                                 color=PALETTE[j], markerfacecolor=PALETTE[j] if sig else SURF,
                                 markeredgewidth=2)
                ax2.set_xticks(range(len(labels)))
                ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=9, color=INK)
                ax2.set_xlim(-0.5, len(labels) - 0.5)
                ax.set_xlim(-0.5, len(labels) - 0.5)
                ax2.set_title("%s - step dDice (pp, vs the step before)" % reg, color=INK,
                              fontsize=10)
            fig.text(0.01, 0.01, "Test set, cumulative steps from the published MMTSeg to ours. "
                     "Error bars: 95% patient-bootstrap CI. Filled: Holm-adjusted Wilcoxon p < 0.05 "
                     "over the steps.", color=INK2, fontsize=8)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            fig.savefig(os.path.join(paths.results, "forward_roadmap_test.png"), dpi=150)
    if len(E):
        t = E[E["split"] == "test"]
        ctxs = [(c, lab, PALETTE[i]) for i, (c, lab) in enumerate(
            (("paper", "added to paper MMTSeg"), ("roadmap", "roadmap step"),
             ("ours", "in ours (ours - ours without it)"))) if "%s_dice" % c in t.columns]
        if ctxs:
            fig = Figure(figsize=(13, 0.5 * len(order) * len(ctxs) / 1.6 + 2.2), facecolor=SURF)
            FigureCanvasAgg(fig)
            for j, reg in enumerate(REGIONS):
                ax = fig.add_subplot(1, 3, j + 1)
                _style_axis(ax)
                ax.axvline(0, color=BASE, linewidth=1.2)
                for yi, c in enumerate(order[::-1]):
                    g = t[(t["component"] == c) & (t["region"] == reg)]
                    if g.empty:
                        continue
                    g = g.iloc[0]
                    for ci, (cx, lab, col) in enumerate(ctxs):
                        d = g.get("%s_dice" % cx, np.nan)
                        if not np.isfinite(d):
                            continue
                        yy = yi + (ci - (len(ctxs) - 1) / 2.0) * 0.22
                        sig = np.isfinite(g.get("%s_dice_p_holm" % cx, np.nan)) and \
                            g["%s_dice_p_holm" % cx] < 0.05
                        ax.plot([g["%s_dice_lo" % cx], g["%s_dice_hi" % cx]], [yy, yy], color=col,
                                linewidth=2)
                        ax.plot([d], [yy], "o", markersize=7, color=col,
                                markerfacecolor=col if sig else SURF, markeredgewidth=2,
                                label=lab if (yi == 0 and j == 0) else None)
                ax.set_yticks(range(len(order)))
                ax.set_yticklabels([FWD_SHORT[c] for c in order[::-1]] if j == 0 else [],
                                   color=INK, fontsize=10)
                ax.set_title(reg, color=INK, fontsize=11)
                ax.set_xlabel("dDice (pp, Mean-15); > 0 = the modification helps", color=INK2,
                              fontsize=9)
            fig.legend(loc="lower center", ncol=len(ctxs), frameon=False, fontsize=9)
            fig.tight_layout(rect=(0, 0.08, 1, 1))
            fig.savefig(os.path.join(paths.results, "forward_effects_test.png"), dpi=150)


# =============================================================================
# 14. DATASET: LOCATE OR DOWNLOAD, VERIFY
# =============================================================================
_SKIP_DIRS = {"runs", "results", "logs", "cases", ".git", "__pycache__", ".ipynb_checkpoints",
              "node_modules", "site-packages", "dist-packages", "envs", "pkgs", "anaconda3",
              "miniconda3", "AppData", "Library", "$RECYCLE.BIN", "System Volume Information"}


def _find_split_files(root, max_depth=6, time_limit=30.0):
    """Folders below root that contain split_lists.json (hidden and heavy folders skipped)."""
    found = []
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        return found
    base_depth = root.rstrip(os.sep).count(os.sep)
    t0 = time.time()
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath.count(os.sep) - base_depth >= max_depth or time.time() - t0 > time_limit:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        if "split_lists.json" in filenames:
            found.append(dirpath)
    return found


def _cases_dir_for(d):
    c = os.path.join(d, "cases")
    return c if os.path.isdir(c) else d


def _kagglehub_cache_dirs():
    """Where an earlier kagglehub download of KAGGLE_DATASET would be (reused, no download)."""
    owner, name = KAGGLE_DATASET.split("/")[:2]
    roots = [os.environ.get("KAGGLEHUB_CACHE"), os.path.join(os.path.expanduser("~"), ".cache",
                                                              "kagglehub")]
    return [os.path.join(r, "datasets", owner, name) for r in roots if r]


def inspect_dataset(d, crop):
    """Check one folder that contains split_lists.json. Returns a dict with ok (usable), exact
    (our dataset: 199/29/57 split and 240x240x155 volumes) and the reason when not usable."""
    r = {"dir": d, "ok": False, "exact": False}
    split_file = os.path.join(d, "split_lists.json")
    try:
        with open(split_file, "r", encoding="utf-8") as f:
            sp = json.load(f)
    except Exception as e:
        r["reason"] = "split_lists.json unreadable (%s)" % type(e).__name__
        return r
    if not isinstance(sp, dict) or not all(isinstance(sp.get(k), list)
                                           for k in ("train", "val", "test")):
        r["reason"] = "split_lists.json has no train/val/test lists"
        return r
    counts = {k: len(sp[k]) for k in ("train", "val", "test")}
    r["counts"] = counts
    empty = [k for k in ("train", "val", "test") if counts[k] == 0]
    if empty:
        r["reason"] = "empty %s list (train %d / val %d / test %d)" % (
            "/".join(empty), counts["train"], counts["val"], counts["test"])
        return r
    ids = sp["train"] + sp["val"] + sp["test"]
    if not all(isinstance(p, str) and p for p in ids):
        r["reason"] = "the lists do not contain patient names"
        return r
    if len(set(ids)) != len(ids):
        r["reason"] = "a patient appears twice in the lists"
        return r
    cases_dir = _cases_dir_for(d)
    missing = [p for p in ids if not os.path.isfile(os.path.join(cases_dir, p + ".npz"))]
    if missing:
        r["reason"] = "%d of %d case files missing (e.g. %s.npz)" % (len(missing), len(ids),
                                                                    missing[0])
        return r
    shapes = []
    for pid in (sp["train"][0], sp["val"][0], sp["test"][0]):
        try:
            x, seg = load_case(cases_dir, pid)
        except Exception as e:
            r["reason"] = "%s.npz unreadable (%s)" % (pid, type(e).__name__)
            return r
        if x.ndim != 4 or x.shape[0] != N_MOD or seg.shape != x.shape[1:]:
            r["reason"] = "arrays x %s / seg %s in %s are not (4, H, W, D) / (H, W, D)" % (
                x.shape, seg.shape, pid)
            return r
        if min(x.shape[1:]) < crop:
            r["reason"] = "volume %s is smaller than the %d^3 crop" % (
                "x".join(str(s) for s in x.shape[1:]), crop)
            return r
        labs = set(np.unique(seg).tolist())
        if not labs <= {0, 1, 2, 4}:
            r["reason"] = "labels %s are not BraTS {0, 1, 2, 4}" % sorted(labs)
            return r
        if not np.isfinite(x).all():
            r["reason"] = "non-finite intensities in %s" % pid
            return r
        shapes.append(tuple(int(s) for s in x.shape[1:]))
        del x, seg
    h = hashlib.sha1(json.dumps({k: sorted(sp[k]) for k in ("train", "val", "test")},
                                sort_keys=True).encode()).hexdigest()
    r.update(ok=True, split_file=split_file, cases_dir=cases_dir, shape=shapes[0], hash=h,
             ids=ids, exact=(counts == EXPECTED_SPLIT and all(s == EXPECTED_SHAPE
                                                               for s in shapes)))
    if not r["exact"]:
        r["reason"] = "a different dataset (train %d / val %d / test %d, volume %s; ours: %d / " \
                      "%d / %d, %s)" % (counts["train"], counts["val"], counts["test"],
                                        "x".join(str(s) for s in shapes[0]),
                                        EXPECTED_SPLIT["train"], EXPECTED_SPLIT["val"],
                                        EXPECTED_SPLIT["test"],
                                        "x".join(str(s) for s in EXPECTED_SHAPE))
    return r


def download_dataset(paths):
    """kagglehub download of KAGGLE_DATASET into <work>/data/<name> (public datasets need no
    account; for a private one put kaggle.json next to the notebook or set KAGGLE_USERNAME /
    KAGGLE_KEY)."""
    free = shutil.disk_usage(paths.data).free
    if free < 8e9:
        say("ERROR: only %.1f GB free on the disk of %s; the dataset download needs about 8 GB "
            "(3 GB archive + unpacked files) and the study about 15 GB more." % (free / 1e9,
                                                                               paths.data))
        raise SystemExit(EXIT_DISK)
    if not _have("kagglehub"):
        _pip_install(["kagglehub"])
    if not _have("kagglehub"):
        say("ERROR: the package kagglehub could not be installed (pip install kagglehub).")
        raise SystemExit(EXIT_DATA)
    for cand in (os.getcwd(), paths.work):
        if os.path.exists(os.path.join(cand, "kaggle.json")) and not os.environ.get("KAGGLE_KEY"):
            os.environ["KAGGLE_CONFIG_DIR"] = cand
    import kagglehub
    target = os.path.join(paths.data, KAGGLE_DATASET.split("/")[-1])
    say("Downloading Kaggle dataset %s (about 3 GB) into %s ..." % (KAGGLE_DATASET, target))
    try:
        try:
            return kagglehub.dataset_download(KAGGLE_DATASET, output_dir=target)
        except FileExistsError:
            return kagglehub.dataset_download(KAGGLE_DATASET, output_dir=target, force_download=True)
        except TypeError:   # old kagglehub without output_dir: cache inside the work folder
            os.environ["KAGGLEHUB_CACHE"] = os.path.join(paths.data, "kagglehub_cache")
            return kagglehub.dataset_download(KAGGLE_DATASET)
    except Exception as e:
        if is_disk_full(e):
            say("ERROR: the disk became full during the download (%s)." % e)
            raise SystemExit(EXIT_DISK)
        say("ERROR: download failed: %s: %s" % (type(e).__name__, e))
        say("  - check the internet connection and that the dataset %s is public, or\n"
            "  - put kaggle.json (Kaggle > Settings > API > Create New Token) next to this "
            "notebook, or\n  - download and unzip the dataset manually and set DATA_DIR at the "
            "top of the script to that folder." % KAGGLE_DATASET)
        raise SystemExit(EXIT_DATA)


def prepare_dataset(paths, data_dir=None, allow_download=True, crop=CROP, strict=True):
    """Find a suitable copy of the dataset, else download it. Every folder with a
    split_lists.json is checked (inspect_dataset). The automatic search accepts only our dataset
    (199/29/57, 240x240x155) unless strict=False; an explicitly given folder (DATA_DIR /
    --data-dir) must be usable. Returns the inspect_dataset() dict of the chosen folder."""
    rejected, seen = [], set()

    def scan(dirs):
        exact, other = [], []
        for d in dirs:
            d = os.path.abspath(d)
            if d in seen:
                continue
            seen.add(d)
            r = inspect_dataset(d, crop)
            if r["ok"]:
                (exact if r["exact"] else other).append(r)
            else:
                rejected.append((d, r.get("reason", "?")))
        key = lambda r: (not r["dir"].startswith(paths.data), len(r["dir"]))
        return sorted(exact, key=key), sorted(other, key=key)

    def show_rejected():
        if rejected:
            say("Dataset folders that were checked and are NOT used:")
            for d, why in rejected[:12]:
                say("  - %s\n      %s" % (d, why))
            if len(rejected) > 12:
                say("  ... and %d more" % (len(rejected) - 12))
            rejected[:] = []

    if data_dir:
        dirs = _find_split_files(data_dir)
        exact, other = scan(dirs)
        show_rejected()
        if not exact and not other:
            say("ERROR: DATA_DIR = %s does not contain a usable copy of the dataset%s. Set "
                "DATA_DIR = None to download it automatically." % (
                    data_dir, " (reasons above)" if dirs else " (no split_lists.json found)"))
            raise SystemExit(EXIT_DATA)
        r = (exact or other)[0]
        if not r["exact"] and strict:
            say("WARNING: DATA_DIR contains %s" % r["reason"])
        return r

    say("Looking for the dataset (%s) ..." % KAGGLE_DATASET)
    dirs = _find_split_files(paths.data)
    for k in _kagglehub_cache_dirs():
        dirs += _find_split_files(k)
    dirs += _find_split_files(os.getcwd(), max_depth=3, time_limit=20.0)
    for k in ("/kaggle/input/datasets/siamjsiam/mmtsegbrats2018", "/kaggle/input/mmtsegbrats2018"):
        dirs += _find_split_files(k)
    exact, other = scan(dirs)
    if exact or (other and not strict):
        r = (exact or other)[0]
        n_ign = len(rejected) + len(exact) + len(other) - 1      # all checked but the chosen
        if n_ign > 0:
            say("  (%d other folder(s) with a split_lists.json were checked and ignored)" % n_ign)
        rejected[:] = []
    else:
        rejected.extend((o["dir"], o["reason"]) for o in other)
        show_rejected()
        if not allow_download:
            say("ERROR: no usable copy of the dataset was found (download disabled).")
            raise SystemExit(EXIT_DATA)
        dl = download_dataset(paths)
        dirs = (_find_split_files(dl) if dl and os.path.isdir(dl) else []) + \
            _find_split_files(paths.data)
        seen.difference_update(os.path.abspath(d) for d in dirs)   # check again after download
        exact, other = scan(dirs)
        if not exact and not other:
            show_rejected()
            say("ERROR: the downloaded files are not a usable copy of the dataset (reasons "
                "above).")
            raise SystemExit(EXIT_DATA)
        r = (exact or other)[0]
        if not r["exact"]:
            say("WARNING: the downloaded dataset is %s" % r["reason"])
    show_rejected()
    return r


def check_case_files(info, paths):
    """Read every case file once (zip CRC check): a truncated or damaged file would otherwise
    stop training later. The result is remembered in <data>/data_check.json. Returns the list of
    damaged files (empty = all fine)."""
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    files = [os.path.join(info["cases_dir"], p + ".npz") for p in info["ids"]]
    sig = {"cases_dir": os.path.abspath(info["cases_dir"]), "split": info["hash"],
           "n": len(files), "bytes": int(sum(os.path.getsize(f) for f in files))}
    marker = os.path.join(paths.data, "data_check.json")
    old = read_json(marker) or {}
    if any(e.get("sig") == sig and e.get("ok") for e in old.get("checked", [])):
        return []
    say("Checking all %d case files once (%.1f GB; a damaged download is detected now, not "
        "during training) ..." % (len(files), sig["bytes"] / 1e9))
    t0 = time.time()

    def one(f):
        try:
            with zipfile.ZipFile(f) as z:
                names = set(z.namelist())
                if not {"x.npy", "seg.npy"} <= names:
                    return f, "x/seg arrays missing"
                badm = z.testzip()
                if badm:
                    return f, "damaged member %s" % badm
            return None
        except Exception as e:
            return f, "%s: %s" % (type(e).__name__, str(e)[:80])

    with ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2)))) as ex:
        bad = [res for res in ex.map(one, files) if res]
    if not bad:
        old.setdefault("checked", []).append({"sig": sig, "ok": True, "time": now()})
        old["checked"] = old["checked"][-5:]
        try:
            write_json(marker, old)
        except Exception:
            pass
        say("  all %d files are complete (%.0f s)" % (len(files), time.time() - t0))
    return bad


# =============================================================================
# 15. ORCHESTRATOR
# =============================================================================
def safe_aggregate(paths, arms, S, expected):
    try:
        out = aggregate(paths, arms, ref=S.get("ref_arm", "ours"), n_boot=S["n_boot"],
                        expected=expected, family_arms=S.get("family_arms"))
        if S.get("study") == "forward":
            forward_report(paths, S)
        return out
    except Exception as e:
        say("WARNING: result tables not updated (%s: %s); they are rebuilt after the next arm."
            % (type(e).__name__, e))
        return None


def resolve_reference_ckpt(spec, paths):
    """REFERENCE_CKPT: a local path, or 'kaggle:<owner>/<dataset>/<file inside the dataset>'."""
    if not spec:
        return None
    if not str(spec).startswith("kaggle:"):
        return spec if os.path.exists(spec) else None
    handle_path = str(spec)[len("kaggle:"):].strip("/")
    parts = handle_path.split("/")
    if len(parts) < 3:
        say("WARNING: REFERENCE_CKPT must look like kaggle:owner/dataset/file.pt")
        return None
    handle, inner = "/".join(parts[:2]), "/".join(parts[2:])
    target = os.path.join(paths.data, "reference_ckpt")
    local = os.path.join(target, inner)
    if os.path.exists(local):
        return local
    try:
        if not _have("kagglehub"):
            _pip_install(["kagglehub"])
        import kagglehub
        say("Downloading reference checkpoint %s from Kaggle dataset %s ..." % (inner, handle))
        try:
            got = kagglehub.dataset_download(handle, path=inner, output_dir=target)
        except TypeError:
            got = kagglehub.dataset_download(handle, path=inner)
        return got if os.path.isfile(got) else (local if os.path.exists(local) else None)
    except Exception as e:
        say("WARNING: reference checkpoint not downloaded (%s: %s); skipped." % (type(e).__name__, e))
        return None


def _kill_tree(p):
    """Stop a child and everything it started (DataLoader workers included)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True,
                           timeout=60)
        else:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=30)
            except Exception:
                pass
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        p.wait(timeout=60)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def run_child(script, args, log_files, env_extra=None, lock_path=None):
    """Run this script as a child process; relay its output line by line to the notebook (the
    main log is written by the Tee) and to extra per-arm logs. Ctrl+C / notebook interrupt stops
    the child cleanly."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, "-u", script] + list(args)
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    else:
        kw["start_new_session"] = True   # own process group: the whole tree can be stopped
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                         bufsize=1, universal_newlines=True, encoding="utf-8", errors="replace",
                         **kw)
    fhs = [open(f, "a", encoding="utf-8", errors="replace") for f in log_files]
    if lock_path:
        info = read_json(lock_path, {}) or {}
        info["child"] = p.pid
        write_json(lock_path, info)
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            for fh in fhs:
                fh.write(line)
                fh.flush()
        return p.wait()
    except KeyboardInterrupt:
        say("\nInterrupted: stopping the current job (the last completed epoch is saved; run the "
            "same command again to resume).")
        _kill_tree(p)
        raise
    finally:
        for fh in fhs:
            fh.close()
        if lock_path:
            info = read_json(lock_path, {}) or {}
            if info.get("pid") == os.getpid():
                info.pop("child", None)
                write_json(lock_path, info)


def keep_awake(on):
    """Windows only: stop the PC from going to sleep while the study runs (reverted at the end).
    The display may still switch off."""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = 0x80000000 | (0x00000001 if on else 0)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _acquire_lock(paths):
    info = read_json(paths.lock)
    if info:
        opid = info.get("pid")
        if opid != os.getpid() and pid_alive(opid):
            say("ERROR: another run is active in %s (process %s, started %s). Stop it first."
                % (paths.work, opid, info.get("started")))
            raise SystemExit(EXIT_DATA)
        cpid = info.get("child")
        if cpid and pid_alive(cpid) and cpid != os.getpid():
            say("Waiting for a training process from the previous run (PID %s) to stop ..." % cpid)
            for _ in range(150):
                time.sleep(2)
                if not pid_alive(cpid):
                    break
            if pid_alive(cpid):
                say("ERROR: process %s from the previous run is still running. End it (Task "
                    "Manager / kill %s) and run again." % (cpid, cpid))
                raise SystemExit(EXIT_DATA)
    write_json(paths.lock, {"pid": os.getpid(), "started": now(), "host": platform.node()})


def _other_active_runs(paths):
    """Runs of this script in sibling folders of the start folder whose process is alive."""
    out = []
    base = os.path.dirname(paths.work)
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for n in names:
        d = os.path.abspath(os.path.join(base, n))
        lk = os.path.join(d, "RUN.lock")
        if d == paths.work or not os.path.isfile(lk):
            continue
        info = read_json(lk, {}) or {}
        for key in ("pid", "child"):
            pid = info.get(key)
            if pid and pid != os.getpid() and pid_alive(pid):
                out.append((d, pid, info.get("started")))
                break
    return out


def _release_lock(paths):
    try:
        info = read_json(paths.lock)
        if info and info.get("pid") == os.getpid():
            os.remove(paths.lock)
    except Exception:
        pass


def _fresh_quick_folder(paths):
    """A quick test always starts from scratch (it checks the code, so nothing is reused)."""
    for d in (paths.runs, paths.results):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)
    for f in (paths.settings, paths.preflight):
        if os.path.exists(f):
            os.remove(f)


def _free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:
        return float("inf")


def orchestrate(args):
    quick = bool(getattr(args, "quick_test", False))
    long_run = bool(getattr(args, "long_run", False))
    forward = getattr(args, "study", "ablation") == "forward"
    plan = None
    if forward:
        if long_run:
            say("ERROR: --study forward and --long-run cannot be combined.")
            return 2
        plan = forward_plan(getattr(args, "forward_design", None) or FORWARD_DESIGN,
                            args.forward_order.split(",") if getattr(args, "forward_order", None)
                            else list(FORWARD_ORDER))
        if not args.arms:
            args.arms = ",".join(plan["arms"])
    results_name = "results_forward" if forward else "results"
    if long_run:                                   # LONG_RUN preset; explicit options win
        if not args.arms:
            args.arms = ",".join(LONG_RUN["arms"])
        if args.val_full_every is None:
            args.val_full_every = 1 if quick else LONG_RUN["val_full_every"]
        if not args.epochs and not quick:
            args.epochs = LONG_RUN["epochs"]
    root_name = LONG_RUN["work_root_name"] if long_run else WORK_ROOT_NAME
    if quick:
        work = os.path.abspath(args.work_root or os.path.join(os.getcwd(),
                                                              root_name + "_quicktest"))
        paths = Paths(work, data_root=os.path.join(os.getcwd(), WORK_ROOT_NAME, "data"),
                      results_name=results_name)
        for k, v in QUICK_TEST.items():
            if getattr(args, k, None) in (None, False, 0):
                setattr(args, k, v)
    else:
        work = os.path.abspath(args.work_root or os.path.join(os.getcwd(), root_name))
        paths = Paths(work, data_root=(os.path.join(os.getcwd(), WORK_ROOT_NAME, "data")
                                       if long_run and os.path.isdir(os.path.join(
                                           os.getcwd(), WORK_ROOT_NAME, "data")) else None),
                      results_name=results_name)
    script = os.path.abspath(args.script or __file__)
    log_main = os.path.join(paths.logs, "run_log.txt")
    old_out = sys.stdout
    tee = Tee(sys.stdout, log_main)
    sys.stdout = tee
    t_start = time.time()
    try:
        _acquire_lock(paths)
        if not (args.selftest or args.cpu or getattr(args, "allow_concurrent", False)):
            others = _other_active_runs(paths)
            if others:
                for d, pid, started in others:
                    say("ERROR: another run of this script is active in %s (process %s, started "
                        "%s)." % (d, pid, started))
                say("Two trainings on one GPU slow each other down and can run out of GPU "
                    "memory. Start this run after that one has finished (nothing is lost by "
                    "waiting), or add --allow-concurrent if this run gets a GPU of its own.")
                return 2
        keep_awake(True)
        if quick:
            _fresh_quick_folder(paths)
        say("")
        say("#" * 100)
        say("# %s   started %s" % (SCRIPT_VERSION, now()))
        if quick:
            say("# QUICK TEST: functional check of the whole pipeline on this PC (%d epochs, %d "
                "training patients, %d + %d evaluation patients). The numbers are NOT results."
                % (args.epochs, args.max_train, args.max_eval, args.max_eval))
        say("# work folder: %s" % work)
        say("# python %s | torch %s | %s%s" % (sys.version.split()[0], torch.__version__,
                                               platform.platform(), " | WSL2" if is_wsl() else ""))
        avail, tot = ram_status()
        say("# RAM %s GB free of %s GB | disk %.1f GB free" % (gb(avail), gb(tot),
                                                               _free_gb(work)))
        say("#" * 100)

        # ---- dataset ----
        arms = [a.strip() for a in (args.arms.split(",") if args.arms else ARMS) if a.strip()]
        for a in arms:
            arm_spec(a)
        ref_ckpt_set = bool(args.reference_ckpt or REFERENCE_CKPT)
        if forward and PAPER_ARM not in arms:
            say("ERROR: the forward study needs the arm '%s' (the published model)." % PAPER_ARM)
            return 2
        if "ours" not in arms and not forward:
            say("NOTE: the reference arm 'ours' is not in ARMS; paired differences use %s."
                % ("'%s' (REFERENCE_CKPT, our 1000-epoch model with L_MFD)" % EVAL_ONLY_ARM
                   if ref_ckpt_set else "nothing (set REFERENCE_CKPT to compare)"))
        crop = args.crop or CROP
        strict = not args.selftest
        dsel = dict(data_dir=args.data_dir or DATA_DIR, allow_download=not args.no_download,
                    crop=crop, strict=strict)
        info = prepare_dataset(paths, **dsel)
        bad = check_case_files(info, paths)
        if bad and not dsel["data_dir"] and info["dir"].startswith(paths.data + os.sep) \
                and dsel["allow_download"]:
            say("%d damaged case files in the downloaded copy (e.g. %s: %s): it is deleted and "
                "downloaded again." % (len(bad), os.path.basename(bad[0][0]), bad[0][1]))
            top = os.path.relpath(info["dir"], paths.data).split(os.sep)[0]
            shutil.rmtree(os.path.join(paths.data, top), ignore_errors=True)
            info = prepare_dataset(paths, **dsel)
            bad = check_case_files(info, paths)
        if bad:
            for f, why in bad[:5]:
                say("  damaged: %s (%s)" % (f, why))
            say("ERROR: %d case files of %s are damaged. Delete that folder (or download the "
                "dataset again) and run again." % (len(bad), info["cases_dir"]))
            return 2
        data_dir, split_file, cases_dir = info["dir"], info["split_file"], info["cases_dir"]
        counts, split_hash, shape = info["counts"], info["hash"], info["shape"]
        say("Dataset: %s\n  cases: %s | train %d, val %d, test %d | volume %s | split sha1 %s"
            % (data_dir, cases_dir, counts["train"], counts["val"], counts["test"],
               "x".join(str(s) for s in shape), split_hash[:12]))
        if not args.selftest:
            for k, v in EXPECTED_SPLIT.items():
                if counts[k] != v:
                    say("WARNING: %s has %d patients (expected %d for our BraTS 2018 split)"
                        % (k, counts[k], v))

        # ---- settings ----
        S = dict(epochs=int(args.epochs or EPOCHS_PER_ARM), seed=SEED, crop=crop,
                 ch=list(args.ch or CH), lr=LR_INIT, poly=POLY_POWER, wd=WEIGHT_DECAY,
                 batch=BATCH_SIZE, sw_overlap=SW_OVERLAP, split_hash=split_hash,
                 max_train=args.max_train, max_eval=args.max_eval,
                 val_every=int(args.val_every or VAL_EVERY), num_workers=(
                     args.num_workers if args.num_workers is not None else NUM_WORKERS),
                 gpu_memory_mode=args.mem_mode or ("cycle" if args.selftest else GPU_MEMORY_MODE),
                 mamba_impl=args.mamba or MAMBA_IMPL, keep_last=KEEP_LAST_CKPT and not quick,
                 n_boot=int(args.n_boot or N_BOOT), arms=arms, data_dir=data_dir,
                 split_file=split_file, cases_dir=cases_dir,
                 device="cpu" if args.cpu else "cuda", script_version=SCRIPT_VERSION,
                 reference_ckpt=args.reference_ckpt or REFERENCE_CKPT, quick_test=quick,
                 val_full_every=int(args.val_full_every if args.val_full_every is not None
                                    else VAL_FULL_EVERY),
                 keep_milestones=bool(KEEP_MILESTONE_WEIGHTS and not quick),
                 ref_arm=(PAPER_ARM if forward else "ours" if "ours" in arms
                          else EVAL_ONLY_ARM if ref_ckpt_set else "ours"),
                 long_run=long_run, study="forward" if forward else "ablation",
                 family_arms=[a for a in arms if a != PAPER_ARM] if forward else None,
                 forward_design=plan["design"] if forward else None,
                 forward_order=plan["order"] if forward else None,
                 forward_cumulative=plan["cumulative"] if forward else None,
                 forward_add_one=plan["add_one"] if forward else None)
        old = read_json(paths.settings)
        budget = args.time_budget if args.time_budget is not None else TIME_BUDGET_HOURS
        if quick:
            budget = None
        if old and old.get("epochs_rule") == "time_budget":
            S["epochs"] = old["epochs"]                       # frozen at the first run
            S["epochs_rule"], S["time_budget_h"] = "time_budget", old.get("time_budget_h")
            if args.epochs:
                S["epochs"] = int(args.epochs)
        elif budget and (not old or old.get("epochs_rule") == "pending_budget"):
            S["epochs_rule"], S["time_budget_h"] = "pending_budget", float(budget)
        else:
            S["epochs_rule"] = "fixed"
            if budget and old:
                say("NOTE: TIME_BUDGET_HOURS is ignored: this run folder already uses %s epochs "
                    "per arm." % old.get("epochs"))
        if old:
            keys = [k for k in PROTOCOL_KEYS
                    if not (k == "epochs" and S["epochs_rule"] == "pending_budget")]
            diff = [k for k in keys if json.dumps(old.get(k)) != json.dumps(S.get(k))]
            if diff:
                say("ERROR: %s was started with a different protocol (%s: %s -> %s).\n"
                    "Mixing budgets would invalidate the ablation. Set WORK_ROOT_NAME to a new "
                    "folder (or delete %s) and run again." % (
                        work, diff[0], old.get(diff[0]), S.get(diff[0]), paths.runs))
                raise SystemExit(EXIT_DATA)
        write_json(paths.settings, S)
        expected = {"val": len(load_split(S)["val"]), "test": len(load_split(S)["test"])}

        say("")
        ep_txt = (str(S["epochs"]) if S["epochs_rule"] != "pending_budget" else
                  "(set from the %.0f h time budget after the preflight)" % S["time_budget_h"])
        say("Protocol: %s epochs per arm, Adam lr %.0e poly %.1f, wd %.0e, batch %d, crop %d^3, "
            "seed %d, AMP; final model = last epoch; evaluation = sliding window %d^3 / %.1f, "
            "15 subsets, val n=%d, test n=%d" % (ep_txt, S["lr"], S["poly"], S["wd"], S["batch"],
                                                 S["crop"], S["seed"], S["crop"], S["sw_overlap"],
                                                 expected["val"], expected["test"]))
        if S["val_full_every"] > 0:
            say("Full validation (sliding window, 15 subsets, Dice and bAHD) every %d epochs "
                "during training%s; monitoring only (the final model is the last epoch)."
                % (S["val_full_every"], ", milestone weights kept" if S["keep_milestones"] else ""))
        if forward:
            say("Forward ablation (%s design%s): the published MMTSeg, then our modifications "
                "added; tables and figures in %s" % (
                    plan["design"], "" if plan["design"] == "add_one" else
                    ", order " + " > ".join(FWD_SHORT[c] for c in plan["order"]), paths.results))
            say(ascii_table([[a, forward_describe(a), read_status(paths, a).get("state")]
                             for a in arms], ["arm", "configuration", "state"]))
            reused = [a for a in arms if _fwd_comps_of(a) is None
                      and read_status(paths, a).get("state") == "evaluated"]
            if reused:
                say("Reused from the ablation (identical configuration, already evaluated): %s"
                    % ", ".join(reused))
        else:
            say(ascii_table([[a, arm_spec(a)["change"], read_status(paths, a).get("state")]
                             for a in arms], ["arm", "change versus 'ours'", "state"]))
        todo_arms = [a for a in arms if read_status(paths, a).get("state") != "evaluated"]
        n_par = 89.5e6 * (sum(S["ch"]) / float(sum(CH))) ** 2          # about 89.4 M for CH
        per_arm = n_par * (16 if S["keep_last"] else 4) / 1e9 + 0.05    # final.pt (+ last.pt)
        if S["keep_milestones"] and S["epochs_rule"] != "pending_budget":
            per_arm += n_par * 4 * len(milestone_epochs(S)) / 1e9        # milestone weights
        need = 0.5 + per_arm * len(todo_arms)
        free = _free_gb(work)
        say("Free disk in the work folder: %.1f GB (needs about %.0f GB more)" % (free, need))
        if free < min(3.0, need):
            say("ERROR: not enough free disk space to continue (%.1f GB). Free some space and run "
                "again." % free)
            return 3
        if free < need:
            say("WARNING: the disk may become full before the end; the study then stops with a "
                "message and resumes after space is freed.")

        # ---- preflight ----
        say("\n[preflight] building every arm, probing its GPU memory mode, a few real training "
            "steps each ...")
        rc = run_child(script, ["--preflight", "--work-root", work], [], lock_path=paths.lock)
        rt = read_json(paths.preflight, {}) or {}
        if rc not in (0, 1) or not rt.get("arms"):
            say("ERROR: preflight failed (exit code %s); see the messages above." % rc)
            return 2
        ok_arms = [a for a in arms if rt["arms"].get(a, {}).get("ok")]
        bad_arms = [a for a in arms if a not in ok_arms]
        if bad_arms:
            say("WARNING: arms that failed the preflight are skipped: %s" % ", ".join(bad_arms))
        n_train = len(load_split(S)["train"])
        if S.get("epochs_rule") == "pending_budget" and ok_arms:
            per_epoch = float(np.mean([rt["arms"][a]["iter_s"] for a in ok_arms])) * 1.08 * n_train
            ev = rt.get("eval_s_per_patient", 30.0) * (expected["val"] + expected["test"])
            avail_s = S["time_budget_h"] * 3600.0 * 0.95 - ev * len(ok_arms)
            ep = int(avail_s // max(1e-6, len(ok_arms) * per_epoch))
            cap = int(args.epochs or EPOCHS_PER_ARM)
            S["epochs"] = int(min(cap, max(min(MIN_EPOCHS, cap), ep)))
            S["epochs_rule"] = "time_budget"
            write_json(paths.settings, S)
            say("Time budget %.1f h: %d epochs per arm (about %.1f min per epoch on this GPU). "
                "This number is now fixed for this run folder." % (S["time_budget_h"], S["epochs"],
                                                                   per_epoch / 60.0))
        eta = 0.0
        for a in ok_arms:
            st = read_status(paths, a)
            if st.get("state") == "evaluated":
                continue
            done_ep = int(st.get("epoch") or 0) if st.get("state") == "training" else 0
            it = rt["arms"][a].get("iter_s") or 0.0
            eta += it * 1.08 * n_train * max(0, S["epochs"] - done_ep)
            eta += rt.get("eval_s_per_patient", 30.0) * (expected["val"] + expected["test"])
            eta += rt.get("eval_s_per_patient", 30.0) * expected["val"] * len(
                [e for e in milestone_epochs(S) if e > done_ep])
        say("Estimated time for all remaining arms: %s (%.1f days). The estimate is refined "
            "after the first epochs of each arm." % (hours(eta), eta / 86400.0))

        # ---- optional: evaluate our 1000-epoch checkpoint with this evaluation code ----
        if S.get("reference_ckpt") and read_status(paths, EVAL_ONLY_ARM).get("state") != "evaluated":
            ref_ck = resolve_reference_ckpt(S["reference_ckpt"], paths) or S["reference_ckpt"]
            if os.path.exists(ref_ck):
                say("\n[%s] evaluating REFERENCE_CKPT with the ablation evaluation code" % EVAL_ONLY_ARM)
                rc = run_child(script, ["--worker", EVAL_ONLY_ARM, "--work-root", work,
                                        "--eval-ckpt", os.path.abspath(ref_ck)],
                               [os.path.join(paths.logs, EVAL_ONLY_ARM + ".txt")],
                               lock_path=paths.lock)
                if rc == 0:
                    write_status(paths, EVAL_ONLY_ARM, state="evaluated")
            else:
                say("WARNING: REFERENCE_CKPT %s not found; skipped." % ref_ck)

        # ---- arms ----
        all_for_summary = list(arms) + ([EVAL_ONLY_ARM] if S.get("reference_ckpt") else [])
        for arm in ok_arms:
            st = read_status(paths, arm)
            if st.get("state") == "evaluated":
                say("\n[%s] already evaluated - skipped." % arm)
                continue
            if st.get("state") == "failed" and int(st.get("attempts", 0)) >= MAX_ATTEMPTS:
                say("\n[%s] failed %d times before - skipped (delete %s to retry)."
                    % (arm, st.get("attempts"), paths.arm(arm)))
                continue
            attempts = int(st.get("attempts", 0)) if st.get("state") == "failed" else 0
            res_retries = 0
            while True:
                if _free_gb(work) < min(2.5, 2 * per_arm + 0.2):
                    say("ERROR: the disk is (almost) full (%.1f GB free). Free some space and run "
                        "again - the study resumes where it stopped." % _free_gb(work))
                    return 3
                rc = run_child(script, ["--worker", arm, "--work-root", work],
                               [os.path.join(paths.logs, arm + ".txt")], lock_path=paths.lock)
                if rc in (EXIT_OK, EXIT_DIVERGED):
                    write_status(paths, arm, attempts=attempts + 1)
                    break
                if rc == EXIT_DISK:
                    say("ERROR: the disk is full (%.1f GB free). Free some space and run again - "
                        "the study resumes where it stopped." % _free_gb(work))
                    return 3
                st = read_status(paths, arm)
                resource = None
                if rc == EXIT_OOM:
                    if st.get("oom_exhausted"):
                        say("[%s] out of GPU memory even with the lowest-memory settings - this "
                            "arm cannot run on this GPU." % arm)
                    elif st.get("state") in ("trained", "evaluated"):
                        resource = "out of GPU memory during evaluation -> sums kept in system RAM"
                    else:
                        resource = "out of GPU memory -> GPU memory mode '%s'" % st.get(
                            "mem_level_min", "?")
                elif rc == EXIT_RAM or (os.name != "nt" and rc in (-9, 137)):
                    w = st.get("workers")
                    if w is None or int(w) > 0:
                        cap = int(w) // 2 if w is not None else 0
                        write_status(paths, arm, workers_cap=cap)
                        resource = "%s -> %d DataLoader workers" % (
                            "out of system RAM" if rc == EXIT_RAM else
                            "stopped by the operating system (most likely out of RAM)", cap)
                    else:
                        say("[%s] out of system RAM even without DataLoader worker processes. "
                            "Close other programs (browser, other notebooks)." % arm)
                if resource and res_retries < MAX_RESOURCE_RETRIES:
                    res_retries += 1
                    say("[%s] %s; restarting (resumes from the last saved epoch; automatic "
                        "restart %d/%d)." % (arm, resource, res_retries, MAX_RESOURCE_RETRIES))
                    time.sleep(5)
                    continue
                attempts += 1
                if rc == EXIT_DATA or (rc == EXIT_OOM and st.get("oom_exhausted")):
                    if rc == EXIT_DATA:
                        say("[%s] stopped because of a configuration or data error (see above)."
                            % arm)
                    write_status(paths, arm, state="failed", attempts=MAX_ATTEMPTS)
                    break
                say("[%s] exited with code %s (attempt %d/%d); resuming from the last saved "
                    "epoch." % (arm, rc, attempts, MAX_ATTEMPTS))
                if attempts >= MAX_ATTEMPTS:
                    write_status(paths, arm, state="failed", attempts=attempts)
                    say("[%s] giving up after %d attempts; continuing with the next arm." % (
                        arm, attempts))
                    break
                time.sleep(5)
            say("\n[summary after %s]" % arm)
            safe_aggregate(paths, all_for_summary, S, expected)

        # ---- final ----
        say("\n" + "#" * 100)
        say("# FINAL RESULTS%s   (%s, total wall time %s)" % (
            " OF THE QUICK TEST (not study results)" if quick else "", now(),
            hours(time.time() - t_start)))
        say("#" * 100)
        safe_aggregate(paths, all_for_summary, S, expected)
        p2 = os.path.join(paths.results, "summary_mean15.csv")
        if os.path.exists(p2) and EVAL_ONLY_ARM in all_for_summary:
            s = pd.read_csv(p2)
            s = s[(s["arm"] == EVAL_ONLY_ARM) & (s["split"] == "test")]
            if len(s):
                say("Evaluation check, our 1000-epoch model (test Mean-15 Dice): %s  "
                    "(mmtseg_eval_v3: 87.58 / 79.10 / 57.92)" % " / ".join(
                        "%.2f" % s[s["region"] == r]["dice_mean15"].iloc[0] for r in REGIONS))
        n_val = expected["val"]
        for a in arms:
            if milestone_epochs(S):
                milestone_report(paths, a, S, n_val)
        if long_run or S["epochs"] >= 1000:
            print_paper_comparison(paths, all_for_summary)
        states = []
        for a in arms:
            st = read_status(paths, a)
            pf = rt["arms"].get(a, {})
            states.append([a, st.get("state"), st.get("epoch"), f1(st.get("train_hours"), 1),
                           st.get("mem_level", pf.get("mem_level", "-")),
                           f1(pf.get("peak_train_gb"), 1), st.get("workers", "-"),
                           "RAM" if st.get("eval_acc_cpu") else "GPU"])
        say(ascii_table(states, ["arm", "state", "epoch", "train h", "GPU memory mode",
                                 "peak GB", "workers", "eval sums"]))
        if quick:
            _quick_test_report(paths, arms, rt, expected)
            freed = 0
            for a in arms:
                for fn in ("final.pt", "last.pt"):
                    fp = os.path.join(paths.arm(a), fn)
                    if os.path.exists(fp):
                        freed += os.path.getsize(fp)
                        os.remove(fp)
            if freed:
                say("(the quick test's model checkpoints were deleted: %.1f GB freed)" % (freed / 1e9))
        say("\nOutput files (%s):" % paths.results)
        for f in sorted(os.listdir(paths.results)):
            say("  %-36s %8.1f kB" % (f, os.path.getsize(os.path.join(paths.results, f)) / 1024.0))
        say("Per-arm folders (weights final.pt, history.csv, eval_*.csv): %s" % paths.runs)
        say("Full log: %s" % log_main)
        return 0
    finally:
        keep_awake(False)
        _release_lock(paths)
        sys.stdout = old_out
        tee.close()


def _quick_test_report(paths, arms, rt, expected):
    ok = [a for a in arms if read_status(paths, a).get("state") == "evaluated"]
    files = all(os.path.exists(os.path.join(paths.results, f)) for f in
                ("ablation_main_table_test.csv", "summary_mean15.csv", "per_patient_metrics.csv"))
    say("")
    say("QUICK TEST: %d of %d arms trained and evaluated; result tables %s."
        % (len(ok), len(arms), "written" if files else "MISSING"))
    full = 0.0
    for a in arms:
        it = (rt.get("arms", {}).get(a) or {}).get("iter_s")
        if it:
            full += it * 1.08 * EXPECTED_SPLIT["train"] * EPOCHS_PER_ARM
            full += rt.get("eval_s_per_patient", 30.0) * (EXPECTED_SPLIT["val"] +
                                                          EXPECTED_SPLIT["test"])
    if len(ok) == len(arms) and files:
        say("=> The whole pipeline works on this PC. The full study (%d epochs per arm, all %d "
            "arms) would take about %.1f days on this GPU (%s); a 16 GB GPU usually trains "
            "without recomputation and is faster." % (EPOCHS_PER_ARM, len(arms),
                                                      full / 86400.0, rt.get("gpu", "?")))
        say("   Before sending the notebook: set QUICK_TEST = False (Run All then runs the full "
            "study).")
    else:
        bad = [a for a in arms if a not in ok]
        say("=> NOT all arms finished (%s). Please send %s and %s." % (
            ", ".join(bad), os.path.join(paths.logs, "run_log.txt"), paths.preflight))


# =============================================================================
# 16. SELF-TEST ON SYNTHETIC DATA (installation check; CPU, a few minutes)
# =============================================================================
def make_synthetic_dataset(root, n=(12, 4, 4), shape=(48, 48, 40), seed=0):
    rng = np.random.default_rng(seed)
    cases = os.path.join(root, "cases")
    os.makedirs(cases, exist_ok=True)
    ids = {"train": [], "val": [], "test": []}
    H, W, D = shape
    zz, yy, xx = np.ogrid[:H, :W, :D]
    k = 0
    for split, cnt in zip(("train", "val", "test"), n):
        for _ in range(cnt):
            pid = "Synth_%03d" % k
            k += 1
            c = rng.uniform([14, 14, 12], [H - 14, W - 14, D - 12])
            r = rng.uniform(5, 9, size=3)
            e = ((zz - c[0]) / r[0]) ** 2 + ((yy - c[1]) / r[1]) ** 2 + ((xx - c[2]) / r[2]) ** 2
            seg = np.zeros(shape, np.int64)
            seg[e <= 1.0] = 2
            seg[e <= 0.45] = 1
            if rng.random() < 0.75:
                seg[(e <= 0.45) & (e >= 0.2)] = 4
            brain = (((zz - H / 2) / (H / 2.2)) ** 2 + ((yy - W / 2) / (W / 2.2)) ** 2
                     + ((xx - D / 2) / (D / 2.2)) ** 2) <= 1
            x = rng.normal(0, 1, (4,) + shape).astype(np.float32) * 0.3
            for m, gain in enumerate(((2.0, 1.0, 0.5), (0.3, 2.5, 3.0), (0.2, -0.5, -0.4),
                                      (1.8, 0.8, 0.4))):
                x[m] += gain[0] * (seg == 2) + gain[1] * (seg == 4) + gain[2] * (seg == 1)
            x *= brain[None]
            np.savez_compressed(os.path.join(cases, pid + ".npz"), x=x, seg=seg)
            ids[split].append(pid)
    with open(os.path.join(root, "split_lists.json"), "w") as f:
        json.dump(ids, f)
    return root


def selftest(args):
    work = os.path.abspath(args.work_root or os.path.join(os.getcwd(), "mmtseg_ablation_selftest"))
    data = os.path.join(work, "data", "synthetic")
    if not os.path.exists(os.path.join(data, "split_lists.json")):
        make_synthetic_dataset(data)
    a = argparse.Namespace(**vars(args))
    a.work_root = work
    a.data_dir = data
    a.epochs = args.epochs or 2
    a.crop = 32
    a.ch = (4, 8, 16, 32, 32)
    a.val_every = args.val_every or 1
    a.cpu = not torch.cuda.is_available() or args.cpu
    a.n_boot = 200
    a.no_download = True
    if not args.arms and getattr(args, "study", "ablation") != "forward":
        a.arms = ",".join(list(ARMS) + ["cmf_paper_text", "mfd_w01"])
    return orchestrate(a)


# =============================================================================
# 17. ENTRY POINT
# =============================================================================
def build_parser():
    ap = argparse.ArgumentParser(description=SCRIPT_VERSION)
    ap.add_argument("--work-root", default=None, help="output folder (default ./%s)" % WORK_ROOT_NAME)
    ap.add_argument("--data-dir", default=None, help="folder containing split_lists.json")
    ap.add_argument("--arms", default=None, help="comma-separated arms (default: ARMS)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--time-budget", type=float, default=None, help="hours (see TIME_BUDGET_HOURS)")
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--val-full-every", type=int, default=None,
                    help="full validation (sliding window, 15 subsets, Dice and bAHD) every N "
                         "epochs during training (default VAL_FULL_EVERY)")
    ap.add_argument("--long-run", action="store_true",
                    help="LONG_RUN preset: the modified MMTSeg without L_MFD for 1000 epochs, full "
                         "validation every 100 epochs, folder %s" % LONG_RUN["work_root_name"])
    ap.add_argument("--study", default="ablation", choices=["ablation", "forward"],
                    help="ablation = remove each modification from ours (default); forward = "
                         "start from the published MMTSeg and add them (v1.3, results_forward/)")
    ap.add_argument("--forward-design", default=None, choices=["cumulative", "add_one", "both"],
                    help="forward study design (default FORWARD_DESIGN)")
    ap.add_argument("--forward-order", default=None,
                    help="order of the cumulative steps, e.g. ufe,cmf,skips,loss,mfd,clip "
                         "(default FORWARD_ORDER)")
    ap.add_argument("--allow-concurrent", action="store_true",
                    help="start even if another run of this script is active (second GPU)")
    ap.add_argument("--num-workers", default=None)
    ap.add_argument("--mem-mode", default=None, choices=["auto"] + list(ALL_MEM_LEVELS) + ["cycle"],
                    help="GPU memory mode (default GPU_MEMORY_MODE)")
    ap.add_argument("--mamba", default=None, choices=["auto", "official", "torch"])
    ap.add_argument("--reference-ckpt", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--quick-test", action="store_true",
                    help="functional test on this PC: real data, every arm, 2 epochs on 6 "
                         "patients, evaluation on 3 + 3 patients (folder %s_quicktest)"
                         % WORK_ROOT_NAME)
    ap.add_argument("--selftest", action="store_true", help="synthetic data, tiny model")
    ap.add_argument("--cpu", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--crop", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--ch", type=int, nargs=5, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--max-train", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--max-eval", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--script", default=None, help=argparse.SUPPRESS)
    # internal (child processes)
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--preflight", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--eval-ckpt", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    if args.worker or args.preflight:
        paths = Paths(args.work_root)
        S = read_json(paths.settings)
        if S is None:
            say("ERROR: settings.json missing in %s" % args.work_root)
            return EXIT_DATA
        try:
            if args.preflight:
                return preflight_main(S, paths)
            rt = read_json(paths.preflight, {}) or {}
            return worker_main(args.worker, S, paths, rt, eval_ckpt=args.eval_ckpt)
        except SystemExit as e:
            return int(e.code) if isinstance(e.code, int) else EXIT_DATA
        except KeyboardInterrupt:
            return EXIT_INTERRUPT
        except BaseException as e:
            say(traceback.format_exc())
            if is_oom(e):
                if args.worker:
                    _note_oom(paths, args.worker)
                say("-> out of GPU memory; the run continues with lower-memory settings.")
                return EXIT_OOM
            if is_ram_error(e):
                say("-> out of system RAM (or shared memory); the run continues with fewer "
                    "data-loading processes.")
                return EXIT_RAM
            if is_disk_full(e):
                say("-> the disk is full.")
                return EXIT_DISK
            return 1
    try:
        if args.selftest:
            return selftest(args)
        return orchestrate(args)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1


if __name__ == "__main__":
    sys.exit(main())
