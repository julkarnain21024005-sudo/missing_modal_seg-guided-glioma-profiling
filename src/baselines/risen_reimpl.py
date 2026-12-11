"""
═══════════════════════════════════════════════════════════════════════════════
RISEN — faithful re-implementation on EGD + UTSW (same cohort, lock and subsets
as our model and the GMMAS re-implementation)
═══════════════════════════════════════════════════════════════════════════════
Liang F, Yan J, Lai S, et al. Robust deep learning for incomplete MRI sequences in
glioma grading and IDH mutation status prediction: a large-scale multicenter study.
Eur Radiol 2026. doi:10.1007/s00330-026-12622-4. Authors' code: RISCN.py (TensorFlow
2.1), github.com/xinzhen-lab/Glioma-Prediction-on-Missing-MRI-Sequences.

INPUT  risen_features.py output: 109 PyRadiomics features per sequence (authors' set and
       order) from the manual whole-tumour VOI, plus cohort.csv (site, lock, labels).

THE MODEL — a line-by-line PyTorch port of RISCN.py (section A-D), as the code EXECUTES:
  per-sequence encoder 109→80→BN→40→BN→10 → sequence-specific (4) and sequence-neutral
  (6) Gaussian codes (softplus log-variance, sampled in training AND at test time);
  per-sequence decoder (4+6)→BN→40→BN→80→109 tanh; fused code = specific codes of the
  fusion sequences + mean neutral code → Dense(1, sigmoid). Loss 0.01·RMSE(own and
  fused reconstruction, present rows) + 1e-5·KL + 1e-3·(neutral/specific code distance)
  + 1e-3·BCE. Full batch, Adam 0.01 halved every 40 epochs, 100 epochs, early stop on
  validation loss (patience 10), BN in inference mode (never updated — as Keras runs it
  without `training`), per-sequence SMOTE, missing features zero-filled, missing rows of
  the training/validation inputs replaced every epoch by the mean of the two
  reconstructions, test inputs zero-filled (one forward pass). 70/30 split of the
  training set (stratified, seed 42) for early stopping; StandardScaler per sequence.

PROTOCOLS (--stages)
  select     Stage 1 of the paper: every sequence combination with complete data
             (paper: T1WI + CE-T1WI + T2-FLAIR optimal). Ranked by internal-validation AUC.
  scenarios  Stage 2: the six simulated scenarios on the paper's combination (three single
             and three dual missing) at 10/20/30 % — training, validation and lock share
             the scenario and rate, as in the authors' code — plus CE-T1WI missing with
             all four sequences. Mean ± SD over seeds, ΔAUC vs complete, DeLong p.
  grid       OUR protocol, for the head-to-head table: the lock at each of the 15 sequence
             subsets with EVERY lock patient having that subset. For a subset S, the
             fusion sequences outside S are the missing pattern; RISEN is trained with that
             pattern at --grid-rate (default 30 %, the paper's maximum) and tested with it
             in 100 % of patients. Fusion sets: paper (T1WI+CE-T1WI+T2-FLAIR; T2 unused)
             and all4. Subsets without any fusion sequence are flagged (no input).
WHAT IS OURS, NOT THE AUTHORS'
  • per-task models for IDH, 1p/19q and grade on our dev pool / lock (the paper had
    separate grading and IDH cohorts; it did not model 1p/19q)
  • a generalised missingness generator (the released code hard-codes T1WI, or
    T1WI+CE-T1WI; the paper edits it per scenario)
  • seeds: each run is seeded (missingness, SMOTE, initialisation, sampling noise); the
    authors' code is unseeded — the paper reports mean ± SD over repeats
  • thresholded metrics use a Youden threshold from the internal-validation predictions;
    the authors' evalution_metric() picks the threshold on the evaluated set itself
    (optimistic ACC/SEN/SPE). AUC is unaffected.
  • --bn-mode batch, --test-sampling mean, --no-impute, --no-smote: sensitivity only

    python risen_reimpl.py --features /kaggle/working/risen_features --out /kaggle/working/risen \
        --ours-csv /kaggle/input/datasets/siamjsiam/ours-pooled/pooled_locked_all_subsets.csv
    python risen_reimpl.py --stages grid --seeds 5            # head-to-head table only
    python risen_reimpl.py --selftest                         # synthetic features, CPU, ~2 min
  Resumable: every training is appended to runs.jsonl and skipped on the next call.

OUTPUT (--out)
  runs.jsonl                  one line per training (predictions for every test condition)
  select_combinations.csv     stage 1        scenarios.csv   stage 2
  risen_lock_all_subsets.csv  per task × subset × set (lock, lock_EGD, lock_UTSW): AUC mean
                              ± SD over seeds, AUC of the seed-averaged probability [95% CI],
                              thresholded metrics
  risen_summary.csv           ALL4, drop-one mean, Mean15, with / without T1ce, worst subset
  risen_probs_lock.csv        per patient × subset probabilities (seed mean + each seed)
  risen_vs_others.csv         side by side with our deep arm (--ours-csv) and GMMAS (--gmmas-csv)
═══════════════════════════════════════════════════════════════════════════════
"""
import argparse
import copy
import itertools
import json
import math
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")


# ═════════════════════════════════════════════════════════════════════════════
# A-D. RISEN (port of RISCN.py)
# ═════════════════════════════════════════════════════════════════════════════
SEQS = ["T1WI", "CE-T1WI", "T2WI", "T2-FLAIR"]
PAPER_FUSION = [0, 1, 3]
PARAMS = (0.01, 0.00001, 0.001, 0.001)        # reconstruction, KL, com/spe, classification
LATENT_DIM, PRIVATE_DIM, SHARED_DIM = 10, 4, 6
EPOCHS, LR0, DECAY_STEPS, DECAY_RATE = 100, 0.01, 40, 0.5
PATIENCE, VAL_RATIO, SPLIT_SEED = 10, 0.3, 42
KERAS_EPS = 1e-7


# ═════════════════════════════════════════════════════════════════════════════
# layers
# ═════════════════════════════════════════════════════════════════════════════
def dense(i, o):
    lin = nn.Linear(i, o)
    nn.init.xavier_uniform_(lin.weight)            # Keras glorot_uniform (symmetric in fan)
    nn.init.zeros_(lin.bias)
    return lin


class KerasBN(nn.Module):
    """Keras BatchNormalization. mode='inference' (default) = what the authors' code
    executes: moving statistics (0, 1) are used and never updated. mode='batch' is a
    sensitivity option: batch statistics while training, Keras momentum 0.99."""

    def __init__(self, n, eps=1e-3, mode="inference"):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(n))
        self.beta = nn.Parameter(torch.zeros(n))
        self.register_buffer("moving_mean", torch.zeros(n))
        self.register_buffer("moving_var", torch.ones(n))
        self.eps, self.mode, self.momentum = eps, mode, 0.99

    def forward(self, x):
        if self.mode == "batch" and self.training:
            m, v = x.mean(0), x.var(0, unbiased=False)
            with torch.no_grad():
                self.moving_mean.mul_(self.momentum).add_((1 - self.momentum) * m)
                self.moving_var.mul_(self.momentum).add_((1 - self.momentum) * v)
        else:
            m, v = self.moving_mean, self.moving_var
        return self.gamma * (x - m) / torch.sqrt(v + self.eps) + self.beta


class Encoder(nn.Module):
    def __init__(self, d, bn_mode="inference"):
        super().__init__()
        self.l1, self.bn1 = dense(d, 80), KerasBN(80, mode=bn_mode)
        self.l2, self.bn2 = dense(80, 40), KerasBN(40, mode=bn_mode)
        self.l3 = dense(40, LATENT_DIM)
        self.mean_p, self.lv_p = dense(LATENT_DIM, PRIVATE_DIM), dense(LATENT_DIM, PRIVATE_DIM)
        self.mean_s, self.lv_s = dense(LATENT_DIM, SHARED_DIM), dense(LATENT_DIM, SHARED_DIM)

    def forward(self, x, sample=True, gen=None):
        h = self.bn1(F.relu(self.l1(x)))
        h = self.bn2(F.relu(self.l2(h)))
        h = F.relu(self.l3(h))
        mp, lvp = self.mean_p(h), F.softplus(self.lv_p(h))
        ms, lvs = self.mean_s(h), F.softplus(self.lv_s(h))
        if sample:
            zp = mp + torch.exp(0.5 * lvp) * torch.randn(mp.shape, generator=gen, device=mp.device)
            zs = ms + torch.exp(0.5 * lvs) * torch.randn(ms.shape, generator=gen, device=ms.device)
        else:
            zp, zs = mp, ms
        return {"mp": mp, "lvp": lvp, "zp": zp, "ms": ms, "lvs": lvs, "zs": zs}


class Decoder(nn.Module):
    def __init__(self, d, bn_mode="inference"):
        super().__init__()
        self.bn0 = KerasBN(PRIVATE_DIM + SHARED_DIM, mode=bn_mode)
        self.l1, self.bn1 = dense(PRIVATE_DIM + SHARED_DIM, 40), KerasBN(40, mode=bn_mode)
        self.l2, self.l3 = dense(40, 80), dense(80, d)

    def forward(self, zp, zs):
        h = self.bn0(torch.cat([zp, zs], 1))
        h = self.bn1(F.relu(self.l1(h)))
        h = F.relu(self.l2(h))
        return torch.tanh(self.l3(h))


class RISEN(nn.Module):
    """Completion_model.MMDR_model. Encoders/decoders exist for all four sequences
    (as in the authors' graph); only the fusion sequences enter loss and prediction."""

    def __init__(self, d, fusion, bn_mode="inference"):
        super().__init__()
        self.fusion = list(fusion)
        self.enc = nn.ModuleList([Encoder(d, bn_mode) for _ in range(4)])
        self.dec = nn.ModuleList([Decoder(d, bn_mode) for _ in range(4)])
        self.cls = dense(len(self.fusion) * PRIVATE_DIM + SHARED_DIM, 1)

    def forward(self, X, sample=True, gen=None):
        """X: list of 4 tensors (N, d) in the order T1WI, CE-T1WI, T2WI, T2-FLAIR."""
        enc = {s: self.enc[s](X[s], sample, gen) for s in self.fusion}
        zs_f = torch.stack([enc[s]["zs"] for s in self.fusion], 0).mean(0)
        dec = {s: self.dec[s](enc[s]["zp"], enc[s]["zs"]) for s in self.fusion}
        decf = {s: self.dec[s](enc[s]["zp"], zs_f) for s in self.fusion}
        code = torch.cat([enc[s]["zp"] for s in self.fusion] + [zs_f], 1)
        p = torch.sigmoid(self.cls(code))
        return {"enc": enc, "dec": dec, "decf": decf, "code": code, "p": p}


# ═════════════════════════════════════════════════════════════════════════════
# loss, optimiser
# ═════════════════════════════════════════════════════════════════════════════
def _rmse_rows(a, b):
    """tf.reduce_mean(tf.sqrt(tf.keras.losses.mean_squared_error(a, b)))"""
    return torch.sqrt(((a - b) ** 2).mean(1)).mean()


def _kl(mu, lv):
    return -0.5 * torch.mean(1 + lv - mu ** 2 - torch.exp(lv))


def keras_bce(y, p):
    """tf.keras.losses.binary_crossentropy on probabilities (TF 2.1, eager)."""
    p = p.clamp(KERAS_EPS, 1 - KERAS_EPS)
    return -(y * torch.log(p + KERAS_EPS) + (1 - y) * torch.log(1 - p + KERAS_EPS)).mean(1)


def risen_loss(X, y, out, present, fusion, params=PARAMS):
    """X: list of 4 input tensors (current, incl. imputed rows); present: bool (N, |F|)."""
    enc, dec, decf = out["enc"], out["dec"], out["decf"]
    rec = kl = com = spe = torch.zeros((), device=y.device)
    if len(fusion) > 1:
        for i, s in enumerate(fusion):
            e = enc[s]
            kl = kl + _kl(e["mp"], e["lvp"]) + _kl(e["ms"], e["lvs"])
            m = present[:, i]
            rec = rec + _rmse_rows(X[s][m], dec[s][m]) + _rmse_rows(X[s][m], decf[s][m])
            for j in range(i + 1, len(fusion)):
                t = fusion[j]
                com = com + _rmse_rows(enc[s]["zs"], enc[t]["zs"])
                spe = spe + _rmse_rows(enc[s]["zp"], enc[t]["zp"])
        cs = com / spe
    else:                                           # authors' single-sequence branch
        s = fusion[0]
        kl = _kl(enc[s]["mp"], enc[s]["lvp"]) + _kl(enc[s]["ms"], enc[s]["lvs"])
        rec = _rmse_rows(X[s], dec[s])
        cs = com / (spe + 1e-10)
    cls = keras_bce(y, out["p"]).mean()
    total = params[0] * rec + params[1] * kl + params[2] * cs + params[3] * cls
    return {"total": total, "rec": rec, "kl": kl, "com_spec": cs, "cls": cls}


class KerasAdam:
    """tf.keras Adam update (beta 0.9/0.999, eps 1e-7, eps outside the bias correction).
    Parameters without a gradient are skipped, as TF does for None gradients."""

    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=KERAS_EPS):
        self.params = [p for p in params]
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        a = self.lr * math.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.add_((g - m) * (1 - self.b1))
            v.add_((g * g - v) * (1 - self.b2))
            p.sub_(a * m / (torch.sqrt(v) + self.eps))

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def state_dict(self):
        return {"t": self.t, "m": [x.clone() for x in self.m], "v": [x.clone() for x in self.v]}


# ═════════════════════════════════════════════════════════════════════════════
# data helpers (authors' functions)
# ═════════════════════════════════════════════════════════════════════════════
def standardize(X_train, X_test):
    """sklearn StandardScaler fitted on the training rows (zero-variance → scale 1)."""
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X_train - mu) / sd, (X_test - mu) / sd


def generate_missing(N, M, rate, cols, rng):
    """Generate_missing_data generalised to any pattern: int(N·rate) patients, chosen
    without replacement, lose every column in `cols` (positions within fusion_idx)."""
    miss = np.ones((N, M))
    n = int(N * rate)
    if n and len(cols):
        idx = rng.choice(N, n, replace=False)
        miss[np.ix_(idx, list(cols))] = 0
    return miss


def apply_missing(X4, fusion, miss):
    """preprocess_data: zero the rows of absent fusion sequences."""
    out = [x.copy() for x in X4]
    for j, s in enumerate(fusion):
        out[s] = out[s] * miss[:, j:j + 1]
    return out


def smote_resample(X, y, seed, k=5):
    """imblearn SMOTE(k_neighbors=5) — imblearn if installed, else the same algorithm."""
    try:
        from imblearn.over_sampling import SMOTE
        Xr, yr = SMOTE(random_state=seed, k_neighbors=k).fit_resample(X, y)
        return np.asarray(Xr, dtype=np.float64), np.asarray(yr)
    except ImportError:
        pass
    from sklearn.neighbors import NearestNeighbors
    rs = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    Xs, ys = [X], [y]
    for c, n in zip(classes, counts):
        need = counts.max() - n
        if need <= 0:
            continue
        Xc = X[y == c]
        nn_ = NearestNeighbors(n_neighbors=min(k + 1, len(Xc))).fit(Xc)
        nns = nn_.kneighbors(Xc, return_distance=False)[:, 1:]
        si = rs.randint(low=0, high=nns.size, size=need)
        steps = rs.uniform(size=need)[:, None]
        rows, cols = si // nns.shape[1], si % nns.shape[1]
        Xs.append(Xc[rows] + steps * (Xc[nns[rows, cols]] - Xc[rows]))
        ys.append(np.full(need, c, dtype=y.dtype))
    return np.vstack(Xs), np.concatenate(ys)


def stratified_split(y, ratio=VAL_RATIO, seed=SPLIT_SEED):
    """train_test_split(..., test_size=0.3, random_state=42, stratify=y) on row indices
    (identical to the authors' per-sequence calls, which share y and the seed)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=ratio, random_state=seed, stratify=y)
    return tr, va


# ═════════════════════════════════════════════════════════════════════════════
# training (the authors' __main__ loop)
# ═════════════════════════════════════════════════════════════════════════════
def _t(a, dev):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)


def train_eval(Xtr4, ytr, Xva4, yva, Xte4, miss_tr, miss_va, miss_te, fusion, seed,
               epochs=EPOCHS, patience=PATIENCE, params=PARAMS, bn_mode="inference",
               sample=True, impute=True, smote=True, device="cpu", init_state=None,
               smoted=None, return_model=False, verbose=False):
    """One RISEN run. X*4: lists of 4 standardised arrays (rows = patients). miss_*:
    (N, |F|) 0/1 presence; miss_te may be a dict {name: matrix} to score several test
    conditions with the same trained weights (the authors test one condition per run).
    Returns test/validation probabilities, history, best epoch.
    init_state / smoted: optional fixed initial weights / SMOTE output (port check)."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    d = Xtr4[0].shape[1]
    N = len(ytr)
    xtr = apply_missing(Xtr4, fusion, miss_tr)
    xva = apply_missing(Xva4, fusion, miss_va)
    tests = miss_te if isinstance(miss_te, dict) else {"test": miss_te}
    xtes = {k: apply_missing(Xte4, fusion, v) for k, v in tests.items()}
    if smoted is not None:
        inputs, y_sm = [np.array(a, dtype=np.float64) for a in smoted[0]], np.asarray(smoted[1])
    elif smote:
        inputs, y_sm = [], None
        for s in range(4):
            xr, yr = smote_resample(xtr[s], ytr, seed * 10 + s)
            inputs.append(xr)
            y_sm = yr if y_sm is None else y_sm
    else:
        inputs, y_sm = [a.copy() for a in xtr], ytr.copy()
    n_all = len(y_sm)
    present_tr = np.vstack([miss_tr, np.ones((n_all - N, len(fusion)))]) != 0
    present_va = miss_va != 0
    model = RISEN(d, fusion, bn_mode).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = KerasAdam([p for p in model.parameters()], LR0)
    Y = _t(y_sm.reshape(-1, 1), device)
    Yv = _t(np.asarray(yva).reshape(-1, 1), device)
    pv = torch.as_tensor(present_va, device=device)
    pt = torch.as_tensor(present_tr, device=device)
    hist, best, best_epoch, best_state, wait = [], float("inf"), 0, None, 0
    best_val_p = None
    for epoch in range(epochs):
        model.train()
        X = [_t(a, device) for a in inputs]
        out = model(X, sample, gen)
        L = risen_loss(X, Y, out, pt, fusion, params)
        opt.lr = LR0 * DECAY_RATE ** (epoch // DECAY_STEPS)
        opt.zero_grad()
        L["total"].backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            Xv = [_t(a, device) for a in xva]
            vo = model(Xv, sample, gen)
            LV = risen_loss(Xv, Yv, vo, pv, fusion, params)
        h = {"epoch": epoch + 1, "lr": opt.lr}
        h.update({f"train_{k}": float(v.detach()) for k, v in L.items()})
        h.update({f"val_{k}": float(v) for k, v in LV.items()})
        h["train_p"] = out["p"].detach().cpu().numpy().ravel()
        h["val_p"] = vo["p"].cpu().numpy().ravel()
        hist.append(h)
        if impute:                                   # iterative refinement of missing rows
            for j, s in enumerate(fusion):
                rows = np.where(miss_tr[:, j] == 0)[0]
                if len(rows):
                    rec = ((out["dec"][s] + out["decf"][s]) / 2).detach().cpu().numpy()
                    inputs[s][rows] = rec[rows]
                rv = np.where(miss_va[:, j] == 0)[0]
                if len(rv):
                    recv = ((vo["dec"][s] + vo["decf"][s]) / 2).cpu().numpy()
                    xva[s][rv] = recv[rv]
        if verbose:
            print(f"    epoch {epoch + 1:>3} train {h['train_total']:.5f} val {h['val_total']:.5f}")
        if h["val_total"] < best:
            best, best_epoch, wait = h["val_total"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            best_val_p = h["val_p"]
        else:
            wait += 1
        if wait >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    p_tests = {}
    with torch.no_grad():
        for k, xte in xtes.items():                  # one forward pass per test condition
            p_tests[k] = model([_t(a, device) for a in xte], sample, gen)["p"].cpu().numpy().ravel()
    res = {"p_test": p_tests if isinstance(miss_te, dict) else p_tests["test"], "p_val": best_val_p,
           "best_epoch": best_epoch + 1, "n_epochs": len(hist), "history": hist,
           "train_p_best": hist[best_epoch]["train_p"], "y_sm": y_sm}
    if return_model:
        res["model"] = model
    return res


# ═════════════════════════════════════════════════════════════════════════════
# E. DATA
# ═════════════════════════════════════════════════════════════════════════════
OUR_KEYS = ["".join("1" if i in c else "0" for i in range(4))
            for r in range(1, 5) for c in itertools.combinations(range(4), r)]
OUR_SHORT = ["F", "Tc", "T1", "T2"]                 # our combo key order: FLAIR, T1ce, T1, T2
OUR_TO_RISEN = {0: 3, 1: 1, 2: 0, 3: 2}             # → RISEN index (T1WI 0, CE-T1WI 1, T2WI 2, T2-FLAIR 3)
MODS_LABEL = {k: ("ALL4" if k == "1111" else "+".join(OUR_SHORT[i] for i in range(4) if k[i] == "1"))
              for k in OUR_KEYS}
DROP_ONE = ["1110", "1101", "1011", "0111"]
FUSIONS = {"paper": [0, 1, 3], "all4": [0, 1, 2, 3]}
SHORT_R = ["T1", "Tc", "T2", "F"]                    # RISEN index → short name
TASKS = ("idh", "codel", "grade")


def fusion_name(f):
    return "+".join(SHORT_R[s] for s in f)


def load_data(d):
    coh = pd.read_csv(os.path.join(d, "cohort.csv"), dtype={"pid": str})
    mats = {}
    for s in SEQS:
        p = os.path.join(d, f"features_{s}.csv")
        if not os.path.exists(p):
            raise SystemExit(f"  STOP: {p} missing — run risen_features.py first")
        mats[s] = pd.read_csv(p, dtype={"pid": str}).set_index("pid")
    have = set.intersection(*(set(m.index) for m in mats.values()))
    miss = coh[~coh.pid.isin(have)]
    coh = coh[coh.pid.isin(have)].reset_index(drop=True)
    cols = list(mats[SEQS[0]].columns)
    if len(cols) != 109:
        raise SystemExit(f"  STOP: expected 109 feature columns, found {len(cols)}")
    X = [mats[s].loc[coh.pid, cols].values.astype(np.float64) for s in SEQS]
    bad = [s for s, x in zip(SEQS, X) if not np.isfinite(x).all()]
    if bad:
        for i, s in enumerate(SEQS):
            X[i] = np.where(np.isfinite(X[i]), X[i], np.nanmean(np.where(np.isfinite(X[i]), X[i], np.nan), 0))
        print(f"  [warn] non-finite feature values in {bad} → replaced by the column mean")
    for t in TASKS:
        coh[t] = pd.to_numeric(coh[t], errors="coerce").fillna(-1).astype(int) if t in coh else -1
    return coh, X, miss


# ═════════════════════════════════════════════════════════════════════════════
# F. RUNS — one training per key, several test conditions per training
# ═════════════════════════════════════════════════════════════════════════════
DATA = {}


def run_key(task, fusion, cols, rate, seed):
    return f"{task}|{'-'.join(map(str, fusion))}|{'-'.join(map(str, cols)) or 'none'}|{rate:g}|{seed}"


def run_one(spec):
    task, fusion, cols, rate, seed = spec
    torch.set_num_threads(1)
    coh, X = DATA["coh"], DATA["X"]
    y = coh[task].values
    dev = np.where((coh.lock.values == 0) & (y >= 0))[0]
    lk = np.where((coh.lock.values == 1) & (y >= 0))[0]
    Xd, Xl = [], []
    for s in range(4):
        a, b = standardize(X[s][dev], X[s][lk])          # StandardScaler on the training set
        Xd.append(a)
        Xl.append(b)
    yd = y[dev]
    itr, iva = stratified_split(yd)
    rng = np.random.default_rng(seed)
    M = len(fusion)
    miss_tr = generate_missing(len(itr), M, rate, cols, rng)
    miss_va = generate_missing(len(iva), M, rate, cols, rng)
    tests = {"none": np.ones((len(lk), M))}
    if cols:
        tests["same"] = generate_missing(len(lk), M, rate, cols, rng)    # paper: same rate
        tests["all"] = generate_missing(len(lk), M, 1.0, cols, rng)      # ours: every patient
    t0 = time.time()
    r = train_eval([x[itr] for x in Xd], yd[itr], [x[iva] for x in Xd], yd[iva], Xl,
                   miss_tr, miss_va, tests, fusion, seed, epochs=ARGS.epochs,
                   bn_mode=ARGS.bn_mode, sample=ARGS.test_sampling == "sample",
                   impute=not ARGS.no_impute, smote=not ARGS.no_smote)
    yv = yd[iva]
    out = {"key": run_key(task, fusion, cols, rate, seed), "task": task, "fusion": list(fusion),
           "cols": list(cols), "rate": rate, "seed": seed, "best_epoch": r["best_epoch"],
           "n_epochs": r["n_epochs"], "sec": round(time.time() - t0, 1),
           "train_auc": auc(r["y_sm"], r["train_p_best"]), "val_auc": auc(yv, r["p_val"]),
           "thr": youden(yv, r["p_val"]), "y_val": yv.tolist(), "p_val": r["p_val"].tolist(),
           "lock_idx": lk.tolist(), "y_lock": y[lk].tolist(),
           "p": {k: v.tolist() for k, v in r["p_test"].items()},
           "miss_same": tests["same"].min(1).tolist() if "same" in tests else None}
    return out


# ═════════════════════════════════════════════════════════════════════════════
# G. METRICS
# ═════════════════════════════════════════════════════════════════════════════
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def youden(y, p):
    from sklearn.metrics import roc_curve
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[int(np.argmax(tpr - fpr))], 0, 1))


def thr_metrics(y, p, thr):
    y, pr = np.asarray(y), (np.asarray(p) >= thr).astype(int)
    tp, tn = int(((pr == 1) & (y == 1)).sum()), int(((pr == 0) & (y == 0)).sum())
    fp, fn = int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ppv, npv = tp / max(tp + fp, 1), tn / max(tn + fn, 1)
    return {"acc": (tp + tn) / max(len(y), 1), "bacc": (sens + spec) / 2, "sens": sens,
            "spec": spec, "ppv": ppv, "npv": npv, "f1": 2 * ppv * sens / max(ppv + sens, 1e-12)}


def boot_auc(y, p, n_boot, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(auc(y[i], p[i]))
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (np.nan, np.nan)


def delong_paired(y, p1, p2):
    """DeLong test for two correlated AUCs (fast version, Sun & Xu 2014)."""
    from scipy.stats import norm
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return float("nan")
    V10, V01, A = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        X, Y = p[pos], p[neg]
        psi = (X[:, None] > Y[None, :]).astype(float) + 0.5 * (X[:, None] == Y[None, :])
        V10.append(psi.mean(1))
        V01.append(psi.mean(0))
        A.append(psi.mean())
    S10, S01 = np.cov(np.vstack(V10)), np.cov(np.vstack(V01))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    if var <= 0:
        return 1.0 if abs(A[0] - A[1]) < 1e-12 else 0.0
    z = (A[0] - A[1]) / np.sqrt(var)
    return float(2 * norm.sf(abs(z)))


# ═════════════════════════════════════════════════════════════════════════════
# H. PLAN
# ═════════════════════════════════════════════════════════════════════════════
def plan():
    tasks = [t for t in ARGS.tasks.split(",") if t in TASKS]
    stages = set(ARGS.stages.split(","))
    seeds = range(ARGS.seed0, ARGS.seed0 + ARGS.seeds)
    rates = [float(r) for r in ARGS.rates.split(",")]
    specs = set()
    combos = [list(c) for r in range(1, 5) for c in itertools.combinations(range(4), r)]
    for t in tasks:
        for s in seeds:
            if "select" in stages:
                for c in combos:
                    specs.add((t, tuple(c), (), 0.0, s))
            if "scenarios" in stages:
                F = FUSIONS["paper"]
                specs.add((t, tuple(F), (), 0.0, s))
                for k in (1, 2):
                    for cols in itertools.combinations(range(len(F)), k):
                        for r in rates:
                            specs.add((t, tuple(F), cols, r, s))
                F4 = FUSIONS["all4"]
                for r in rates:                                  # CE-T1WI missing over all four
                    specs.add((t, tuple(F4), (F4.index(1),), r, s))
            if "grid" in stages:
                for fname in ARGS.fusions.split(","):
                    F = FUSIONS[fname]
                    for key in OUR_KEYS:
                        cols = grid_cols(F, key)
                        specs.add((t, tuple(F), cols, ARGS.grid_rate if cols else 0.0, s))
    return sorted(specs, key=lambda x: (x[4], x[0], len(x[1]), x[1], x[2], x[3]))


def grid_cols(F, key):
    avail = {OUR_TO_RISEN[i] for i in range(4) if key[i] == "1"}
    return tuple(j for j, s in enumerate(F) if s not in avail)


# ═════════════════════════════════════════════════════════════════════════════
# I. TABLES
# ═════════════════════════════════════════════════════════════════════════════
def runs_df(runs):
    return {r["key"]: r for r in runs}


def table_select(R):
    rows = []
    for (task, fus), g in _group(R, lambda r: r["cols"] == [] and r["rate"] == 0.0,
                                 lambda r: (r["task"], tuple(r["fusion"]))).items():
        la = [auc(r["y_lock"], r["p"]["none"]) for r in g]
        rows.append({"task": task, "combination": fusion_name(fus), "n_seq": len(fus),
                     "seeds": len(g), "train_auc": np.mean([r["train_auc"] for r in g]),
                     "train_auc_sd": np.std([r["train_auc"] for r in g], ddof=1) if len(g) > 1 else np.nan,
                     "val_auc": np.mean([r["val_auc"] for r in g]),
                     "val_auc_sd": np.std([r["val_auc"] for r in g], ddof=1) if len(g) > 1 else np.nan,
                     "lock_auc": np.nanmean(la),
                     "lock_auc_sd": np.nanstd(la, ddof=1) if len(g) > 1 else np.nan,
                     "best_epoch": np.median([r["best_epoch"] for r in g])})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["rank_val"] = t.groupby("task").val_auc.rank(ascending=False, method="min")
    return t.sort_values(["task", "rank_val"])


def _group(R, cond, keyf):
    out = {}
    for r in R.values():
        if cond(r):
            out.setdefault(keyf(r), []).append(r)
    return out


def table_scenarios(R, coh):
    rows = []
    sites = coh.site.values
    comp = {(r["task"], tuple(r["fusion"]), r["seed"]): r for r in R.values()
            if r["cols"] == [] and r["rate"] == 0.0}
    for (task, fus, cols, rate), g in _group(R, lambda r: r["cols"] != [],
                                             lambda r: (r["task"], tuple(r["fusion"]),
                                                        tuple(r["cols"]), r["rate"])).items():
        if not ((tuple(fus) == tuple(FUSIONS["paper"]) and len(cols) <= 2) or
                (tuple(fus) == tuple(FUSIONS["all4"]) and cols == (FUSIONS["all4"].index(1),))):
            continue                                   # the paper's scenarios only
        missing = "+".join(SHORT_R[fus[c]] for c in cols)
        for mode in ("same", "all"):
            a, d, ps = [], [], []
            for r in g:
                c = comp.get((task, tuple(fus), r["seed"]))
                a.append(auc(r["y_lock"], r["p"][mode]))
                if c is not None:
                    d.append(a[-1] - auc(c["y_lock"], c["p"]["none"]))
                    ps.append(delong_paired(r["y_lock"], r["p"][mode], c["p"]["none"]))
            row = {"task": task, "fusion": fusion_name(fus), "missing": missing, "n_missing_seq": len(cols),
                   "rate": rate, "test": "paper (same rate)" if mode == "same" else "every lock patient",
                   "seeds": len(g), "lock_auc": np.nanmean(a), "lock_auc_sd": np.nanstd(a, ddof=1) if len(a) > 1 else np.nan,
                   "delta_vs_complete": np.nanmean(d) if d else np.nan,
                   "delong_p_median": np.nanmedian(ps) if ps else np.nan,
                   "frac_seeds_p<0.05": float(np.mean(np.array(ps) < 0.05)) if ps else np.nan}
            for sv in sorted(set(sites)):
                aa = []
                for r in g:
                    li = np.array(r["lock_idx"])
                    m = sites[li] == sv
                    aa.append(auc(np.array(r["y_lock"])[m], np.array(r["p"][mode])[m]))
                row[f"lock_auc_{sv}"] = np.nanmean(aa)
            rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    cp = []
    for (task, fus), g in _group(R, lambda r: r["cols"] == [] and r["rate"] == 0.0,
                                 lambda r: (r["task"], tuple(r["fusion"]))).items():
        if tuple(fus) in (tuple(FUSIONS["paper"]), tuple(FUSIONS["all4"])):
            a = [auc(r["y_lock"], r["p"]["none"]) for r in g]
            cp.append({"task": task, "fusion": fusion_name(fus), "missing": "none (complete)",
                       "n_missing_seq": 0, "rate": 0.0, "test": "complete", "seeds": len(g),
                       "lock_auc": np.nanmean(a), "lock_auc_sd": np.nanstd(a, ddof=1) if len(a) > 1 else np.nan})
    return pd.concat([pd.DataFrame(cp), t], ignore_index=True).sort_values(
        ["task", "fusion", "n_missing_seq", "missing", "rate", "test"])


def table_grid(R, coh):
    """Lock AUC at each of our 15 subsets: every lock patient has the subset."""
    rows, probs = [], []
    sites = coh.site.values
    for fname in ARGS.fusions.split(","):
        F = FUSIONS[fname]
        for task in [t for t in ARGS.tasks.split(",") if t in TASKS]:
            for key in OUR_KEYS:
                cols = grid_cols(F, key)
                rate = ARGS.grid_rate if cols else 0.0
                g = [r for r in R.values() if r["task"] == task and r["fusion"] == F
                     and tuple(r["cols"]) == cols and r["rate"] == rate]
                if not g:
                    continue
                mode = "all" if cols else "none"
                li = np.array(g[0]["lock_idx"])
                y = np.array(g[0]["y_lock"])
                P = np.array([r["p"][mode] for r in g])            # seeds × patients
                pm = P.mean(0)
                for set_name, msk in [("lock", np.ones(len(li), bool))] + [
                        (f"lock_{sv}", sites[li] == sv) for sv in sorted(set(sites[li]))]:
                    if msk.sum() < 5 or len(np.unique(y[msk])) < 2:
                        continue
                    a = [auc(y[msk], P[i][msk]) for i in range(len(g))]
                    lo, hi = boot_auc(y[msk], pm[msk], ARGS.n_boot, 0)
                    met = pd.DataFrame([thr_metrics(y[msk], P[i][msk], g[i]["thr"])
                                        for i in range(len(g))]).mean()
                    rows.append({"arm": f"risen_{fname}", "set": set_name, "task": task, "combo": key,
                                 "mods": MODS_LABEL[key], "fusion": fusion_name(F),
                                 "missing_in_fusion": "+".join(SHORT_R[F[c]] for c in cols) or "-",
                                 "no_fusion_input": len(cols) == len(F), "seeds": len(g),
                                 "n": int(msk.sum()), "n_pos": int((y[msk] == 1).sum()),
                                 "auc": float(np.nanmean(a)), "auc_sd": float(np.nanstd(a, ddof=1)) if len(a) > 1 else np.nan,
                                 "auc_min": float(np.nanmin(a)), "auc_max": float(np.nanmax(a)),
                                 "auc_seedavg": auc(y[msk], pm[msk]), "auc_seedavg_lo": lo,
                                 "auc_seedavg_hi": hi, **{k: float(v) for k, v in met.items()}})
                for j, i in enumerate(li):
                    probs.append({"pid": coh.pid.values[i], "site": sites[i], "task": task,
                                  "arm": f"risen_{fname}", "combo": key, "y": int(y[j]),
                                  "prob": float(pm[j]), **{f"prob_s{g[s]['seed']}": float(P[s][j])
                                                           for s in range(len(g))}})
    return pd.DataFrame(rows), pd.DataFrame(probs)


def summary_table(res):
    out = []
    for (arm, st, t), r in res.groupby(["arm", "set", "task"], sort=False):
        r = r.set_index("combo")
        a4 = r.loc["1111"] if "1111" in r.index else None
        wt = [k for k in r.index if k[1] == "1"]
        nt = [k for k in r.index if k[1] == "0"]
        out.append({"arm": arm, "set": st, "task": t, "n": int(r.n.max()),
                    "all4_auc": float(a4.auc) if a4 is not None else np.nan,
                    "all4_sd": float(a4.auc_sd) if a4 is not None else np.nan,
                    "drop_one_mean": float(r.loc[r.index.intersection(DROP_ONE)].auc.mean()),
                    "mean15": float(r.auc.mean()) if len(r) == 15 else np.nan,
                    "with_t1ce_mean8": float(r.loc[wt].auc.mean()) if wt else np.nan,
                    "without_t1ce_mean7": float(r.loc[nt].auc.mean()) if nt else np.nan,
                    "worst_subset": MODS_LABEL[r.auc.idxmin()], "worst_auc": float(r.auc.min()),
                    "subsets_without_any_fusion_seq": int(r.no_fusion_input.sum())})
    return pd.DataFrame(out)


def side_by_side(res):
    g = res[res.set == "lock"].pivot_table(index=["task", "combo"], columns="arm",
                                           values="auc").reset_index()
    if ARGS.ours_csv and os.path.exists(ARGS.ours_csv):
        o = pd.read_csv(ARGS.ours_csv, dtype={"combo": str})
        o["combo"] = o.combo.str.zfill(4)
        o = o[o.arm == "deep"][["task", "combo", "lock_auc"]].rename(columns={"lock_auc": "ours_deep"})
        g = g.merge(o, on=["task", "combo"], how="left")
    if ARGS.gmmas_csv and os.path.exists(ARGS.gmmas_csv):
        q = pd.read_csv(ARGS.gmmas_csv, dtype={"combo": str})
        q["combo"] = q.combo.str.zfill(4)
        q = q[(q.set == "lock") & (q.arm == ARGS.gmmas_arm)][["task", "combo", "auc"]] \
            .rename(columns={"auc": ARGS.gmmas_arm})
        g = g.merge(q, on=["task", "combo"], how="left")
    g.insert(2, "mods", g.combo.map(MODS_LABEL))
    return g


# ═════════════════════════════════════════════════════════════════════════════
# J. SELF-TEST DATA
# ═════════════════════════════════════════════════════════════════════════════
def make_selftest(d, n=200):
    """Features with known structure: grade in CE-T1WI, IDH in T2-FLAIR/T1WI, codel rare."""
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(3)
    grade = rng.integers(0, 2, n)
    idh = (rng.random(n) < np.where(grade == 1, 0.25, 0.7)).astype(int)
    codel = np.where(idh == 1, (rng.random(n) < 0.35).astype(int), 0)
    codel = np.where(rng.random(n) < 0.3, -1, codel)
    idh = np.where(rng.random(n) < 0.1, -1, idh)
    site = np.where(np.arange(n) % 2, "EGD", "UTSW")
    lock = (np.arange(n) >= n - 50).astype(int)
    pids = [f"P{i:03d}" for i in range(n)]
    pd.DataFrame({"pid": pids, "site": site, "lock": lock, "idh": idh, "codel": codel,
                  "grade": grade}).to_csv(os.path.join(d, "cohort.csv"), index=False)
    shape = rng.normal(0, 1, (n, 15)) + 0.6 * grade[:, None]
    for si, s in enumerate(SEQS):
        f = rng.normal(0, 1, (n, 109))
        f[:, 19:34] = shape
        if s == "CE-T1WI":
            f[:, :8] += 1.2 * grade[:, None]
        if s in ("T2-FLAIR", "T1WI"):
            f[:, 8:16] += 0.9 * (idh == 1)[:, None] + 0.6 * (codel == 1)[:, None]
        pd.DataFrame(f, columns=[f"f{j}" for j in range(109)]).assign(pid=pids)[
            ["pid"] + [f"f{j}" for j in range(109)]].to_csv(os.path.join(d, f"features_{s}.csv"),
                                                           index=False)


# ═════════════════════════════════════════════════════════════════════════════
# K. MAIN
# ═════════════════════════════════════════════════════════════════════════════
def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "risen_features"),
                    help="output folder of risen_features.py (features_<SEQ>.csv, cohort.csv)")
    ap.add_argument("--out", default=os.path.join(os.environ.get("BASELINES_OUT", "."), "risen"))
    ap.add_argument("--stages", default="select,scenarios,grid")
    ap.add_argument("--tasks", default="idh,codel,grade")
    ap.add_argument("--fusions", default="paper,all4",
                    help="grid fusion sets: paper = T1WI+CE-T1WI+T2-FLAIR (published model), "
                         "all4 = all four sequences")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--rates", default="0.1,0.2,0.3", help="paper's simulated missing rates")
    ap.add_argument("--grid-rate", type=float, default=0.3,
                    help="training missing rate for the 15-subset grid (paper's maximum)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--bn-mode", default="inference", choices=["inference", "batch"],
                    help="inference = as the authors' code executes (default)")
    ap.add_argument("--test-sampling", default="sample", choices=["sample", "mean"],
                    help="sample = one stochastic forward pass, as the authors' code (default)")
    ap.add_argument("--no-impute", action="store_true", help="paper's ablation (Fig. S7/S9)")
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ours-csv", default=None,
                    help="pooled_locked_all_subsets.csv of our model (deep arm)")
    ap.add_argument("--gmmas-csv", default=None, help="gmmas_lock_all_subsets.csv")
    ap.add_argument("--gmmas-arm", default="gmmas_full")
    ap.add_argument("--selftest", action="store_true")
    ARGS = ap.parse_args()
    if ARGS.selftest:
        root = "./risen_selftest"
        shutil.rmtree(root, ignore_errors=True)
        ARGS.features, ARGS.out = os.path.join(root, "features"), os.path.join(root, "out")
        ARGS.seeds, ARGS.epochs, ARGS.workers, ARGS.n_boot = 2, 25, 1, 200
        ARGS.rates = "0.1,0.3"
        make_selftest(ARGS.features)
    os.makedirs(ARGS.out, exist_ok=True)
    coh, X, miss = load_data(ARGS.features)
    DATA.update(coh=coh, X=X)
    print("=" * 110)
    print(f"  RISEN re-implementation — {len(coh)} patients with features "
          f"({(coh.site == 'EGD').sum()} EGD, {(coh.site == 'UTSW').sum()} UTSW), "
          f"lock {int(coh.lock.sum())}")
    for t in TASKS:
        y = coh[t].values
        d, l = (coh.lock == 0) & (y >= 0), (coh.lock == 1) & (y >= 0)
        print(f"    {t:<6} dev {int(d.sum()):>4} (pos {int((y[d] == 1).sum()):>3})   lock "
              f"{int(l.sum()):>4} (pos {int((y[l] == 1).sum()):>3})")
    if len(miss):
        lk = miss[miss.lock == 1]
        print(f"  [warn] {len(miss)} cohort patients have no features ({len(lk)} in the lock: "
              f"{lk.pid.tolist()[:8]}) — not scored")
    print(f"  faithful settings: epochs {ARGS.epochs}, patience {PATIENCE}, lr {LR0} ×{DECAY_RATE}/"
          f"{DECAY_STEPS}, BN {ARGS.bn_mode}, test sampling {ARGS.test_sampling}, imputation "
          f"{not ARGS.no_impute}, SMOTE {not ARGS.no_smote}; seeds {ARGS.seeds}")
    print("=" * 110)
    specs = plan()
    rp = os.path.join(ARGS.out, "runs.jsonl")
    done = {}
    if os.path.exists(rp):
        for l in open(rp):
            try:
                r = json.loads(l)
                done[r["key"]] = r
            except Exception:
                pass
    todo = [s for s in specs if run_key(*s) not in done]
    print(f"  {len(specs)} trainings planned ({len(done)} done), {len(todo)} to run, "
          f"{ARGS.workers} worker(s)")
    t0 = time.time()

    def save(r):
        with open(rp, "a") as f:
            f.write(json.dumps(r) + "\n")
        done[r["key"]] = r

    if ARGS.workers > 1 and todo:
        with ProcessPoolExecutor(ARGS.workers, mp_context=_mp_ctx()) as ex:
            for i, r in enumerate(ex.map(run_one, todo, chunksize=1)):
                save(r)
                if (i + 1) % 25 == 0 or i + 1 == len(todo):
                    el = time.time() - t0
                    print(f"    [{i + 1}/{len(todo)}] {el / 60:.1f} min, ETA "
                          f"{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min", flush=True)
    else:
        for i, s in enumerate(todo):
            save(run_one(s))
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"    [{i + 1}/{len(todo)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    R = {k: v for k, v in done.items() if k in {run_key(*s) for s in specs}}
    pd.set_option("display.width", 220)
    stages = set(ARGS.stages.split(","))
    if "select" in stages:
        ts = table_select(R)
        ts.to_csv(os.path.join(ARGS.out, "select_combinations.csv"), index=False)
        print("\n  STAGE 1 — complete-sequence combinations (paper: T1WI + CE-T1WI + T2-FLAIR "
              "optimal); mean over seeds, ranked by internal-validation AUC")
        for t, g in ts.groupby("task"):
            print(f"   {t}")
            print("    " + g.drop(columns=["task"]).round(3).head(6).to_string(index=False)
                  .replace("\n", "\n    "))
            pr = g[g.combination == fusion_name(FUSIONS["paper"])]
            if len(pr):
                print(f"    → paper's combination ranks {int(pr.rank_val.iloc[0])} of {len(g)} here")
    if "scenarios" in stages:
        sc = table_scenarios(R, coh)
        sc.to_csv(os.path.join(ARGS.out, "scenarios.csv"), index=False)
        print("\n  STAGE 2 — the paper's simulated missing-sequence scenarios on the lock "
              "(train/val/test with the same scenario and rate; mean ± SD over seeds)")
        show = sc[sc.test.isin(["complete", "paper (same rate)"])]
        cols = ["task", "fusion", "missing", "rate", "lock_auc", "lock_auc_sd", "delta_vs_complete",
                "delong_p_median"]
        print("    " + show[[c for c in cols if c in show]].round(3).to_string(index=False)
              .replace("\n", "\n    "))
    if "grid" in stages:
        res, probs = table_grid(R, coh)
        res.to_csv(os.path.join(ARGS.out, "risen_lock_all_subsets.csv"), index=False)
        probs.to_csv(os.path.join(ARGS.out, "risen_probs_lock.csv"), index=False)
        summ = summary_table(res)
        summ.to_csv(os.path.join(ARGS.out, "risen_summary.csv"), index=False)
        print(f"\n  OUR PROTOCOL — lock AUC at each sequence subset (every lock patient has the "
              f"subset; RISEN trained with the matching missing pattern at {ARGS.grid_rate:.0%}; "
              f"mean over {ARGS.seeds} seeds)")
        piv = res[res.set == "lock"].pivot_table(index=["task", "combo"], columns="arm", values="auc")
        piv.index = [f"{t:<6}{MODS_LABEL[c]:<10}" for t, c in piv.index]
        print("    " + piv.round(3).to_string().replace("\n", "\n    "))
        print("\n  SUMMARY — ALL4, drop-one mean, Mean15, with / without T1ce")
        print("    " + summ.round(3).to_string(index=False).replace("\n", "\n    "))
        sbs = side_by_side(res)
        sbs.to_csv(os.path.join(ARGS.out, "risen_vs_others.csv"), index=False)
        if ARGS.ours_csv or ARGS.gmmas_csv:
            print("\n  Lock AUC side by side (same patients, same subsets), mean over 15 subsets:")
            print("    " + sbs.drop(columns=["combo", "mods"]).groupby("task").mean().round(3)
                  .to_string().replace("\n", "\n    "))
    meta = {"paper": "Liang et al., Eur Radiol 2026, doi 10.1007/s00330-026-12622-4",
            "code": "github.com/xinzhen-lab/Glioma-Prediction-on-Missing-MRI-Sequences (RISCN.py)",
            "settings": {k: v for k, v in vars(ARGS).items()},
            "constants": {"params": PARAMS, "latent": LATENT_DIM, "private": PRIVATE_DIM,
                          "shared": SHARED_DIM, "lr0": LR0, "decay": [DECAY_STEPS, DECAY_RATE],
                          "patience": PATIENCE, "val_ratio": VAL_RATIO, "split_seed": SPLIT_SEED},
            "n_trainings": len(R), "minutes": round((time.time() - t0) / 60, 1),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(os.path.join(ARGS.out, "run_meta.json"), "w"), indent=1, default=str)
    print(f"\n  → {ARGS.out}/ (runs.jsonl, select_combinations.csv, scenarios.csv, "
          f"risen_lock_all_subsets.csv, risen_summary.csv, risen_probs_lock.csv, risen_vs_others.csv)")
    if ARGS.selftest:
        res = pd.read_csv(os.path.join(ARGS.out, "risen_lock_all_subsets.csv"), dtype={"combo": str})
        res["combo"] = res.combo.str.zfill(4)
        lk = res[(res.set == "lock") & (res.arm == "risen_paper")]
        g = lk[lk.task == "grade"].set_index("combo").auc
        assert len(lk[lk.task == "grade"]) == 15
        assert g["1111"] > 0.8, g["1111"]                     # CE-T1WI carries grade
        assert g["0001"] < 0.7, g["0001"]                     # T2 alone: no paper-fusion input
        assert bool(lk[(lk.task == "grade") & (lk.combo == "0001")].no_fusion_input.iloc[0])
        sc = pd.read_csv(os.path.join(ARGS.out, "scenarios.csv"))
        assert {"complete", "paper (same rate)", "every lock patient"} <= set(sc.test)
        n_before = len(open(rp).readlines())
        main_resume_check = [s for s in plan() if run_key(*s) not in done]
        assert not main_resume_check and n_before == len(done)
        print("  [selftest] grid 15 subsets; grade carried by CE-T1WI is found (ALL4 AUC "
              f"{g['1111']:.2f}); T2-only has no paper-fusion input (AUC {g['0001']:.2f}); "
              "scenarios table; resume — OK")


def _mp_ctx():
    import multiprocessing as mp
    return mp.get_context("fork") if sys.platform.startswith("linux") else None


ARGS = None
if __name__ == "__main__":
    main()
