"""Development cross-validation of the statistics stacker (Section III-F of the paper).

Reads data/stacker_inputs.npz (written by collect_paper_data.py) and reports, for each task, the
Mean-15 / ALL4 AUC of out-of-fold predictions on the development set for
  deep  : the head's out-of-fold probabilities (first CV seed), unchanged
  stats : stacker on statistics + missing flag + subset code (no deep log-odds)
  stack : the full stacker (deep log-odds + statistics + missing flag + subset code)
The stacker (L2 logistic regression, C = 0.5) and the z-scoring of the statistics are refitted
inside each fold; folds are stratified by site x label; 5 repetitions with different seeds.
It also refits the stacker on all development rows and reports the largest difference from the
stored held-out stacked probabilities (about 1e-12: the reimplementation is exact).

usage: python3 analysis/dev_cv_stacker.py data/stacker_inputs.npz
"""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

d = np.load(sys.argv[1], allow_pickle=True)
delta = d['delta']
ncol = len(d['cols'])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def build(X, P, mu, sd, use_deep=True, use_stats=True):
    n = X.shape[0]
    rows = []
    for k in range(15):
        Z = (X[:, k, :] - mu) / sd
        m0 = np.all(~np.isfinite(Z), axis=1).astype(float)[:, None]
        Z = np.where(np.isfinite(Z), Z, 0.0)          # undefined -> development mean
        parts = []
        if use_deep:
            parts.append(logit(P[:, k])[:, None])
        if use_stats:
            parts += [Z, m0]
        parts += [np.repeat(delta[k][None, :], n, 0), np.full((n, 1), delta[k].sum() / 4)]
        rows.append(np.hstack(parts))
    return np.stack(rows, 1)                            # n x 15 x d


def zstats(X):
    flat = X.reshape(-1, ncol)
    mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    return mu, sd


def fit(U, y):
    return LogisticRegression(C=0.5, max_iter=5000).fit(U.reshape(-1, U.shape[-1]), np.repeat(y, 15))


def predict(m, U):
    return m.predict_proba(U.reshape(-1, U.shape[-1]))[:, 1].reshape(-1, 15)


def mean15(y, S):
    return np.mean([roc_auc_score(y, S[:, k]) for k in range(15)]), roc_auc_score(y, S[:, 14])


for t in d['tasks']:
    y = d[f'dev_y__{t}']
    ok = y >= 0
    Xd, Pd, y = d['dev_X'][ok], d[f'dev_P__{t}'][ok], y[ok]
    mu, sd = zstats(Xd)
    m = fit(build(Xd, Pd, mu, sd), y)
    yl = d[f'lock_y__{t}']
    okl = yl >= 0
    pr = np.mean([predict(m, build(d['lock_X'][okl], d[f'lock_P__{t}'][s][okl], mu, sd)) for s in range(3)], 0)
    diff = np.max(np.abs(pr - d[f'lock_stacked__{t}'][okl]))
    print(f'{t}: refit on all development rows, largest difference from the stored held-out probabilities {diff:.1e}')
    res = {}
    for name, ud, us in [('deep', True, False), ('stats', False, True), ('stack', True, True)]:
        reps = []
        for rep in range(5):
            skf = StratifiedKFold(5, shuffle=True, random_state=42 + rep)
            strat = d['dev_site'][ok] * 2 + y
            oof = np.zeros((len(y), 15))
            for tr, te in skf.split(np.zeros(len(y)), strat):
                if name == 'deep':
                    oof[te] = Pd[te]
                    continue
                mu, sd = zstats(Xd[tr])
                m = fit(build(Xd[tr], Pd[tr], mu, sd, ud, us), y[tr])
                oof[te] = predict(m, build(Xd[te], Pd[te], mu, sd, ud, us))
            reps.append(mean15(y, oof))
        res[name] = np.mean(reps, 0)
    print(f'   development CV (n = {len(y)}), Mean-15 / ALL4: ' +
          ', '.join(f'{k} {v[0]:.3f} / {v[1]:.3f}' for k, v in res.items()))
