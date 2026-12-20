"""Logistic calibration of screen versus earlier chemistry from the five fingerprints."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit


def features(x):
    parts = []
    for start in range(0, len(x), 512):
        # The gate used NumPy's most-significant-bit ordering. Neural embeddings use the reverse.
        bits = np.unpackbits(x[start : start + 512], axis=-1).astype("f")
        bits /= np.sqrt(bits.sum(2, keepdims=True).clip(1) * 5)
        parts.append(csr_matrix(bits.reshape(len(bits), -1)))
    return vstack(parts, format="csr")


def objective(p, x, y, w):
    logit = x @ p[1:] + p[0]
    error = w * (expit(logit) - y)
    value = w @ (np.logaddexp(logit, 0) - logit * y) + 0.5e-4 * (p[1:] @ p[1:])
    return value, np.r_[error.sum(), x.T @ error + 1.0e-4 * p[1:]]


def train(bank, hold="all"):
    prior = bank.features("calib")
    screens = bank.features("screens")
    dm = bank.features("dm")
    if [len(a) for a in (prior, screens, dm)] != [12423, 2818, 789]:
        raise ValueError("Use the prepared General training cohorts")
    veto = pd.read_table(bank.veto, na_filter=False)
    if hold != "all":
        veto = veto[veto["keep_" + hold]]
        if hold in veto.source.values or veto["max_" + hold].max() >= 0.5:
            raise ValueError("The held-out source veto did not apply")
    pos = veto.q.to_numpy() + len(screens) * veto.source.eq("D").to_numpy()
    if len(np.unique(pos)) != len(pos):
        raise ValueError("Duplicate screening row")
    # The historical first-fingerprint duplicate filter retained every earlier row.
    # The earlier mask is fixed, so no receiving-set examples are needed for refitting.
    earlier = np.ones(len(prior), bool)
    groups, cls = np.unique(veto.source, return_inverse=True)
    w = 1.0 / np.bincount(cls)[cls] / len(groups)
    x = vstack([features(prior), features(np.vstack([screens, dm]))[pos]], format="csr")
    y = np.r_[np.zeros(len(prior)), np.ones(len(w))]
    weights = np.r_[np.repeat(0.5 / len(prior), len(prior)), w * 0.5]
    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        args=(x, y, weights),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=80, gtol=0.00002, ftol=1.0e-8),
    )
    if not result.success and np.abs(result.jac).max() >= 0.0001:
        raise RuntimeError(result.message)
    return dict(
        b=result.x,
        mu=np.array([0.0]),
        sd=np.array([1.0]),
        prior=1.0e-4,
        records=np.array([len(prior), len(pos)]),
        loss=result.fun,
        train=pos,
        earlier=earlier,
    )
