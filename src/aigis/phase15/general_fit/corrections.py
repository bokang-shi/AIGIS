"""Fit the selected source-balanced Bradley-Terry corrections to measured contrasts."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from ..molecular.assets import TARGETS, read
from .data import partitions

HOLDS = ("S", "N", "T", "D", "all")
RIDGES = (0.5, 0.12, 0.04, 0.012, 0.005)


def populations(bank):
    rows = []
    offset = 0
    for name in ("screens", "dm"):
        d = bank.data(name)
        for s, lane, b in partitions(name, d):
            rows.append(
                pd.DataFrame(
                    dict(
                        source=s,
                        endpoint=lane,
                        q=b.q.to_numpy(),
                        t=b.t.to_numpy(),
                        y=b.y.to_numpy(bool),
                        pos=b.index + offset,
                    )
                )
            )
        offset += len(d)
    frame = pd.concat(rows, ignore_index=True)
    veto = pd.read_table(bank.veto, na_filter=False)
    frame = frame.merge(veto, on=["source", "q"], validate="m:1")
    frame["keep_all"] = True
    frame["max_all"] = 0.0
    return frame


def pairs(frame, hold):
    d = frame[frame["keep_" + hold]]
    if hold in d.source.unique() or d["max_" + hold].max() >= 0.5:
        raise ValueError("The held-out screening source veto did not apply")
    coords = []
    weights = []
    both = []
    for _, u in d.groupby(["source", "endpoint"]):
        cols = ["q", "t", "pos"]
        p = u.loc[u.y, cols].merge(u.loc[~u.y, cols], on="q", suffixes=("_p", "_n"))
        if not len(p):
            continue
        r = 1.0 / p.groupby("q").q.transform("size").to_numpy() / p.q.nunique()
        coords.append(p[["pos_p", "pos_n"]].to_numpy())
        reverse = p.t_n * TARGETS + p.t_p
        pair = p.t_p * TARGETS + p.t_n
        both.append(np.isin(reverse, pair))
        weights.append(r)
    return (
        np.vstack(coords),
        np.concatenate(weights) / len(weights),
        np.concatenate(both),
    )


def solve(delta, weight, ridge, initial=None):
    def objective(b):
        z = delta @ b
        value = np.dot(-log_expit(z), weight) + 0.5 * ridge * (b @ b)
        grad = delta.T @ (weight * (expit(z) - 1)) + ridge * b
        return value, grad

    b = np.zeros(delta.shape[1]) if initial is None else initial
    result = minimize(
        objective,
        b,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=160, ftol=5.0e-10, gtol=2.0e-7),
    )
    if not np.isfinite(result.x).all():
        raise FloatingPointError("Non-finite correction")
    return result.x


def basis(bank, k, axis):
    from .._stack.portprefs import descriptors

    views = []
    for name in ("screens", "dm"):
        z = read(bank.input_port / k / name / "index.npz", "probe", "cols", "q", "t")
        rec = bank.data(name)
        np.testing.assert_array_equal(rec.q.values, z["q"])
        np.testing.assert_array_equal(rec.t.values, z["t"])
        views.append(z)
    np.testing.assert_array_equal(views[0]["cols"], views[1]["cols"])
    a = np.vstack([x["probe"] for x in views])
    return descriptors(k, a, views[0]["cols"], axis)


def coefficients(features, frame, hold, axis):
    coords, weight, reverse = pairs(frame, hold)
    delta = (features[coords[:, 0]] - features[coords[:, 1]]).astype("d")
    scale = np.sqrt(weight @ (delta**2)).clip(0.1)
    delta /= scale
    results = []
    models = []
    for factor in (1.0, 5.0):
        w = weight * (1.0 + (factor - 1.0) * reverse)
        w /= w.sum()
        initial = None
        for ridge in RIDGES:
            initial = solve(delta, w, ridge, initial)
            results.append((initial / scale).astype("f"))
            models.append(f"{axis}_{ridge}_{int(factor)}")
    return np.stack(results), models


def train(bank, k, axis):
    frame = populations(bank)
    features, fields = basis(bank, k, axis)
    coeff = []
    for hold in HOLDS:
        z, models = coefficients(features, frame, hold, axis)
        coeff.append(z)
    return dict(coeff=np.stack(coeff), holds=HOLDS, fields=fields, models=models)
