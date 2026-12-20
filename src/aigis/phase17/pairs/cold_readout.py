"""A kinetic-free, training-source-only readout using nested donor episodes.

The input is a matrix of leave-both-axes-out predictions. For each inner
episode, the reference rows must exclude both queried entity groups.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def contrasts(axis, episode, labels, cap=96):
    """Uniform choice of an eligible entity in an episode and a pair within it."""
    y = np.asarray(labels)
    groups = np.unique(np.column_stack([axis, episode]), axis=0, return_inverse=True)[
        1
    ].reshape(-1)
    order = np.argsort(groups, kind="stable")
    _, starts, sizes = np.unique(groups[order], return_index=True, return_counts=True)
    positives = np.add.reduceat(y[order], starts)
    keep = np.flatnonzero((positives > 0) & (positives < sizes))
    if not len(keep):
        return None
    a = []
    b = []
    w = []
    rng = np.random.default_rng(985)
    for k in keep:
        i = order[starts[k] : starts[k] + sizes[k]]
        p = i[y[i] == 1]
        q = i[y[i] == 0]
        n = len(p) * len(q)
        r = np.arange(n) if n <= cap else rng.choice(n, cap, replace=False)
        a.append(p[r // len(q)])
        b.append(q[r % len(q)])
        w.append(np.full(len(r), 1.0 / len(r)))
    return np.concatenate(a), np.concatenate(b), np.concatenate(w) / len(keep)


def train(
    design,
    offset,
    labels,
    compound,
    receptor,
    episode,
    penalty,
    *,
    anchor=None,
    mixture=(0.65, 0.20, 0.15),
    mass=None,
):
    """Fit the weighted logistic loss plus within-axis ranking constraints."""
    x = np.ascontiguousarray(design, dtype=float)
    offset = np.asarray(offset, float)
    y = np.asarray(labels, float)
    l2 = np.asarray(penalty, float)
    if x.ndim != 2 or x.shape[0] != len(y) or offset.shape != y.shape or y.ndim != 1:
        raise ValueError("Expected rows aligned to labels and offsets")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(offset)) or np.min(l2) <= 0:
        raise ValueError("Finite inputs and positive regularisation are required")
    if set(y.tolist()) != {0, 1} or min(mixture) < 0 or not np.isclose(sum(mixture), 1):
        raise ValueError(
            "Expected binary labels and three nonnegative loss fractions summing to one"
        )
    if len(mixture) != 3:
        raise ValueError("Use point, compound and receptor loss weights")
    prior = np.zeros(x.shape[1]) if anchor is None else np.asarray(anchor, float)
    intercept = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
    if mass is None:
        e = np.asarray(episode, int)
        mass = np.bincount(e)[e] ** -0.55
    mass = mixture[0] * np.asarray(mass) / np.sum(mass)
    pairs = tuple(contrasts(a, episode, y) for a in (compound, receptor))

    def objective(beta):
        s = offset + x @ beta
        u = s + intercept
        loss = mass @ (np.logaddexp(0.0, u) - y * u)
        g = mass * (expit(u) - y)
        for edge, weight in zip(pairs, mixture[1:]):
            if edge is None:
                continue
            i, j, w = edge
            h = s[i] - s[j]
            loss += weight * (w @ np.logaddexp(0.0, -h))
            a = (weight * w) * expit(-h)
            g += np.bincount(j, a, minlength=len(y)) - np.bincount(
                i, a, minlength=len(y)
            )
        penalty = l2 * (beta - prior)
        return loss + 0.5 * penalty @ (beta - prior), x.T @ g + penalty

    opt = minimize(
        objective,
        prior,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 45, "ftol": 2.0e-9, "gtol": 2.0e-6},
    )
    if not opt.success and np.abs(opt.jac).max() > 0.001:
        raise RuntimeError(opt.message)
    return opt.x


def standardise(data, n, clip=4.0):
    a = np.asarray(data, float)
    m = a[:n].mean(0)
    s = a[:n].std(0).clip(1.0e-4)
    return ((a - m) / s).clip(-clip, clip), m, s


def design(fields, n, adaptive=False, *, frozen=None):
    """Replace unmatched interactions with a shared anchor and role gradients."""
    keys = (
        [k for k in fields if k.startswith(("role.", "resp.", "gradient.", "cred."))]
        if frozen is None
        else list(frozen["keys"])
    )
    data = np.column_stack([fields[k] for k in keys])
    if frozen is None:
        h, m, s = standardise(data, n)
    else:
        m, s = frozen["mu"], frozen["sd"]
        h = ((data - m) / s).clip(-4.0, 4.0)
    values = dict(zip(keys, h.T))
    names = [
        k
        for k in keys
        if k.startswith(("role.", "resp.", "gradient.")) and k != "role.response"
    ]
    weights = [
        1.45 if k.startswith("gradient.") else 2.6 if k.startswith("resp.") else 1.8
        for k in names
    ]
    if adaptive:
        context = {
            "ligand": values["cred.d"],
            "protein": values["cred.t"],
            "uncertainty": 0.5 * (values["cred.norm"] - values["cred.coverage"]),
            "strength": 0.5 * (values["cred.max"] + values["cred.concentrate"]),
            "noise": 0.5 * (values["cred.d_error"] + values["cred.t_error"]),
            "repeat": 0.5 * (values["cred.d_count"] - values["cred.t_count"]),
        }
        for k in list(names):
            if k in (
                "role.far",
                "role.receptor",
                "role.molecule",
                "role.same_drug",
                "role.family",
                "gradient.d",
                "gradient.t",
                "gradient.shape",
            ):
                for key, z in context.items():
                    name = k + "@" + key
                    names.append(name)
                    values[name] = values[k] * z
                    weights.append(5.0)
    state = {"keys": np.array(keys), "names": np.array(names), "mu": m, "sd": s}
    return (
        np.column_stack([values[k] for k in names]),
        values["role.response"],
        np.array(weights),
        state,
    )
