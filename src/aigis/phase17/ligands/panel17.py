"""Structure-only 64-target decisions with query- and target-dependent priors.

Scores for the count, gain and ranking heads share a slate. The correction
model outputs a mixture of target-set distributions on these same nominees.
The update depends on predicted panel size, with no query labels at inference.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit, softmax


def conditional_size(logits, log_mass, h=5):
    """P(D>=h | target recorded) for each nominee, via exact count recursion."""
    p = expit(np.asarray(logits, dtype="d"))
    w = softmax(np.asarray(log_mass, dtype="d"), -1)
    n, k, s = p.shape
    if not 1 <= h <= k or w.shape != (n, s):
        raise ValueError("Invalid mixture or threshold")
    # For h-1 other recorded targets, differentiate the tail surplus with
    # respect to each success probability. Recurrences truncate the lower
    # tail. Frontier products avoid divisions by zero for saturated logits.
    count = np.zeros((n, s, h), "d")
    count[:, :, 0] = 1.0
    left = np.empty((k, n, s, h - 1), "d")

    def append(dist, q):
        a = (1.0 - q) * dist
        a[:, :, 1:] += q * dist[:, :, :-1]
        return a

    for j in range(k):
        left[j] = count[:, :, : h - 1]
        count = append(count, p[:, j, :, None])
    overall = 1.0 - (w * count.sum(-1)).sum(-1)
    marginal = (p * w[:, None, :]).sum(-1)
    conditional = np.empty_like(marginal)
    count.fill(0.0)
    count[:, :, 0] = 1.0
    for j in range(k - 1, -1, -1):
        # Convolution for at most h-2 recorded targets excluding j.
        c = (left[j] * count[:, :, : h - 1].cumsum(-1)[:, :, ::-1]).sum(-1)
        q = p[:, j, :] * w
        joint = (q * (1.0 - c)).sum(-1)
        conditional[:, j] = np.divide(
            joint, marginal[:, j], out=overall.copy(), where=marginal[:, j] > 0.0
        )
        count = append(count, p[:, j, :, None])
    return marginal, conditional.clip(0.0, 1.0), overall.clip(0.0, 1.0)


def aggregate(posteriors):
    """Mix equal-weight model posteriors before conditioning on each target."""
    p = np.mean([o["probability"].astype("d") for o in posteriors], axis=0)
    joint = np.mean([o["probability"].astype("d") * o["alpha"] for o in posteriors], axis=0)
    molecule = np.mean([o["query"].astype("d") for o in posteriors], axis=0)
    default = np.broadcast_to(molecule, p.shape).copy()
    a = np.divide(joint, p, out=default, where=p > 0.0)
    return p, a, molecule


def centre(scores):
    x = np.asarray(scores)
    top = np.sort(x, axis=1)[:, -14:]
    return (x - top[:, -1:]) / np.maximum(top.std(axis=1, keepdims=True), 0.125)


def committee(raw):
    c, g, l = (centre(raw[k]) for k in ("count", "gain", "plainrank"))
    return 0.50 * c + 0.20 * g + 0.30 * l, 0.20 * c + 0.50 * g + 0.30 * l


def original(eligible, report, k=10):
    # Keep the original committee's partial-sort tie treatment. After
    # anchoring, the new model applies stable sorts at both stages.
    members = np.argpartition(-eligible, k - 1, axis=1)[:, :k]
    rank = np.argsort(-np.take_along_axis(report, members, axis=1), 1, kind="stable")
    return np.take_along_axis(members, rank, axis=1)


def ranked(eligible, report, required=None, k=10):
    admission = eligible if required is None else np.where(required, np.inf, eligible)
    take = np.argsort(-admission, 1, kind="stable")[:, :k]
    rank = np.argsort(-np.take_along_axis(report, take, axis=1), 1, kind="stable")
    return np.take_along_axis(take, rank, axis=1)


def predict(ids, freq, raw, probability, alpha, *, anchors=None, min_support=70.0, budget=10):
    """Increase profile influence from 25% to 50% as P(D>=5|Y_t=1) increases."""
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] < budget or ids.shape != np.shape(probability):
        raise ValueError("Inconsistent candidates")
    if (
        (ids < 0).any()
        or (ids >= len(freq)).any()
        or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Invalid candidate identifiers")
    first, last = committee(raw)
    target = centre(logit(np.asarray(probability, dtype="d").clip(1.0e-7, 1.0 - 1.0e-7)))
    blend = 0.25 * (1.0 + np.asarray(alpha))
    changes = blend * (target - first)
    relative = np.sqrt(np.minimum(1.0, np.asarray(freq)[ids] / min_support))
    admission = first + np.where(changes < 0.0, changes * relative, changes)
    display = last + blend * (target - last)
    if anchors is None:
        anchors = np.zeros_like(ids, dtype=bool)
        np.put_along_axis(anchors, original(first, last, k=budget), True, axis=1)
        anchors &= np.asarray(freq)[ids] <= min_support
    if anchors.shape != ids.shape or np.max(anchors.sum(1)) > budget:
        raise ValueError("Invalid anchors")
    order = ranked(admission, display, anchors, budget)
    return np.take_along_axis(ids, order, axis=1), admission, display, anchors
