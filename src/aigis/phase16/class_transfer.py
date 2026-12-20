"""Partial pooling across a fixed panel of recipient proteins."""

from __future__ import annotations

import numpy as np


def pool(scores, labels, rule="half"):
    """Return class-shrunk scores, with proteins on the last axis.

    Supply the entire fixed catalogue, not a shortlist varying across queries.
    Give each unsupported protein a unique class to preserve its estimate.
    The class mean is computed across proteins separately for each query.
    Half retains half the within-class residual. Count retains 2/(n+1),
    where n is the number of proteins in that class. Both keep the order
    of targets of the same class. Neither uses measured labels or query peers.
    """
    data = np.asarray(scores, dtype=np.float64)
    classes = np.asarray(labels)
    if data.ndim < 1 or classes.shape != (data.shape[-1],) or not len(classes):
        raise ValueError("provide one class per protein on the last axis")
    if not np.isfinite(data).all():
        raise ValueError("scores must be finite")
    if rule not in ("half", "count"):
        raise ValueError("rule must be half or count")
    out = data.copy()
    groups = np.unique(classes, return_inverse=True)[1].ravel()
    for group in np.flatnonzero(np.bincount(groups) > 1):
        i = np.flatnonzero(groups == group)
        a = data[..., i]
        keep = 0.5 if rule == "half" else 2.0 / (len(i) + 1.0)
        out[..., i] = keep * a + (1.0 - keep) * a.mean(axis=-1, keepdims=True)
    return out
