"""Align upper tails across protein support strata on historical reference queries."""

from __future__ import annotations

import numpy as np


def strata(supported, domain_overlap):
    """2 means directly supported, 1 a domain match only, 0 neither."""
    supported = np.asarray(supported, bool)
    overlap = np.asarray(domain_overlap, bool)
    if supported.ndim != 1 or supported.shape != overlap.shape:
        raise ValueError("Expected one flag per target for support and domain overlap")
    return np.where(supported, 2, overlap.astype(np.int8))


def fit_tails(scores, groups, measured, levels=(0.95, 0.999)):
    """Estimate per-group reference quantiles excluding known training records."""
    x = np.asarray(scores, dtype="f")
    groups = np.asarray(groups)
    m = np.asarray(measured, bool)
    if (
        x.ndim != 2
        or groups.shape != (x.shape[1],)
        or m.shape != x.shape
        or not np.isfinite(x).all()
    ):
        raise ValueError("Reference and exposure shapes must agree")
    if not 0.0 < levels[0] < levels[1] < 1.0:
        raise ValueError("Invalid quantile pair")
    result = {}
    for key in np.unique(groups):
        selected = groups == key
        ref = x[:, selected]
        u = ref[~m[:, selected]]
        if len(u) < 2:
            raise ValueError("Expected a nonempty unmeasured reference")
        lo, hi = np.quantile(u, levels)
        if not hi > lo:
            raise ValueError("Identical reference quantiles")
        result[int(key)] = (float(lo), float(hi - lo))
    return result


def coefficients(groups, table):
    """Return score offsets and scales applicable unchanged to additional queries."""
    groups = np.asarray(groups)
    a = np.zeros(groups.shape, "f")
    b = a.copy()
    for key in np.unique(groups):
        off, scale = table[int(key)]
        if not np.isfinite(off) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid offset or scale")
        m = groups == key
        a[m] = off
        b[m] = scale
    return a, b


def apply_tails(scores, groups, table):
    """Transform unbounded scores, preserving every ranking within each group."""
    off, den = coefficients(groups, table)
    return (np.asarray(scores) - off) / den
