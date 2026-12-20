"""Exact endpoint-count null for a molecular activity profile.

All inputs are arrays for one donor receptor and one query molecule. The
conditioning strata can be individual endpoints, programmes or both. No
assay data about the new molecule or candidate receptor are required.
"""

from __future__ import annotations

import numpy as np


def response_null(similarity, active, stratum=None, *, floor=0.02):
    """Return observed (A-B)/max(A,B,floor), conditional mean and standard deviation.

    A is the largest chemical similarity among active ligand observations,
    B the corresponding maximum among weak ligand observations. Only
    receptors with both endpoints can define the contrast. Tied similarities
    are permitted. Each row counts as an observation, independent of whether
    the same ligand also occurs in another stratum.
    """
    s = np.asarray(similarity, dtype=float)
    y = np.asarray(active)
    g = np.zeros(len(s), dtype=int) if stratum is None else np.asarray(stratum)
    if s.ndim != 1 or y.shape != s.shape or g.shape != s.shape:
        raise ValueError("All inputs must be one-dimensional and of equal length.")
    if not np.isfinite(s).all() or not (0 <= s).all() or not (s <= 1.000001).all():
        raise ValueError("Expected finite chemical similarities in [0,1].")
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Expected a positive finite denominator floor.")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Both active and weak ligand observations are required.")
    _, idx = np.unique(g, return_inverse=True)
    order = np.argsort(-s, kind="stable")
    a, b = s[y == 1].max(), s[y == 0].max()
    denom = max(a, b, floor)
    n = np.bincount(idx)
    k = np.bincount(idx, weights=y)
    seen = np.zeros_like(n)
    plus = minus = 1.0
    mean = second = 0.0
    for i in order:
        j = idx[i]
        # If all earlier rows had the same polarity, its remaining count
        # has decreased by the number already seen in this stratum.
        left = int(n[j] - seen[j])
        p = plus * max(0, k[j] - seen[j]) / left
        m = minus * max(0, n[j] - k[j] - seen[j]) / left
        gap = (s[order[0]] - s[i]) / denom
        mean += ((plus - p) - (minus - m)) * gap
        second += ((plus - p) + (minus - m)) * gap * gap
        seen[j] += 1
        plus, minus = p, m
    return (a - b) / denom, mean, np.sqrt(max(0.0, second - mean * mean))


def conditioned_signature(response, expectation, deviation, *, ridge=0.05):
    """Stabilise the departure from chance for each donor independently."""
    if ridge <= 0:
        raise ValueError("Expected a strictly positive smoothing constant.")
    return (np.asarray(response) - expectation) / np.hypot(deviation, ridge)


def project(signature, similarity, *, temperature=5.0):
    """Return a molecule-wide score and the extra candidate-dependent change."""
    x = np.asarray(signature, dtype=float)
    s = np.asarray(similarity, dtype=float)
    if x.shape[-1] != s.shape[-1] or not x.shape[-1]:
        raise ValueError("Profiles and protein similarities must use the same donors.")
    logits = temperature * s
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    ligand = x.mean(-1)
    return ligand, np.sum(weights * x, axis=-1) - ligand
