"""Conditional likelihood of an unordered target set of a given size.

An intercept common to all targets of a molecule is unidentifiable after
conditioning on its number of records. Fit only relative utilities. The true
number is available during training only. Inference integrates over plausible
counts supplied by a model fitted on the chemical reference.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def transitions(utility, max_count=None):
    """A[j,d] is P(Y_j=1 | d records in positions 0..j) in a product model.

    The normalizer for count d over the first j candidates is e_d(exp(u)),
    the d-th elementary symmetric polynomial. Log-space arithmetic works
    even for repeated utilities or candidate scores differing by hundreds.
    """
    values = np.asarray(utility, dtype="d")
    if values.ndim != 2 or not np.all(np.isfinite(values)) or not values.shape[1]:
        raise ValueError("Use a finite batch of slates")
    n, k = values.shape
    d = k if max_count is None else int(max_count)
    if d < 0 or d > k:
        raise ValueError("Invalid count range")
    norm = np.full((n, d + 1), -np.inf)
    norm[:, 0] = 0.0
    trans = np.zeros((n, k, d + 1), "d")
    for j in range(k):
        h = min(d, j + 1)
        end = norm[:, :h] + values[:, j, None]
        total = np.logaddexp(end, norm[:, 1 : h + 1])
        trans[:, j, 1 : h + 1] = np.exp(end - total)
        norm[:, 1 : h + 1] = total
    return norm, trans


def include(transition, mass):
    """Marginals of an ensemble of subset sizes, conditional utilities fixed.

    Mass may integrate to less than one, e.g. when modelling small and
    large profiles separately. The function is linear in mass.
    """
    t = np.asarray(transition, dtype="d")
    dist = np.asarray(mass, dtype="d").copy()
    if (
        t.ndim != 3
        or t.shape[::2] != dist.shape
        or np.any(dist < 0)
        or not np.isfinite(dist).all()
    ):
        raise ValueError("Expected nonnegative count masses")
    n, k, _ = t.shape
    out = np.empty((n, k))
    for j in range(k - 1, -1, -1):
        use = t[:, j, 1:] * dist[:, 1:]
        out[:, j] = use.sum(1)
        dist[:, 1:] -= use
        dist[:, :-1] += use
    return out


def conditional(utility, observed):
    """Negative log likelihood given training width and derivative in u."""
    x = np.asarray(utility, dtype="d")
    y = np.asarray(observed)
    if x.shape != y.shape or not np.all((y == 0) | (y == 1)):
        raise ValueError("Use aligned utilities and binary recorded memberships")
    counts = y.sum(1).astype(np.int64)
    norm, t = transitions(x, int(counts.max(initial=0)))
    idx = np.arange(len(y))
    mass = np.zeros_like(norm)
    mass[idx, counts] = 1.0
    return norm[idx, counts] - (x * y).sum(1), include(t, mass) - y


def count_law(states, weights):
    """Return P(latent state, number of reported targets) using forward sums."""
    z = np.asarray(states, dtype="d")
    w = np.asarray(weights, dtype="d")
    if (
        z.ndim != 3
        or w.shape != z.shape[::2]
        or (w < 0).any()
        or not np.allclose(w.sum(1), 1.0)
    ):
        raise ValueError("Expected B x K x S logits with normalised B x S weights")
    n, k, s = z.shape
    p = expit(z)
    out = np.zeros((n, s, k + 1))
    out[:, :, 0] = w / w.sum(1, keepdims=True)
    for j in range(k):
        old = out[:, :, : j + 1]
        yes = old * p[:, j, :, None]
        old -= yes
        out[:, :, 1 : j + 2] += yes
    return out


def adjust_width(law, ratio, threshold=5):
    """Apply a broad-profile odds change to an entire joint distribution."""
    transfer = np.array(law, dtype="d", copy=True)
    n, _s, k = transfer.shape
    bias = np.broadcast_to(np.asarray(ratio, dtype="d"), (n,))
    if (
        not 0 < threshold < k
        or not np.all(np.isfinite(bias))
        or np.any(bias <= 0.0)
        or np.any(transfer < 0.0)
    ):
        raise ValueError("Expected a positive correction and valid profile sizes")
    transfer[:, :, threshold:] *= bias[:, None, None]
    return transfer / transfer.sum((1, 2), keepdims=True)


def marginals(utility, width, threshold=5):
    """Integrate P(target present | state, size) over an unknown size.

    utility has B x K x S x 1 scores or B x K x S x 2 scores when
    small profiles and broad profiles use distinct preferences. width
    is the B x S x (K+1) count distribution. Use batches for large S.
    """
    values = np.asarray(utility, dtype="d")
    mass = np.asarray(width, dtype="d")
    n, k, s, c = values.shape
    if (
        c not in (1, 2)
        or mass.shape != (n, s, k + 1)
        or not np.allclose(mass.sum((1, 2)), 1.0)
    ):
        raise ValueError("Shape mismatch or total mass not equal to one")
    q = values.transpose(0, 2, 1, 3).reshape(n * s, k, c)
    result = np.zeros((n * s, k))
    for i in range(c):
        parts = mass.reshape(n * s, k + 1).copy()
        if c == 2:
            if i == 0:
                parts[:, threshold:] = 0.0
            if i == 1:
                parts[:, :threshold] = 0.0
        h = threshold - 1 if c == 2 and i == 0 else k
        _, t = transitions(q[:, :, i], h)
        result += include(t, parts[:, : h + 1])
    return result.reshape(n, s, k).sum(1)
