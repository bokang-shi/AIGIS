"""Finite-slate AP and exact ordering under a learned mixture of target sets.

For K nominees, define D as the total number of recorded positives among K.
Let Y_i be the indicator of a recorded positive. The expected AP contribution
at position r is (a_i + sum_{j already chosen} b_ij) / r, with
a_i = E[Y_i / D], b_ij = E[Y_i Y_j / D] for i != j, and 0 when D=0.
No outcomes are needed in the implementation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import expit, logit


def impose_marginals(states, probabilities, desired):
    """Translate state logits per target, preserving between-state log odds.

    Solve sum_s pi_s sigmoid(states_is + displacement_i) = desired_i.
    This allows replacing a mixture's marginal scores with scores from another
    predictor while keeping the original model's dependence structure.
    """
    states = np.asarray(states, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    target = np.asarray(desired, dtype=np.float64)
    if (
        states.ndim != 3
        or states.shape[:2] != target.shape
        or p.shape != states.shape[::2]
    ):
        raise ValueError("Expected logits B×K×S, weights B×S and marginals B×K")
    if not np.all(np.isfinite(states)) or not np.all((target > 0.0) & (target < 1.0)):
        raise ValueError("Use finite logits and target marginals strictly inside (0,1)")
    if np.any(p < 0.0) or not np.allclose(p.sum(1), 1.0):
        raise ValueError("State masses must be normalised")
    p = p[:, None, :] / p.sum(1)[:, None, None]
    q = logit(target)
    lo, hi = q - states.max(2), q - states.min(2)
    shift = q - (states * p).sum(2)
    for _ in range(40):
        z = expit(states + shift[..., None])
        err = (p * z).sum(2) - target
        if np.max(np.abs(err)) < 5.0e-12:
            return z
        lo = np.where(err < 0.0, shift, lo)
        hi = np.where(err > 0.0, shift, hi)
        nxt = shift - err / np.maximum(1.0e-20, (p * z * (1.0 - z)).sum(2))
        inside = (nxt >= lo) & (nxt <= hi)
        shift = np.where(inside, nxt, 0.5 * (lo + hi))
    # Near-saturated mixtures can alternate between bracket endpoints.
    # Pure bisection retains the same solution and tolerance.
    for _ in range(64):
        shift = 0.5 * (lo + hi)
        z = expit(states + shift[..., None])
        err = (p * z).sum(2) - target
        if np.max(np.abs(err)) < 5.0e-12:
            return z
        lo = np.where(err < 0.0, shift, lo)
        hi = np.where(err > 0.0, shift, hi)
    raise ArithmeticError("Intercept projection did not converge")


@lru_cache(None)
def _points(m):
    v, w = np.polynomial.legendre.leggauss((m + 1) // 2)
    return 0.5 * (1.0 + v), 0.5 * w


def moments(prob, weights, subset):
    """Get the K first moments and pair moments on a subset of their indices.

    Given a latent state, targets are independent. Integrate the probability
    polynomial and its derivatives from 0 to 1 via Gauss–Legendre quadrature.
    Each integrand has degree at most K-1, so ceil(K/2) points suffice.
    Process moderately sized batches to limit memory use.
    """
    prob = np.asarray(prob, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    subset = np.asarray(subset)
    if prob.ndim != 3 or weights.shape != prob.shape[::2]:
        raise ValueError("Expected B×K×S target probabilities and B×S masses")
    n, k, _s = prob.shape
    if not np.all((prob >= 0.0) & (prob <= 1.0)):
        raise ValueError("Probabilities outside [0,1]")
    if np.any(weights < 0.0) or not np.allclose(weights.sum(1), 1.0):
        raise ValueError("State masses must sum to one per query")
    if subset.ndim != 2 or subset.shape[0] != n or subset.dtype.kind not in "iu":
        raise ValueError("Specify integer indices for the nominated subset")
    if (
        np.any(subset < 0)
        or np.any(subset >= k)
        or np.any(np.diff(np.sort(subset, 1), axis=1) == 0)
    ):
        raise ValueError("Invalid or duplicate target index")
    weights = weights / weights.sum(1)[:, None]
    x, w = _points(k)
    p = prob.transpose(0, 2, 1)[:, :, None, :]
    g = 1.0 - p * (1.0 - x[None, None, :, None])
    density = g.prod(-1) * w[None, None, :] * weights[:, :, None]
    np.divide(p, g, out=g)
    a = np.einsum("bst,bstk->bk", density, g, optimize=False)
    m = subset.shape[1]
    small = np.take_along_axis(g, subset[:, None, None, :], axis=3)
    u = small.reshape(n, -1, m)
    v = small * (density * x[None, None, :])[..., None]
    b = u.transpose(0, 2, 1) @ v.reshape(n, -1, m)
    diag = np.arange(m)
    b[:, diag, diag] = 0.0
    return a, b


@lru_cache(None)
def _states(m, budget):
    if m > 16 or budget > m or budget < 1:
        raise ValueError(
            "Subset DP requires a budget between 1 and m, and m at most 16"
        )
    bit = 1 << np.arange(m)
    sets = np.arange(1 << m)
    incidence = (sets[:, None] & bit[None, :]) != 0
    layers = []
    for k in range(1, budget + 1):
        ids = sets[incidence.sum(1) == k]
        members = np.nonzero(incidence[ids])[1].reshape(-1, k)
        prev = ids[:, None] ^ (1 << members)
        layers.append((ids, members, prev))
    return incidence.astype("d"), layers


def optimal_order(first, pairs, budget=None):
    """Maximise expected AP over the supplied candidate subset by subset DP.

    The returned order indexes the subset, not the original catalogue. The
    second return is the optimal expected AP under the supplied probabilities.
    """
    a = np.asarray(first, dtype="d")
    b = np.asarray(pairs, dtype="d")
    n, m = a.shape
    if b.shape != (n, m, m) or np.any(np.diagonal(b, axis1=1, axis2=2) != 0.0):
        raise ValueError("Pair moments must be square with zero diagonal")
    kmax = m if budget is None else budget
    masks, layers = _states(m, kmax)
    extra = (masks @ b) + a[:, None, :]
    best = np.zeros((n, 1 << m), "d")
    back = np.zeros((n, 1 << m), "i1")
    for k, (ids, members, prev) in enumerate(layers, 1):
        offer = best[:, prev] + extra[:, ids[:, None], members] / k
        choices = np.argmax(offer, axis=2)
        back[:, ids] = members[np.arange(len(ids))[None, :], choices]
        best[:, ids] = np.take_along_axis(offer, choices[:, :, None], axis=2).squeeze(2)
    rows = np.arange(n)
    ids = layers[-1][0]
    selected = ids[np.argmax(best[:, ids], axis=1)]
    value = best[rows, selected].copy()
    output = np.empty((n, kmax), dtype=np.int64)
    for i in reversed(range(kmax)):
        choice = back[rows, selected].astype(np.int64)
        output[:, i] = choice
        selected = selected ^ (1 << choice)
    return output, value
