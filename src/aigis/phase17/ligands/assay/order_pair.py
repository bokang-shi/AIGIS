"""Choose the target order under joint record and pharmacological objectives.

Membership never changes. A calibrated working model treats the 64 candidate
record indicators as independent Bernoulli variables, conditioning the other
targets to be absent. This working model determines the order only. Actual
evaluation divides by the total recorded count, including unproposed targets.
"""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import numpy as np
from scipy.special import expit, logit


def _rows(p, position):
    if p.ndim != 2 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid candidate probabilities")
    if position.ndim != 2 or len(position) != len(p) or position.dtype.kind not in "iu":
        raise ValueError("Use a row of target positions for each query")
    if (
        position.min() < 0
        or position.max() >= p.shape[1]
        or np.any(np.diff(np.sort(position, axis=1), axis=1) == 0)
    ):
        raise ValueError("Targets must be distinct existing candidates")


def align(p, position, display, *, tail=14):
    """Project the incumbent order into probability space at equal expected hits."""
    _rows(p, position)
    if display.shape != p.shape or not np.isfinite(display).all():
        raise ValueError("Invalid incumbent")
    row = np.arange(len(p))[:, None]
    scores = display[row, position]
    if np.any(np.diff(scores, axis=1) > 1.0e-7):
        raise ValueError("Need ordered incumbents")
    mix = p.astype("d").clip(1.0e-7, 1.0 - 1.0e-7)
    mass = mix[row, position].sum(1, keepdims=True)
    scale = np.sort(logit(mix), axis=1)[:, -tail:].std(1, keepdims=True).clip(0.125)
    value = scores * scale
    low = -36.0 - value.max(1, keepdims=True)
    high = 36.0 - value.min(1, keepdims=True)
    for _ in range(47):
        mid = 0.5 * (low + high)
        change = expit(value + mid).sum(1, keepdims=True) < mass
        low = np.where(change, mid, low)
        high = np.where(change, high, mid)
    mix[row, position] = expit(value + mid)
    return mix


@lru_cache(None)
def quadrature(n):
    # Integrate polynomials of degree n - 1 exactly on the unit interval.
    nodes, weights = np.polynomial.legendre.leggauss((n + 1) // 2)
    return (nodes + 1.0) / 2.0, weights / 2.0


def moments(p, position):
    """E[Y_i/N] and E[Y_i Y_j/N], taking a zero count as zero contribution."""
    _rows(p, position)
    u = p.astype("d")
    nodes, w = quadrature(u.shape[1])
    # For one chosen success the count denominator is integral x^S dx,
    # where S counts other successes. With two successes it is x^(S+1).
    f = 1.0 + (nodes[None, :, None] - 1.0) * u[:, None, :]
    joint = f.prod(2) * w[None, :]
    chosen = np.take_along_axis(u, position, axis=1)
    rest = chosen[:, None, :] / (1.0 + (nodes[None, :, None] - 1.0) * chosen[:, None, :])
    first = (rest * joint[:, :, None]).sum(1)
    second = (rest * joint[:, :, None] * nodes[None, :, None]).transpose(0, 2, 1) @ rest
    ix = np.arange(position.shape[1])
    second[:, ix, ix] = 0.0
    return first, second


def orientation(active, weak, rule="paired", *, weights=None):
    """Preference of candidate i over j, with an optional joint-record prior."""
    if active.shape != weak.shape or active.ndim != 2:
        raise ValueError("Missing signs")
    if not np.isfinite(active + weak).all() or np.any((active < 0) | (weak < 0)):
        raise ValueError("Expected finite nonnegative witness masses")
    a = active.astype("d")
    b = weak.astype("d")
    if rule == "paired":
        # The difference of probabilities of a directional active/weak pair.
        denom = 1.0 + a + b
        x = a / denom
        y = b / denom
        value = x[:, :, None] * y[:, None, :]
        delta = value - value.transpose(0, 2, 1)
    elif rule == "signed":
        h = np.log1p(a) - np.log1p(b)
        delta = np.tanh(0.5 * (h[:, :, None] - h[:, None, :]))
    elif rule == "suppression":
        h = -np.log1p(b)
        delta = np.tanh(0.5 * (h[:, :, None] - h[:, None, :]))
    else:
        raise ValueError("Unknown transfer mechanism")
    if weights is not None:
        if (
            weights.shape != delta.shape
            or np.any(weights < 0)
            or not np.allclose(weights, weights.transpose(0, 2, 1))
        ):
            raise ValueError("A symmetric nonnegative measure of pair credibility is required")
        delta *= weights
    norm = 1.0 + 0.5 * np.abs(delta).sum((1, 2))
    return 0.5 * delta / norm[:, None, None]


def assess(first, second, pair, position):
    """Vectorised objective components for one target order per query."""
    n, k = first.shape
    i = np.arange(n)[:, None]
    x = position
    s = second[i[:, :, None], x[:, :, None], x[:, None, :]]
    z = pair[i[:, :, None], x[:, :, None], x[:, None, :]]
    values = first[i, x] + np.tril(s, -1).sum(2)
    return (values / np.arange(1, k + 1)).sum(1), np.triu(z, 1).sum((1, 2))


def _check(first, second, pair, coefficients):
    u, v, w, a = [
        np.ascontiguousarray(x, dtype="d") for x in (first, second, pair, coefficients)
    ]
    if u.ndim != 2 or not 1 <= u.shape[1] <= 12 or a.ndim != 1 or not 1 <= len(a) <= 128:
        raise ValueError("Invalid dimensions")
    if v.shape != (len(u), u.shape[1], u.shape[1]) or w.shape != v.shape:
        raise ValueError("One square matrix required per molecule")
    if any(not np.isfinite(x).all() for x in (u, v, w, a)):
        raise ValueError("Invalid scores")
    return u, v, w, a


class Order:
    def __init__(self, library):
        self._lib = ct.CDLL(str(library))
        self._fun = self._lib.pair_orders
        self._fun.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
        self._fun.restype = ct.c_int

    def __call__(self, one, two, c, coefficients):
        x, y, z, a = _check(one, two, c, coefficients)
        n, k = x.shape
        out = np.empty((n, len(a), k), dtype="u1")
        if self._fun(n, k, len(a), *(t.ctypes.data for t in (x, y, z, a, out))):
            raise ArithmeticError("Subset optimizer failed")
        return out


def plain(one, two, c, coefficients):
    """Reference solver. Each DP state is the subset placed so far."""
    x, y, z, a = _check(one, two, c, coefficients)
    n, k = x.shape
    result = np.empty((n, len(a), k), dtype="u1")
    for row in range(n):
        best = np.zeros((1 << k, len(a)))
        trace = np.zeros_like(best, dtype="u1")
        for mask in range(1, 1 << k):
            prefix = [j for j in range(k) if mask & (1 << j)]
            for step, target in enumerate(reversed(prefix)):
                left = mask ^ (1 << target)
                prior = [j for j in prefix if j != target]
                ap = (x[row, target] + y[row, prior, target].sum()) / len(prefix)
                gain = z[row, prior, target].sum()
                value = best[left] + ap + a * gain
                take = (step == 0) | (value > best[mask] + 1.0e-13)
                trace[mask, take] = target
                best[mask, take] = value[take]
        for t in range(len(a)):
            mask = (1 << k) - 1
            for r in range(k - 1, -1, -1):
                j = int(trace[mask, t])
                result[row, t, r] = j
                mask ^= 1 << j
    return result
