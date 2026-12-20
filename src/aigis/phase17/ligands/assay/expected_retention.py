"""Optimise expected per-molecule class recall at a fixed shortlist size.

Each column is a candidate. An entry is the marginal probability that a
particular sign occurs in at least one measured record for that candidate.
The working model assumes independent candidates for each sign. A target
may have both signs across studies. Nothing requires the two signs to be
independent of one another.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=16)
def _integrator(width):
    x, w = np.polynomial.legendre.leggauss((width + 1) // 2)
    return ((x + 1.0) * 0.5).reshape(1, -1, 1), (w * 0.5).reshape(1, -1, 1)


def contributions(probability, *, batch=256):
    """Expected contribution of each candidate to per-query class recall.

    For Bernoulli indicators X and N=sum(X), candidate i contributes X_i/N
    when N>0 and zero otherwise. Take expectations by integrating the
    probability generating function of N-X_i over [0,1] and multiplying
    by P(X_i=1). Gaussian quadrature is exact here up to rounding since
    the degree of the integrand is at most the number of candidates minus one.
    """
    p = np.asarray(probability, dtype=float)
    if p.ndim != 2 or not p.size or not isinstance(batch, int) or batch < 1:
        raise ValueError(
            "Expected a nonempty probability matrix and positive batch size"
        )
    if not np.isfinite(p).all() or not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("Probabilities must lie in [0, 1]")
    x, w = _integrator(p.shape[1])
    result = np.empty_like(p)
    for lo in range(0, len(p), batch):
        s = slice(lo, lo + batch)
        blocks = 1.0 - x * p[s, None, :]
        leave_one = (w * blocks.prod(2, keepdims=True)) / blocks
        result[s] = p[s] * leave_one.sum(axis=1)
    if not np.allclose(
        result.sum(1), 1.0 - (1.0 - p).prod(1), atol=1.0e-11, rtol=1.0e-10
    ):
        raise ArithmeticError("Class probabilities did not conserve mass")
    return result


def difference(active, weak, penalty):
    """Distinguish per-molecule recall from the *number* of observed hits.

    The penalty is a preselected cost in units of marginal active utility.
    To weight the two macro recalls equally, the population ratio of
    active-bearing molecules to weak-bearing molecules can be estimated on
    training data. Use neither counts nor exposures from evaluation labels.
    """
    a = np.asarray(active, dtype=float)
    w = np.asarray(weak, dtype=float)
    if a.shape != w.shape or not np.isfinite(penalty) or penalty < 0.0:
        raise ValueError("Align class estimates and supply a nonnegative cost")
    return contributions(a) - penalty * contributions(w)
