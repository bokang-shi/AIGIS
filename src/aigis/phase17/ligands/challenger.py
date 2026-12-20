"""Target exchange with exact conditional set likelihood.

Evaluation picks a fixed number of targets. Training conditions on how
many candidate positives were recorded for each reference ligand, which
cancels any unknown query-specific intercept. At prediction the count is
unknown and unnecessary. Every incoming target must beat an incumbent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def conditional_marginals(score, available, totals):
    """Singleton probabilities via a polynomial and its exact reverse derivative."""
    if score.ndim != 2 or score.shape != available.shape or available.dtype != bool:
        raise ValueError("Need aligned scores and eligible positions")
    n, m = score.shape
    if m > 48 or totals.shape != (n,) or totals.dtype.kind not in "iu":
        raise ValueError("Check group sizes")
    lengths = available.sum(1)
    if np.any(totals < 0) or np.any(totals > lengths) or not np.isfinite(score).all():
        raise ValueError("Invalid observed size or candidate logit")
    # Complement when the number of holes is smaller. Centring stabilises
    # the polynomial without changing the fixed-cardinality distribution.
    flip = totals * 2 > lengths
    t = np.where(flip, lengths - totals, totals).astype("i4")
    v = np.where(flip[:, None], -score, score).astype("d")
    v -= (
        np.where(available, v, 0.0).sum(1, keepdims=True)
        / np.maximum(lengths, 1)[:, None]
    )
    coeff = np.where(available, np.exp(np.clip(v, -24.0, 24.0)), 0.0).T.copy()
    limit = int(np.max(t, initial=0))
    forward = np.zeros((m + 1, limit + 1, n))
    forward[0, 0] = 1.0
    for i in range(m):
        forward[i + 1] = forward[i]
        forward[i + 1, 1:] += coeff[i] * forward[i, :-1]
    row = np.arange(n)
    partition = forward[m, t, row]
    if not np.all(partition > 0.0) or not np.isfinite(partition).all():
        raise FloatingPointError("Degenerate conditional partition")
    back = np.zeros((limit + 1, n))
    back[t, row] = 1.0 / partition
    answer = np.zeros((n, m))
    for i in range(m - 1, -1, -1):
        answer[:, i] = coeff[i] * (forward[i, :-1] * back[1:]).sum(0)
        back[:-1] += back[1:] * coeff[i]
    output = np.where(flip[:, None], available - answer, answer)
    return output.clip(0.0, 1.0)


def conditional_derivatives(score, membership, available):
    """Exact gradient and Hessian diagonal for the label-set likelihood."""
    if score.shape != membership.shape or not np.all(np.isin(membership, [0, 1])):
        raise ValueError("Use aligned binary reference memberships")
    z = membership * available
    totals = z.sum(1).astype("i4")
    p = conditional_marginals(score, available, totals)
    return p - z, p * (1.0 - p)


def outside(ids, nominated, count):
    """Get a fixed set of external candidates, all missing from the original slate."""
    if ids.ndim != 2 or nominated.ndim != 2 or len(ids) != len(nominated) or count < 1:
        raise ValueError("Invalid nomination matrices")
    result = np.empty((len(ids), count), dtype=nominated.dtype)
    if np.any(np.diff(np.sort(nominated, 1), axis=1) == 0):
        raise ValueError("Candidate nominations must be distinct")
    for start in range(0, len(ids), 192):
        sl = slice(start, start + 192)
        free = ~(nominated[sl, :, None] == ids[sl, None, :]).any(2)
        if np.any(free.sum(1) < count):
            raise ValueError("Insufficient outside nominations")
        result[sl] = nominated[sl][free & (np.cumsum(free, 1) <= count)].reshape(
            -1, count
        )
    return result


@dataclass(frozen=True)
class Exchanges:
    """Retain the leading prefix and any protected members in the tail."""

    incumbent: np.ndarray
    entrants: np.ndarray
    protect: np.ndarray
    prefix: int = 5

    def __post_init__(self):
        if (
            self.incumbent.ndim != 2
            or self.entrants.ndim != 2
            or len(self.incumbent) != len(self.entrants)
        ):
            raise ValueError("One row per molecule required")
        if (
            not 0 <= self.prefix < self.incumbent.shape[1]
            or self.protect.shape != self.incumbent.shape
            or self.protect.dtype != bool
        ):
            raise ValueError("Check prefix and anchors")
        ids = np.column_stack([self.incumbent, self.entrants])
        if (
            ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
        ):
            raise ValueError("Distinct nonnegative integer candidates required")

    @property
    def roster(self):
        return np.column_stack([self.incumbent[:, self.prefix :], self.entrants])

    @property
    def available(self):
        return np.column_stack(
            [~self.protect[:, self.prefix :], np.ones_like(self.entrants, bool)]
        )

    def exchange(self, score, *, cost=0.0, maximum=None):
        """Replace only the weakest eligible members. Preserve all other ranks."""
        m = self.incumbent.shape[1] - self.prefix
        n = len(self.incumbent)
        if score.shape != self.roster.shape or not np.isfinite(score).all():
            raise ValueError("Wrong number of utility scores")
        limit = min(m, self.entrants.shape[1])
        if maximum is not None:
            limit = min(limit, maximum)
        if cost < 0 or limit < 0:
            raise ValueError("Use nonnegative limits")
        old = np.where(self.available[:, :m], score[:, :m], np.inf)
        new = score[:, m:]
        replace = m - 1 - np.argsort(old[:, ::-1], axis=1, kind="stable")[:, :limit]
        acquire = np.argsort(-new, axis=1, kind="stable")[:, :limit]
        i = np.arange(n)[:, None]
        eligible = new[i, acquire] > old[i, replace] + cost
        # Strongest entrant occupies the earliest freed rank.
        slot = np.sort(np.where(eligible, replace, m), axis=1)
        chosen = slot < m
        out = self.incumbent.copy()
        r, c = np.nonzero(chosen)
        out[r, self.prefix + slot[r, c]] = self.entrants[r, acquire[r, c]]
        return out
