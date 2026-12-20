"""Local matched dose contrasts involving measured target pairs.

A panel is an exact donor, study, assay type and endpoint combination. Every
retained observation is a direct active (+1) or weak (-1) result. Unknown
targets supply neither votes nor losses. There is no query measurement input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


def potential(votes, *, regularization=0.25, updates=4):
    """Return a regularized Bradley-Terry potential over a batch of slates.

    The penalty on the absolute logits defines zero for disconnected targets.
    Each Newton update solves a positive definite weighted graph Laplacian.
    """
    if votes.ndim != 3 or votes.shape[1] != votes.shape[2] or regularization <= 0:
        raise ValueError("Expected directed pair weights and positive regularization")
    if np.any(votes < 0) or not np.isfinite(votes).all():
        raise ValueError("Use nonnegative directed counts")
    if np.any(votes.diagonal(axis1=1, axis2=2) != 0):
        raise ValueError("A target cannot win against itself")
    rows, width, _ = votes.shape
    z = np.zeros((rows, width))
    degree = votes + votes.transpose(0, 2, 1)
    loc = np.arange(width)
    for _ in range(updates):
        p = expit(z[:, :, None] - z[:, None, :])
        g = (votes - degree * p).sum(2) - regularization * z
        h = degree * p * (1.0 - p)
        lap = -h
        lap[:, loc, loc] = h.sum(2) + regularization
        step = np.linalg.solve(lap, g[:, :, None])[:, :, 0]
        z += step
    if not np.isfinite(z).all():
        raise ArithmeticError("Unstable pair potential")
    return z


def incidence(evidence, number, targets):
    d = evidence["donor"]
    if not d.size or np.any(np.diff(d) < 0) or d.min() < 0 or d.max() >= number:
        raise ValueError("Donor index")
    if not np.all(np.abs(evidence["label"]) == 1):
        raise ValueError("Unmeasured records")
    t = evidence["target"]
    if t.min() < 0 or t.max() >= targets:
        raise ValueError("Target index")
    edges = np.r_[0, np.cumsum(np.bincount(d, minlength=number))]
    boundary = np.zeros(len(d), bool)
    boundary[0] = True
    for key in ("donor", "doc", "kind", "endpoint"):
        boundary[1:] |= np.diff(evidence[key]) != 0
    address = boundary.cumsum().astype("i4") - 1
    starts = np.flatnonzero(boundary)
    if np.any((np.diff(t) <= 0) & ~boundary[1:]):
        raise ValueError("Repeated panel target or incorrect order")
    positive = np.add.reduceat((evidence["label"] > 0).astype("i4"), starts)
    negative = np.diff(np.r_[starts, len(d)]) - positive
    radius = 1.0 / np.sqrt(np.maximum(positive * negative, 1.0))
    return edges, address, radius


def expand(sizes):
    """Map repeated counts to unit index and position within that unit."""
    owner = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.arange(len(owner)) - (np.cumsum(sizes) - sizes)[owner]
    return owner, pos


def rate(correct, wrong):
    return np.divide(
        correct, correct + wrong, out=np.zeros_like(correct), where=(correct + wrong) > 0.0
    )


@dataclass
class LocalResponses:
    evidence: dict
    compounds: int
    targets: int

    def __post_init__(self):
        self.edges, self.ix, self.radius = incidence(
            self.evidence, self.compounds, self.targets
        )

    def collect(self, donors, similarity, ids, *, sharpness=16.0, centre=0.70):
        """Collect matched directional votes and independent sign counts."""
        b, k = ids.shape
        if len(donors) != b or donors.shape != similarity.shape:
            raise ValueError("Missing donor scores")
        if (
            ids.min() < 0
            or ids.max() >= self.targets
            or donors.min() < 0
            or donors.max() >= self.compounds
        ):
            raise ValueError("Unrecognised donor or target")
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise ValueError("Candidate IDs must be unique inside a query")
        if np.any(np.diff(np.sort(donors, axis=1), axis=1) == 0):
            raise ValueError("Donor IDs must be unique inside a query")
        if not np.isfinite(similarity).all() or np.any(
            (similarity < 0) | (similarity > 1.0001)
        ):
            raise ValueError("Invalid molecular similarity")
        lookup = np.full((b, self.targets), -1, "i4")
        lookup[np.arange(b)[:, None], ids] = np.arange(k)
        selected = donors.ravel()
        begin = self.edges[selected]
        width = self.edges[selected + 1] - begin
        query, target = expand(width)
        event = begin[query] + target
        q = query // donors.shape[1]
        col = lookup[q, self.evidence["target"][event]]
        known = col >= 0
        q, col, query, event = q[known], col[known], query[known], event[known]
        labels = self.evidence["label"][event]
        chemistry = np.exp(
            np.minimum(0.0, sharpness * (similarity.ravel().astype("d") - centre))
        )
        hit = labels > 0

        def support(mask):
            flat = q[mask] * k + col[mask]
            return np.bincount(flat, weights=chemistry[query[mask]], minlength=b * k).reshape(
                b, k
            )

        # The two orientations share an exact molecular, publication and
        # assay panel. Uncompared endpoints cannot contribute to either one.
        n = len(event)
        tokens = self.ix[event]
        start = (
            np.flatnonzero(np.r_[True, (query[1:] != query[:-1]) | (tokens[1:] != tokens[:-1])])
            if n
            else np.array([], int)
        )
        yes = np.add.reduceat(hit.astype("i4"), start)
        no = np.diff(np.r_[start, n]) - yes
        slot, position = expand(yes * no)
        yi = np.r_[0, np.cumsum(yes)][slot] + position // no[slot]
        ni = np.r_[0, np.cumsum(no)][slot] + position % no[slot]
        left = np.flatnonzero(hit)[yi]
        right = np.flatnonzero(~hit)[ni]
        if not (
            np.array_equal(tokens[left], tokens[right])
            and np.array_equal(query[left], query[right])
        ):
            raise ArithmeticError("Pairs crossed donor panels")
        cell = (q[left] * k + col[left]) * k + col[right]

        def pair(weight):
            return (
                np.bincount(cell, weights=weight, minlength=b * k * k)
                .astype("d")
                .reshape(b, k, k)
            )

        width = self.radius[tokens[left]]
        strength = chemistry[query[left]]
        return support(hit), support(~hit), pair(width * strength), pair(width)

    def scores(self, donors, similarity, ids):
        a, w, v, n = self.collect(donors, similarity, ids)
        reverse = n.transpose(0, 2, 1)
        mass = v + v.transpose(0, 2, 1)
        both = (n > 0) & (reverse > 0)
        unconditional = rate(n, reverse) * mass
        rhs = np.concatenate([v, unconditional])
        actual, average = np.split(potential(rhs), 2)
        # A matched control assigns the same effective pair support using the
        # unweighted orientation of the nearby reference panel. The difference
        # isolates how much chemical distance changes a preference direction.
        return {
            "visible": np.log1p(a + w),
            "positive": np.log1p(a),
            "negative": np.log1p(w),
            "signed": np.log1p(a) - np.log1p(w),
            "direct": actual,
            "population": average,
            "residual": actual - average,
            "opposite": (both * mass).sum(2),
            "aligned": mass.sum(2),
        }
