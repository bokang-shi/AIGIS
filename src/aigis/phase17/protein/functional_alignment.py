"""Estimate how protein annotations predict transfer of molecular evidence.

Inputs are arrays supplied by the caller. Fit the link rule on episodes of
pseudo-recipients from the training split, then compile the molecular head
for an arbitrary recipient from its annotations and the fitted donor heads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax

VIEWS = (
    "seq",
    "esm",
    "mf",
    "family",
    "pathway",
    "physical",
    "function",
    "process",
    "location",
    "path",
    "raw_function",
    "raw_process",
    "raw_location",
    "curated",
    "curated_near",
    "expression",
    "expression_near",
    "contact",
    "contact_near",
)
ALIGN = ("seq", "esm", "function", "process", "location", "path", "curated_near")


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def _check(x, dims):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != dims or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a non-empty finite array of the specified rank.")
    return a


def _integer(x):
    x = np.asarray(x)
    if x.ndim != 1 or not np.issubdtype(x.dtype, np.integer) or np.any(x < 0):
        raise ValueError("Indices must be nonnegative integers.")
    return x.astype(np.int64, copy=False)


def prototypes(ligands, ligand_id, protein_id, active, study, endpoint, n_donors):
    """Reduce observed ligands to one unit vector per donor protein.

    The observation table excludes unknown pairs. Grouping is by paper,
    measurement endpoint and donor. Endpoint must be encoded as 0 or 1.
    """
    x = _check(ligands, 2)
    i, j, doc, e = map(_integer, (ligand_id, protein_id, study, endpoint))
    y = _check(active, 1)
    if any(z.shape != i.shape for z in (j, doc, e, y)):
        raise ValueError("Supply equal length observation columns.")
    if (
        n_donors <= 0
        or i.max() >= len(x)
        or j.max() >= n_donors
        or e.max() > 1
        or not np.isin(y, [0.0, 1.0]).all()
    ):
        raise ValueError("Out-of-range observation or nonbinary label.")
    unit = (doc * 2 + e) * n_donors + j
    _, idx, count = np.unique(unit, return_inverse=True, return_counts=True)
    weight = np.bincount(i)[i] ** (-0.25) * count[idx.ravel()] ** (-0.4)
    mass = (weight * (0.5 + 0.5 * y)).astype(np.float32)
    evidence = csr_matrix((mass, (j, i)), shape=(n_donors, len(x)))
    return _unit(evidence @ x)


def alignment_target(transfer, reference, donor, membership):
    """Training-only supervision from active pseudo-recipients.

    transfer and reference contain unit chemistry rows. membership has one row
    per pseudo-recipient, one column per transfer ligand, with nonnegative
    weights only for recorded active observations. Exclude receptors with no
    eligible actives from the alignment regression.
    """
    v, u, heads = (_check(a, 2) for a in (transfer, reference, donor))
    x = csr_matrix(membership, dtype=np.float32)
    if (
        x.shape[1] != len(v)
        or np.any(x.data < 0)
        or not np.isfinite(x.data).all()
        or len({u.shape[1], v.shape[1], heads.shape[1]}) != 1
    ):
        raise ValueError("Incompatible training episode.")
    total = x.sum(axis=1).A.ravel()
    if (total <= 0).any():
        raise ValueError("Exclude rows without observed actives.")
    m = x.multiply(1.0 / total[:, None]).tocsr()
    matrix = u @ heads.T
    return (m @ v @ heads.T - matrix.mean(0)) / np.maximum(matrix.std(0), 0.035)


def matrices(views, donor, measured, active):
    """Per-link design and per-recipient descriptors, in canonical view order.

    Execute in batches of recipients as needed. Leave-one-donor-out chemical
    consistency is computed analytically, excluding the edge being evaluated.
    """
    x = _check(donor, 2)
    n, a = (_check(z, 1) for z in (measured, active))
    if (
        len(n) != len(x)
        or n.shape != a.shape
        or np.any(n <= 0)
        or np.any(a < 0)
        or np.any(a > n)
    ):
        raise ValueError("Measured and active counts must agree with the donor set.")
    shape = (len(views["seq"]), len(x))
    edge, summary = [], []
    for key in VIEWS:
        v = _check(views[key], 2)
        if v.shape != shape:
            raise ValueError(f"Inconsistent donor alignment in {key}.")
        edge.append(v)
        if key in ALIGN:
            residual = v - v.mean(1, keepdims=True)
            sd = np.maximum(v.std(1, keepdims=True), 0.004)
            edge.append((residual / sd).clip(-6.0, 20.0))
            p = residual.clip(0.0)
            p /= np.maximum(p.sum(1, keepdims=True), 1.0e-6)
            pooled = p @ x
            weighted_norm = p * np.square(x).sum(1)[None, :]
            agreement = pooled @ x.T - weighted_norm
            denom = np.square(pooled).sum(1)[:, None] - p * (
                2.0 * agreement + weighted_norm
            )
            edge.append(agreement / np.sqrt(np.maximum(denom, 1.0e-5)))
        if not key.startswith("raw_"):
            positive = v.clip(0.0)
            amount = positive.sum(1).clip(0.01)
            summary.extend(
                [
                    v.max(1),
                    np.log1p(100.0 * positive.mean(1)),
                    ((v @ np.log1p(n)) / amount).clip(-10.0, 10.0),
                    np.log1p(positive @ n),
                    np.log1p(positive @ np.minimum(a, n - a)),
                ]
            )
    for value in (np.log1p(n), (a + 2.0) / (n + 4.0)):
        edge.append(np.broadcast_to(value, shape))
    return np.stack(edge, axis=2), np.column_stack(summary)


def regression(features, target, *, weight=None, penalty=0.05, minimum=0.001):
    """Weighted, centered ridge. Return raw coefficients and intercept."""
    z = np.asarray(_check(features, 2), dtype=np.float64)
    y = np.asarray(_check(target, 1), dtype=np.float64)
    w = np.ones(len(y)) if weight is None else _check(weight, 1).astype(np.float64)
    if (
        len(y) != len(z)
        or len(w) != len(y)
        or w.min() < 0
        or not w.sum()
        or penalty <= 0
        or minimum <= 0
    ):
        raise ValueError("Invalid regression weights, shape or penalty.")
    w /= w.sum()
    center = w @ z
    z -= center
    scale = np.maximum(np.sqrt(w @ (z * z)), minimum)
    z /= scale
    actual = w @ y
    normal = z.T @ (w[:, None] * z) + penalty * np.eye(z.shape[1])
    beta = np.linalg.solve(normal, z.T @ (w * (y - actual))) / scale
    return beta.astype(np.float32), float(actual - center @ beta)


def projection(edge, beta, temperature=0.5):
    """Shared distribution over historical donors, centered on a uniform donor."""
    x, b = _check(edge, 3), _check(beta, 1)
    if x.shape[-1] != len(b) or not temperature > 0:
        raise ValueError("Incompatible weights or nonpositive temperature.")
    score = x @ b
    score -= score.mean(1, keepdims=True)
    score /= np.maximum(score.std(1, keepdims=True), 1.0e-6)
    probability = softmax(score.clip(-7.0, 7.0) / temperature, axis=1)
    return probability - 1.0 / probability.shape[1]


@dataclass(frozen=True)
class ReferenceScale:
    """Fixed reference statistics. Do not refit these for individual queries."""

    head_ratio: float
    location: float
    spread: float

    @classmethod
    def fit(cls, reference, inferred, bias):
        head = _check(reference, 2)
        estimate = _check(inferred, 2)
        prior = _check(bias, 1)
        if head.shape != estimate.shape or len(prior) != len(head):
            raise ValueError("Use aligned reference receptors.")
        ratio = float(np.linalg.norm(head) / max(1.0e-6, np.linalg.norm(estimate)))
        return cls(ratio, float(prior.mean()), max(float(prior.std()), 0.05))

    def compile(self, inferred, propensity, *, coefficient=0.55, offset=0.7):
        """Return molecular readout and additive offset for each new receptor."""
        x, p = _check(inferred, 2), _check(propensity, 1)
        if len(p) != len(x) or self.spread <= 0:
            raise ValueError("Incompatible receptor propensity.")
        head = x * (coefficient * self.head_ratio)
        prior = offset * ((p - self.location) / self.spread).clip(-3.0, 3.0)
        return head, prior


def strongest(centered, width=42):
    """Return sparse positive donor weights from the centered projection."""
    p = _check(centered, 2)
    k = min(int(width), p.shape[1])
    if k < 1:
        raise ValueError("Donor budget must be positive.")
    uncentered = p + 1.0 / p.shape[1]
    if np.min(uncentered) < -1.0e-6 or not np.allclose(
        uncentered.sum(1), 1.0, atol=1.0e-5
    ):
        raise ValueError("Expected centered unit-mass rows.")
    # A stable tie break depends only on the frozen order of historical donors.
    index = np.argsort(-uncentered, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(uncentered, index, axis=1).clip(0.0)
    selected /= selected.sum(1, keepdims=True)
    return csr_matrix(
        (selected.ravel(), index.ravel(), np.arange(len(p) + 1) * k), shape=p.shape
    )


def conditional_vote(weights, response, *, beta=0.5):
    """Project measured-response scores onto new proteins, separately per ligand.

    Given a normalized nonnegative weight matrix A, the scalar score for a
    recipient is log(sum_d A[d] exp(beta * response[d]))) / beta. This
    smoothly reassigns weight to relevant donors for this individual query.
    A zero beta gives the ordinary weighted average.
    """
    x = _check(response, 2)
    a = csr_matrix(weights, dtype=np.float32)
    if (
        a.shape[1] != x.shape[1]
        or not np.isfinite(a.data).all()
        or a.data.min(initial=0.0) < 0.0
        or not np.allclose(a.sum(1), 1.0, atol=1.0e-5)
        or not np.isfinite(beta)
    ):
        raise ValueError("Use normalized, nonnegative donor weights.")
    if abs(beta) < 1.0e-6:
        return (a @ x.T).T
    anchor = x.max(1, keepdims=True) if beta > 0.0 else x.min(1, keepdims=True)
    z = np.exp(np.clip(beta * (x - anchor), -50.0, 0.0))
    return anchor + np.log(np.maximum((a @ z.T).T, 1.0e-25)) / beta
