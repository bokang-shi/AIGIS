"""Transfer ligand annotations by a shared biological donor field."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def memberships(n_compounds, n_targets, compound, target):
    """Construct exposure or positive indexes with unit length per compound row."""
    compound = np.asarray(compound)
    target = np.asarray(target)
    if compound.ndim != 1 or target.shape != compound.shape or len(compound) == 0:
        raise ValueError("One observed compound and target per row is required")
    if not np.issubdtype(compound.dtype, np.integer) or not np.issubdtype(
        target.dtype, np.integer
    ):
        raise ValueError("Compound and target identifiers must be integral")
    x = csr_matrix(
        (np.ones(len(compound), "f"), (compound, target)),
        shape=(n_compounds, n_targets),
    )
    x.data[:] = 1.0
    degree = np.maximum(1.0, np.asarray(x.sum(1)).ravel())
    return x.multiply(1.0 / np.sqrt(degree[:, None])).tocsr()


def evidence(indices, similarities, annotations, concentration=22.0):
    """Similarity-weighted votes. Return a sparse query by donor matrix."""
    j = np.asarray(indices)
    s = np.asarray(similarities, dtype="f")
    if j.shape != s.shape or j.ndim != 2 or j.shape[1] == 0 or not np.isfinite(s).all():
        raise ValueError("Expected one finite similarity per neighbour")
    if (
        not np.issubdtype(j.dtype, np.integer)
        or np.any(j < 0)
        or np.any(j >= annotations.shape[0])
    ):
        raise ValueError("Neighbour identifiers are outside the historical library")
    weights = np.exp(concentration * (s - s.max(1, keepdims=True)))
    weights /= weights.sum(1, keepdims=True)
    n, k = weights.shape
    row = np.arange(n + 1, dtype="i8") * k
    return (
        csr_matrix((weights.ravel(), j.ravel(), row), shape=(n, annotations.shape[0]))
        @ annotations
    )


def log_lift(votes, projection, prior=None, base=0.05):
    """Project historical votes to targets. Optionally divide by a smoothed donor prior.

    With a uniform prior this is log(1 + v / base). A supplied nonnegative
    prior gives log(1 + v / sqrt(base**2 + prior)). It bounds the increase
    on thinly supported receptors and discounts evidence on common donors.
    """
    if votes.shape[1] != projection.shape[1] or base <= 0:
        raise ValueError("Invalid donor axis or scale")
    y = votes @ projection.T
    if prior is None:
        return np.log1p(y / base)
    p = np.asarray(prior, dtype="f")
    if p.shape != (projection.shape[0],) or np.any(p < 0):
        raise ValueError("One prior per recipient")
    return np.log1p(y / np.sqrt(base**2 + p))
