"""Kernel transfer of responses that cannot be explained by additive margins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

from .circulation import basis, oriented


@dataclass(frozen=True)
class Support:
    """Changing an outcome outside these rows would change an observed margin."""

    rows: np.ndarray
    left: np.ndarray
    right: np.ndarray
    y: np.ndarray

    @classmethod
    def prepare(cls, ligand, protein, active):
        """Use unique assayed pairs, retaining the first of identical duplicates."""
        d, t, y = (np.asarray(v) for v in (ligand, protein, active))
        if y.ndim != 1 or not y.size or y.shape != d.shape or y.shape != t.shape:
            raise ValueError("Expected parallel nonempty vectors")
        for v in (d, t):
            if v.dtype.kind not in "iu" or v.min() < 0:
                raise ValueError("Expected nonnegative integer indices")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Expected binary responses")
        _, ids, raw = np.unique(
            np.column_stack((d, t)), axis=0, return_index=True, return_inverse=True
        )
        if not np.array_equal(y, y[ids[raw.reshape(-1)]]):
            raise ValueError("Resolve conflicting measurements before fitting")
        ids.sort()
        _, _, keep = oriented(d[ids], t[ids], y[ids])
        rows = ids[keep]
        return cls(rows, d[rows], t[rows], y[rows].astype(np.int32))


def _kernel(matrix, entity):
    k = np.asarray(matrix)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or len(k) <= int(entity.max()):
        raise ValueError("Kernel does not cover its training indices")
    ids, edge = np.unique(entity, return_inverse=True)
    h = np.asarray(k[np.ix_(ids, ids)], dtype=np.float32)
    if not np.isfinite(h).all() or not np.allclose(h, h.T, atol=1e-5):
        raise ValueError("Training kernels must be finite and symmetric")
    return h, ids, edge.reshape(-1)


@dataclass(frozen=True)
class _Axis:
    ids: np.ndarray
    positions: np.ndarray
    centre: np.ndarray
    size: int

    def select(self, query):
        if query.ndim != 2 or query.shape[1] != self.size:
            raise ValueError("Query columns must align with the training kernel")
        cross = np.asarray(query[:, self.ids], np.float32) - self.centre
        if not np.isfinite(cross).all():
            raise ValueError("Invalid query similarity")
        cross -= cross.mean(1, keepdims=True)
        return cross[:, self.positions]


@dataclass(frozen=True)
class Estimate:
    """The unit score is a signed ranking value, not a probability."""

    raw: np.ndarray
    sensitivity: np.ndarray
    unit: np.ndarray


@dataclass(frozen=True)
class CycleModel:
    """A response contrast trained on two positive-semidefinite kernels."""

    support: Support
    ligand: _Axis
    protein: _Axis
    null_basis: csr_matrix
    factor: tuple
    weights: np.ndarray

    @classmethod
    def fit(cls, support, ligand_kernel, protein_kernel, *, ridge=0.5):
        """Constrain donor weights at each ligand and protein to sum to zero."""
        if not len(support.rows):
            raise ValueError("No alternating cycles in the training graph")
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("Ridge must be positive and finite")
        d, ids_d, a = _kernel(ligand_kernel, support.left)
        t, ids_t, b = _kernel(protein_kernel, support.right)
        N = basis(a, b + len(ids_d))
        if not N.shape[1]:
            raise ValueError("No interaction subspace")
        gram = d[np.ix_(a, a)]
        gram *= t[np.ix_(b, b)]
        projected = N.T @ (N.T @ gram).T + ridge * (N.T @ N).toarray()
        chol = cho_factor((projected + projected.T) * 0.5, lower=True)
        weight = N @ cho_solve(chol, N.T @ support.y.astype("f"))
        return cls(
            support,
            _Axis(ids_d, a, d.mean(0), len(ligand_kernel)),
            _Axis(ids_t, b, t.mean(0), len(protein_kernel)),
            N,
            chol,
            weight,
        )

    def evaluate(
        self, ligand_similarity, protein_similarity, *, batch=256, controls=None
    ):
        """Score corresponding rows in fixed column order.

        Optional controls are alternate binary labels on the retained rows
        with dimensions [retained edges, draws]. When supplied, output columns
        hold the actual model first and then each of these matched controls.
        """
        d = np.asarray(ligand_similarity)
        t = np.asarray(protein_similarity)
        if d.ndim != 2 or t.ndim != 2 or len(d) != len(t) or batch < 1:
            raise ValueError("Expected aligned rows and positive batch size")
        N = self.null_basis
        weights = self.weights[:, None]
        if controls is not None:
            labels = np.asarray(controls)
            if (
                labels.ndim != 2
                or len(labels) != len(weights)
                or not np.isin(labels, [0, 1]).all()
            ):
                raise ValueError("Invalid control labels")
            for idx in (self.ligand.positions, self.protein.positions):
                target = np.bincount(idx, self.support.y)
                for trial in labels.T:
                    if not np.array_equal(np.bincount(idx, trial), target):
                        raise ValueError("Controls must preserve both response margins")
            extra = N @ cho_solve(self.factor, N.T @ labels.astype(np.float32))
            weights = np.column_stack((self.weights, extra))
        pred = np.empty((len(d), weights.shape[1]), np.float32)
        variance = np.empty(len(d))
        for s in range(0, len(d), batch):
            z = slice(s, s + batch)
            q = self.ligand.select(d[z]) * self.protein.select(t[z])
            pred[z] = q @ weights
            coeff = N @ cho_solve(self.factor, N.T @ q.T)
            variance[z] = np.einsum("ij,ij->j", coeff, coeff)
        scale = np.sqrt(np.maximum(0.0, variance))
        denom = scale.clip(1.0e-5)
        if controls is None:
            return Estimate(pred[:, 0], scale, pred[:, 0] / denom)
        return Estimate(pred, scale, pred / denom[:, None])
