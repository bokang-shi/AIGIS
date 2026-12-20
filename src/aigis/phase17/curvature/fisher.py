"""Profile a logistic response intercept for every reference vertex."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..cycles.circulation import basis
from .projected import Additive


class Profiled:
    """One Fisher scoring step evaluated on a common set of response margins.

    left and right must label disjoint vertex sets. Only include mutable
    edges of the measured graph. No score uses another query row.
    """

    def __init__(self, left, right, outcome, batch=256, *, floor=0.0):
        a = np.asarray(left)
        b = np.asarray(right)
        y = np.asarray(outcome, dtype=np.float64)
        if not len(a) or a.ndim != 1 or b.shape != a.shape or y.shape != a.shape:
            raise ValueError("Supply a finite response on each mutable edge")
        self.graph = Additive(a, b)
        self.p = self.graph.logistic(y)
        self.N = basis(a, b)
        self.y = y
        self.batch = int(batch)
        if self.batch < 1 or not self.N.shape[1]:
            raise ValueError("Empty cycle space or invalid batch size")
        self.floor = float(floor)
        if not 0.0 <= self.floor <= 0.25:
            raise ValueError("Invalid variance floor")
        if self.floor == 0.0 and (np.any(self.p <= 0.0) or np.any(self.p >= 1.0)):
            raise ArithmeticError("A finite additive baseline is required")

    def validate(self, y):
        Y = np.asarray(y)
        if Y.ndim == 1:
            Y = Y[:, None]
        if (
            Y.ndim != 2
            or not Y.shape[1]
            or len(Y) != len(self.y)
            or not np.isin(Y, [0, 1]).all()
        ):
            raise ValueError("Misaligned outcome axis")
        for z in Y.T:
            if self.graph.marginal_error(z - self.y) > 0.000001:
                raise ValueError("A control changed one or more activity margins")
        return Y

    def normal(self, gram):
        G = np.asarray(gram)
        N = self.N
        if G.shape != (N.shape[0], N.shape[0]) or not np.isfinite(G).all():
            raise ValueError("Invalid edge Gram matrix")
        return N.T @ (N.T @ G).T

    def run(self, normal, query, labels, strength=1.0, ridge=0.125):
        """Return raw and precision-normalised responses in baseline score units."""
        if not np.isfinite(ridge) or ridge <= 0 or not 0.0 <= strength <= 1.0:
            raise ValueError("Check regularisation and curvature")
        Y = self.validate(labels)
        N = self.N
        # Precision terms for nearly deterministic rows can be large.
        H = np.asarray(normal, dtype=np.float64)
        q = np.asarray(query)
        if (
            q.ndim != 2
            or q.shape[1] != len(Y)
            or H.shape != (N.shape[1], N.shape[1])
            or not np.isfinite(q).all()
            or not np.isfinite(H).all()
        ):
            raise ValueError("Check equation dimensions")
        p = self.p
        w = 0.25 * (1.0 - strength) + strength * np.maximum(self.floor, p * (1.0 - p))
        diag = np.asarray(1.0 / w, dtype=H.dtype)
        weighted = N.multiply(diag[:, None])
        gram = (N.T @ weighted).toarray()
        gram *= ridge
        gram += H
        L = cho_factor(gram.T, lower=True, check_finite=False, overwrite_a=True)
        response = 0.5 * (1.0 - strength) + strength * p
        rhs = weighted.T @ (Y - response[:, None]).astype(H.dtype)
        theta = cho_solve(L, rhs, check_finite=False)
        eff = N @ theta
        residual = eff[:, 0]
        if not np.isfinite(eff).all() or self.graph.marginal_error(residual) > 1e-2:
            raise ArithmeticError("Sums at a vertex were not zero")
        logit = q @ eff
        var = np.zeros(len(q))
        for first in range(0, len(q), self.batch):
            part = slice(first, first + self.batch)
            a = N @ cho_solve(L, N.T @ q[part].T, check_finite=False)
            var[part] = np.einsum("i,ij,ij->j", diag, a, a)
        sd = np.sqrt(var.clip(0.0))
        return {
            "raw": 0.25 * logit,
            "unit": 0.5 * logit / sd.clip(1.0e-6)[:, None],
            "spread": 0.5 * sd,
            "error": self.graph.marginal_error(residual),
        }
