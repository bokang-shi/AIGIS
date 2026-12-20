"""Profile nuisance margins and fit a joint kernel logistic model.

All supplied endpoint labels must be binary and refer to the mutable support.
Use integer IDs with disjoint ranges for the two types of vertices.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

from ..cycles.circulation import basis
from .projected import Additive


class Nonlinear:
    def __init__(self, left, right, gram, *, ridge=0.125, dtype=np.float64):
        self.graph = Additive(left, right)
        self.N = N = basis(left, right).astype(dtype)
        self.n = len(left)
        self.penalty = 4.0 * float(ridge)
        self.dtype = dtype
        if self.penalty <= 0 or not np.isfinite(self.penalty):
            raise ValueError("Invalid regularization")
        if not N.shape[1]:
            raise ValueError("No cycles")
        if gram.shape != (self.n, self.n) or not np.isfinite(gram).all():
            raise ValueError("Misaligned edge similarities")
        G = N.T @ (N.T @ gram).T
        G += self.penalty * (N.T @ N).toarray()
        self.factor = cho_factor(G.T, lower=True, overwrite_a=True, check_finite=False)

    def inverse(self, z):
        rhs = self.N.T @ z
        return self.N @ cho_solve(self.factor, rhs, check_finite=False)

    def spread(self, q, batch=128):
        if q.ndim != 2 or q.shape[1] != self.n or batch < 1 or not np.isfinite(q).all():
            raise ValueError("Expected aligned query-by-edges matrix")
        sd = np.empty(len(q))
        for s in range(0, len(q), batch):
            part = slice(s, s + batch)
            w = self.inverse(q[part].T)
            sd[part] = np.sqrt(np.einsum("ij,ij->j", w, w).clip(0.0))
        return sd

    def fit(self, labels, steps=(1, 8, 32), *, accelerated=True):
        Y = np.asarray(labels, dtype=self.dtype)
        if Y.ndim == 1:
            Y = Y[:, None]
        if (
            Y.ndim != 2
            or not Y.shape[1]
            or len(Y) != self.n
            or not np.isin(Y, [0, 1]).all()
        ):
            raise ValueError("Misaligned outcome matrix")
        for z in Y.T[1:]:
            if self.graph.marginal_error(z - Y[:, 0]) > 0.0:
                raise ValueError("Control changed an active margin")
        steps = set(steps)
        if not steps or not all(
            isinstance(k, (int, np.integer)) and k > 0 for k in steps
        ):
            raise ValueError("Need positive steps")
        u = fprev = np.zeros_like(Y)
        for k in range(1, max(steps) + 1):
            z = u + 4.0 * (Y - expit(u))
            alpha = self.inverse(z)
            f = z - self.penalty * alpha
            if k in steps:
                err = np.abs(Y - expit(f) - 0.25 * self.penalty * alpha)
                yield k, alpha, f, np.array([np.max(err), np.sqrt(np.mean(err**2))])
            u = f + ((k - 1) / (k + 2)) * (f - fprev) if accelerated else f
            fprev = f

    def predict(self, labels, query, steps=(1, 8, 32)):
        sd = self.spread(query)
        for k, alpha, _, err in self.fit(labels, steps):
            pred = 0.25 * (query @ alpha)
            yield k, pred / sd[:, None].clip(1.0e-5), err
