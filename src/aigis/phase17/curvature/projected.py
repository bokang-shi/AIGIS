"""Nuisance-free response transfer on irregular bipartite assay panels.

A sparse Schur complement eliminates compound intercepts. Memory scales
linearly in records and quadratically in targets. Row and column labels
need not be contiguous.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit


class Additive:
    """Weighted row/column fit with one pinned column per component.

    Edge weights are positive. The right-hand side is already weighted,
    e.g. w*y for least squares or y-expit(logits) for Newton updates.
    """

    def __init__(self, left, right):
        if len(left) == 0 or len(left) != len(right):
            raise ValueError("Supply equally long nonempty edge vectors")
        self.a = np.unique(left, return_inverse=True)[1].reshape(-1)
        self.b = np.unique(right, return_inverse=True)[1].reshape(-1)
        self.n = int(self.a.max()) + 1
        self.p = int(self.b.max()) + 1
        self.anchor = None

    def offset(self, score, weight=None):
        a, b = self.a, self.b
        score = np.asarray(score, dtype=np.float64)
        if score.ndim != 1 or score.shape != a.shape or not np.isfinite(score).all():
            raise ValueError("Supply one finite score per edge")
        if weight is None:
            weight = np.ones_like(score)
        else:
            weight = np.asarray(weight, dtype=np.float64)
            if (
                weight.shape != score.shape
                or not np.isfinite(weight).all()
                or np.any(weight <= 0)
            ):
                raise ValueError("Expected one strictly positive weight per edge")
        dc = np.bincount(a, weight)
        dt = np.bincount(b, weight)
        H = csr_matrix((weight, (a, b)), shape=(self.n, self.p))
        scaled = H.copy()
        scaled.data /= np.repeat(dc, np.diff(H.indptr))
        # Schur complement L = D_target - H.T @ D_ligand^-1 @ H.
        S = H.T @ scaled
        if self.anchor is None:
            components = connected_components(S, directed=False)[1]
            self.anchor = np.unique(components, return_index=True)[1]
        L = -S.toarray()
        L.flat[:: self.p + 1] += dt
        L[self.anchor, self.anchor] += dt[self.anchor]
        rhs = np.bincount(b, score) - scaled.T @ np.bincount(a, score)
        f = cho_factor(L, lower=True, check_finite=False, overwrite_a=True)
        c = cho_solve(f, rhs, check_finite=False)
        r = (np.bincount(a, score) - H @ c) / dc
        return r[a] + c[b]

    def residual(self, y):
        return np.asarray(y, dtype=np.float64) - self.offset(y)

    def marginal_error(self, r):
        return float(max(np.abs(np.bincount(u, r)).max() for u in (self.a, self.b)))

    def logistic(self, y, atol=1.0e-7, iterations=60):
        """Return probabilities matching all observed positive margins.

        Only call on edges that belong to an alternating cycle. Else
        some probabilities may be identically zero or one and the
        finite additive logit representation need not exist.
        """
        y = np.asarray(y, dtype=np.float64)
        if y.shape != self.a.shape or not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("Expected one binary observation per edge")
        m = np.zeros_like(y)
        for _ in range(iterations):
            p = expit(m)
            r = y - p
            if self.marginal_error(r) <= atol:
                return p
            w = np.maximum(1.0e-13, p * expit(-m))
            delta = self.offset(r, w)
            step = min(1.0, 5.0 / max(1.0e-8, np.abs(delta).max()))
            nll = np.logaddexp(0.0, m * (1.0 - 2.0 * y)).sum()
            while step > 1.0e-7:
                nxt = m + step * delta
                if np.logaddexp(0.0, nxt * (1.0 - 2.0 * y)).sum() <= nll + 1.0e-9:
                    m = nxt
                    break
                step *= 0.5
            else:
                raise ArithmeticError("No improvement in conditional likelihood")
        raise ArithmeticError("Logistic margins did not converge")
