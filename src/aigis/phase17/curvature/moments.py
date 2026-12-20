"""Estimate fixed-margin mean and variance of any linear transfer score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

from ..cycles.model import Support
from .iterative import Nonlinear
from .projected import Additive
from .routing import _axis, _product, _unrestricted, protein_support


class FixedMoments:
    """Approximate the mean and variance given reference response margins.

    The graph must consist of unique edges on alternating cycles. The
    leverage adjustment is an approximation to the conditional spread.
    """

    def __init__(self, left, right, outcome, *, floor=1.0e-10):
        if not 0.0 < floor <= 0.25:
            raise ValueError("Expected a variance floor between zero and one quarter")
        self.model = Additive(left, right)
        a, b = self.model.a, self.model.b
        n, m = self.model.n, self.model.p
        self.prob = self.model.logistic(outcome)
        p = self.prob
        w = np.maximum(floor, p * (1.0 - p))
        C = csr_matrix((w, (a, b)), shape=(n, m))
        dc = np.bincount(a, w)
        dt = np.bincount(b, w)
        R = C.multiply((1.0 / dc)[:, None]).tocsr()
        S = C.T @ R
        anchor = np.unique(
            connected_components(S, directed=False)[1], return_index=True
        )[1]
        Z = np.diag(dt) - S.toarray()
        Z[anchor, anchor] += dt[anchor]
        V = cho_solve(cho_factor(Z), np.eye(m))
        RV = R @ V
        K = R.multiply(RV).sum(1).A.ravel()
        raw = w * (1.0 / dc[a] + K[a] - 2.0 * RV[a, b] + np.diag(V)[b])
        self.leverage = raw.clip(0.0, 1.0)
        self.rank = n + m - len(anchor)
        self.dc, self.R, self.C, self.V, self.w = dc, R, C, V, w

    def project(self, matrix):
        """Residualise columns against the weighted incidence design."""
        W = np.asarray(matrix, float)
        if W.ndim != 2 or len(W) != len(self.w) or not np.isfinite(W).all():
            raise ValueError("Invalid influence")
        a, b = self.model.a, self.model.b
        h = W * self.w[:, None]
        row = np.zeros((self.model.n, W.shape[1]))
        col = np.zeros((self.model.p, W.shape[1]))
        np.add.at(row, a, h)
        np.add.at(col, b, h)
        target = self.V @ (col - self.R.T @ row)
        compound = (row - self.C @ target) / self.dc[:, None]
        return W - compound[a] - target[b]

    def evaluate(self, matrix):
        """Summarise a matrix of linear influences with one column per query."""
        q = np.asarray(matrix, float)
        r = self.project(q)
        w = self.w[:, None]
        p = self.prob
        plug = p @ q
        gaussian = (w * r * r).sum(0)
        robust = (w * r * r / np.maximum(0.0001, 1.0 - self.leverage[:, None])).sum(0)
        return {"plug": plug, "sd": np.sqrt(gaussian), "hc2": np.sqrt(robust)}


@dataclass(frozen=True)
class AnalyticScores:
    score: np.ndarray
    uniform: np.ndarray
    expected: np.ndarray
    sd: np.ndarray
    adjusted: np.ndarray
    unrestricted: np.ndarray
    joint_gate: np.ndarray
    protein_gate: np.ndarray


def analytic(
    ligand,
    protein,
    active,
    *,
    ligand_kernel,
    local_kernel,
    receptor_kernel,
    ligand_query,
    local_query,
    receptor_query,
    batch=128,
):
    """Calibrate a projected response without generating control assignments.

    Use the same kernels and index convention as routing.evaluate. The
    control distribution is estimated from the historical edge graph.
    """
    if batch < 1 or not isinstance(batch, (int, np.integer)):
        raise ValueError("Expected a positive batch size")
    support = Support.prepare(ligand, protein, active)
    if not len(support.rows):
        raise ValueError("No mutable responses")
    if not len(ligand_query) == len(local_query) == len(receptor_query):
        raise ValueError("Query row counts differ")
    a, b = support.left, support.right
    y = support.y
    lig = _axis(ligand_kernel, ligand_query, a)
    local = _axis(local_kernel, local_query, b)
    hybrid = _axis(receptor_kernel, receptor_query, b)
    left, right = lig[2], local[2] + len(lig[0])
    g, q = _product(lig, local)
    projector = Nonlinear(left, right, g, ridge=0.125)
    del g
    nuisance = FixedMoments(left, right, y)
    raw = np.empty(len(q))
    mu = np.empty(len(q))
    sd = np.empty(len(q))
    for k in range(0, len(q), batch):
        s = slice(k, k + batch)
        w = projector.inverse(q[s].T)
        w /= np.linalg.norm(w, axis=0).clip(1.0e-5)
        raw[s] = y @ w
        moments = nuisance.evaluate(w)
        mu[s] = moments["plug"]
        sd[s] = moments["hc2"]
    del projector, nuisance, q
    g, q = _product(lig, hybrid)
    free = _unrestricted(g, q, y[:, None], 0.5)[:, 0]
    z = protein_support(ligand, protein, receptor_kernel, receptor_query)
    joint = expit(3.0 * (0.5 * (z + 9.0 * (lig[3] - 0.45)) - 0.5))
    high = expit(3.0 * (z - 0.5))
    adjusted = (raw - mu) / (sd + 0.1)
    local = (1.0 - joint) * raw + joint * adjusted
    scores = (1.0 - high) * local + 3.0 * high * free
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite response")
    return AnalyticScores(scores, raw, mu, sd, adjusted, free, joint, high)
