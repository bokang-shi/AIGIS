"""Kernel logistic regression with matched ranking constraints.

Each comparison joins an observed positive and negative sharing one axis.
The solver shares a single matrix factorisation across multiple contrast
tasks, provided all use the same RKHS penalty and the same kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Risk:
    name: str
    compound: float = 0.0
    receptor: float = 0.0
    observation_offset: float = 0.0
    balance: float = 0.0
    smoothing: float = 0.025
    matched_smoothing: float = 0.015

    def __post_init__(self):
        if (
            self.compound < 0
            or self.receptor < 0
            or self.compound + self.receptor >= 1
            or self.balance < 0
            or not 0 <= self.smoothing < 0.5
            or not 0 <= self.matched_smoothing < 0.5
        ):
            raise ValueError("Invalid objective weights")


def _edges(axis, y, strength=None):
    """Construct per-entity positive-negative pairs with unit degree bound."""
    ix = np.argsort(axis, kind="stable")
    slices = np.flatnonzero(np.diff(axis[ix])) + 1
    left, right = [], []
    for rows in np.split(ix, slices):
        pos = rows[y[rows] == 1]
        neg = rows[y[rows] == 0]
        if not len(pos) or not len(neg):
            continue
        left.append(np.repeat(pos, len(neg)))
        right.append(np.tile(neg, len(pos)))
    if not left:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    x, z = np.concatenate(left), np.concatenate(right)
    w = np.ones(len(x)) if strength is None else np.asarray(strength(x, z), float)
    if w.shape != x.shape or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("Invalid contrast weights")
    degree = np.bincount(x, w, len(y)) + np.bincount(z, w, len(y))
    w /= np.maximum(degree[x], degree[z]).clip(1.0e-12)
    return x, z, w


def _empirical(y, ids):
    _, p = np.unique(ids, return_inverse=True)
    q = np.bincount(p)[p]
    centred = (np.bincount(p, weights=y)[p] - q * y.mean()) / (q + 4.0)
    return q, centred


class RankingRisk:
    """Observed and pairwise comparisons use the same latent scores.

    An optional offset is a smoothed training-entity response tendency.
    It enters the fit as a fixed nuisance effect and is absent for new
    entities. Pair preferences can use an independently specified offset.
    """

    def __init__(
        self,
        y,
        compound_id,
        receptor_id,
        risks,
        *,
        device="cpu",
        dtype=torch.float64,
        edge_weight=(None, None),
        margin_offset=False,
    ):
        y = np.asarray(y, float)
        a, b = np.asarray(compound_id), np.asarray(receptor_id)
        if (
            y.ndim != 1
            or a.shape != y.shape
            or b.shape != y.shape
            or set(y.tolist()) != {0.0, 1.0}
        ):
            raise ValueError(
                "Expected both outcomes and two aligned vectors of entity IDs"
            )
        if not risks:
            raise ValueError("At least one objective required")
        tensor = lambda x: torch.as_tensor(x, device=device, dtype=dtype)
        self.y = tensor(y)
        self.risks = tuple(risks)
        self.margin_offset = margin_offset
        n, u = _empirical(y, a)
        m, v = _empirical(y, b)
        self.offset = tensor(4.0 * (0.6 * u + 0.4 * v))[:, None] * tensor(
            [r.observation_offset for r in risks]
        )
        self.freq = tensor(
            np.column_stack(
                [
                    (1.0 - r.compound - r.receptor)
                    * (((n + 2.0) * (m + 2.0)) / 9.0) ** (-r.balance)
                    for r in risks
                ]
            )
        )
        self.labels = tensor(
            np.column_stack([y * (1.0 - 2 * r.smoothing) + r.smoothing for r in risks])
        )
        self.target = tensor([1.0 - r.matched_smoothing for r in risks])
        self.edges = []
        for axis, kernel, channel in zip((a, b), edge_weight, ("compound", "receptor")):
            c = np.array([getattr(r, channel) for r in risks])
            if not np.any(c):
                continue
            left, right, w = _edges(axis, y, kernel)
            self.edges.append(
                (
                    torch.as_tensor(left, dtype=torch.long, device=device),
                    torch.as_tensor(right, dtype=torch.long, device=device),
                    0.5 * tensor(w)[:, None] * tensor(c),
                )
            )

    def gradient(self, scores):
        q = scores + self.offset
        g = self.freq * (torch.sigmoid(q) - self.labels)
        if not self.margin_offset:
            q = scores
        for left, right, w in self.edges:
            d = q.index_select(0, left) - q.index_select(0, right)
            u = (torch.sigmoid(d) - self.target) * w
            g.index_add_(0, left, u)
            g.index_add_(0, right, -u)
        return g

    def objective(self, scores):
        q = scores + self.offset
        v = (self.freq * (torch.nn.functional.softplus(q) - q * self.labels)).sum(0)
        if not self.margin_offset:
            q = scores
        for left, right, w in self.edges:
            d = q.index_select(0, left) - q.index_select(0, right)
            v = v + (w * (torch.nn.functional.softplus(d) - d * self.target)).sum(0)
        return v


@dataclass
class Fit:
    coefficient: torch.Tensor
    intercept: torch.Tensor
    scores: torch.Tensor
    gradient_inf: torch.Tensor

    def predict(self, cross, include_intercept=True):
        out = cross @ self.coefficient
        return out + self.intercept if include_intercept else out


class KernelSolver:
    """Majorise each ranking objective by one quarter of squared curvature.

    The binary loss has curvature <= 1/4. The weighted Laplacian of the
    contrasts has spectral norm <= twice its maximum weighted degree.
    Each contrast therefore uses half its nominal risk mass. This makes
    1/4 a common upper bound on curvature in observation space. With
    RKHS penalty (ridge / 8) * alpha' K alpha, each majorisation step
    solves the same ridge regression against different working responses.
    """

    @torch.no_grad()
    def __init__(self, kernel, ridge, *, take_ownership=False):
        if ridge <= 0 or kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
            raise ValueError("Expected a square kernel and positive regulariser")
        self.ridge = float(ridge)
        a = kernel if take_ownership else kernel.clone()
        a.diagonal().add_(ridge)
        self.factor = torch.linalg.cholesky(a)
        self.one = torch.cholesky_solve(a.new_ones((len(a), 1)), self.factor)
        self.mass = self.one.sum()

    @torch.no_grad()
    def solve(self, x):
        u = torch.cholesky_solve(x, self.factor)
        intercept = u.sum(0) / self.mass
        alpha = u - self.one * intercept
        return alpha, intercept, x - self.ridge * alpha

    @torch.no_grad()
    def fit(self, risk, steps=(12, 40, 100), *, accelerate=True):
        if not steps or min(steps) < 1:
            raise ValueError("Supply positive checkpoint indices")
        n = len(risk.y)
        q = self.factor.new_zeros((n, len(risk.risks)))
        z = q
        saved = {}
        for j in range(1, max(steps) + 1):
            target = q - 4.0 * risk.gradient(q)
            coef, intercept, fitted = self.solve(target)
            if j in steps:
                gap = (risk.gradient(fitted) + self.ridge * 0.25 * coef).abs().amax(0)
                saved[j] = Fit(coef, intercept, fitted, gap)
            q = (
                fitted + ((j - 1.0) / (j + 2.0)) * (fitted - z)
                if accelerate
                else fitted
            )
            z = fitted
        return saved
