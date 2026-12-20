"""Separate response and co-observation in a transferable donor field.

The probability of positive measurement is distinct from the probability
of measuring a pair. The two can share nonlinear structure. These features
describe a donor catalogue. They do not identify causal selection effects.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def split_fields(moments, positive_weight, m=8, p=8, mask=()):
    """Two independent feature calculations from the same proposal weights.

    moments holds normalised expectations over negative and positive donors
    for each query. positive_weight is the positive fraction of the weighted
    reference table, before the two strata are normalised. Pool expectations
    before taking logarithms for the co-observation stream.
    """
    a = np.asarray(moments)
    q = np.asarray(positive_weight).reshape(-1, 1)
    if a.ndim != 3 or a.shape[1:] != (2, m * p + m + p) or len(q) not in (1, len(a)):
        raise ValueError("Mismatched moments or donor class proportions")
    if np.any(q < 0) or np.any(q > 1) or not np.isfinite(q).all():
        raise ValueError("Invalid weights")
    if np.any(a <= 0) or not np.isfinite(a).all():
        raise ValueError("Positive moments required")
    pooled = np.log(a[:, 1] * q + a[:, 0] * (1.0 - q))
    difference = np.log(a[:, 1]) - np.log(a[:, 0])

    def expand(u):
        d = u[:, m * p : m * p + m]
        t = u[:, m * p + m :]
        c = u[:, : m * p].reshape(-1, m, p) - d[:, :, None] - t[:, None, :]
        h = np.ones(p, bool)
        h[list(mask)] = False
        return np.column_stack((d, t[:, h], c[:, :, h].reshape(len(u), -1)))

    return np.stack((expand(pooled), expand(difference)), axis=1).astype("f")


def transform(fields, state):
    v = (fields - state["mean"]) / state["scale"]
    v = v.clip(-4.0, 4.0)
    x = v[:, 1] - v[:, 0] @ state["projection"]
    return np.stack((v[:, 0], (x / state["residual_scale"]).clip(-4.0, 4.0)), axis=1)


def fit_transform(fields, n, ridge=0.25):
    """Fit a shrinkage projection on the unlabelled structure of the reference.

    Using ridge=None leaves the two fields correlated by design.
    """
    if not 2 <= n <= len(fields):
        raise ValueError("Invalid reference size")
    if ridge is not None and ridge <= 0:
        raise ValueError("Ridge must be positive")
    ref = fields[:n]
    stats = {"mean": ref.mean(0), "scale": ref.std(0).clip(1.0e-5)}
    c = ((ref - stats["mean"]) / stats["scale"]).clip(-4.0, 4.0).astype("d")
    a, b = c[:, 0], c[:, 1]
    w = np.zeros((a.shape[1], b.shape[1]))
    if ridge is not None:
        w = np.linalg.solve((a.T @ a) / n + ridge * np.eye(len(w)), (a.T @ b) / n)
    stats["projection"] = w.astype("f")
    stats["residual_scale"] = (b - a @ w).std(0).clip(0.1).astype("f")
    return transform(fields, stats), stats


class Stream(nn.Module):
    """Low-rank chemical and protein filter on the paired features."""

    def __init__(self, m, p, width):
        super().__init__()
        self.m = m
        self.p = p
        self.left = nn.Parameter(torch.randn(m, width) * 0.26)
        self.right = nn.Parameter(torch.randn(p, width) * 0.26)
        self.delta = nn.Linear(m * p, width, bias=False)
        self.drug = nn.Linear(m, width)
        self.target = nn.Linear(p, width)
        self.interaction = nn.Sequential(nn.SiLU(), nn.Linear(width, width, bias=False))
        self.activation = nn.Linear(width * 3, width)
        self.linear = nn.Linear(width * 3, 1, bias=False)
        self.head = nn.Sequential(nn.SiLU(), nn.Dropout(0.24), nn.Linear(width, 1))
        nn.init.normal_(self.linear.weight, std=0.03)
        nn.init.normal_(self.head[-1].weight, std=0.05)

    def forward(self, f):
        m, p = self.m, self.p
        a = self.drug(f[:, :m])
        b = self.target(f[:, m : m + p])
        c = f[:, m + p :]
        u = 0.5 * (
            c @ (self.left[:, None, :] * self.right[None, :, :]).flatten(0, 1)
            + self.delta(c)
        )
        z = torch.cat((a, b, u * (1.0 + 0.25 * self.interaction(a + b))), dim=1)
        h = self.activation(z)
        return (self.linear(z) + self.head(h)).flatten(), h


class Selector(nn.Module):
    def __init__(self, m=8, p=6, width=18, context=0, mode="coupled"):
        super().__init__()
        if mode not in ("coupled", "sum", "response", "measurement"):
            raise ValueError(mode)
        self.mode = mode
        self.measurement = Stream(m, p, width)
        self.response = Stream(m, p, width)
        self.context = nn.Linear(context, width, bias=False) if context else None
        self.role = nn.Linear(width, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, 2)
        )
        nn.init.normal_(self.role.weight, std=0.015)
        nn.init.zeros_(self.gate[-1].bias)
        nn.init.normal_(self.gate[-1].weight, std=0.1)

    def forward(self, fields, context=None, *, inspect=False):
        exposure, m = self.measurement(fields[:, 0])
        response, r = self.response(fields[:, 1])
        h = self.context(context) if self.context is not None else torch.zeros_like(m)
        if self.mode == "coupled":
            weight = 2.0 * torch.sigmoid(self.gate(torch.cat((m, r, h), dim=1)))
        else:
            weight = torch.ones_like(m[:, :2])
            if self.mode == "response":
                weight[:, 0] = 0.0
            if self.mode == "measurement":
                weight[:, 1] = 0.0
        terms = torch.stack(
            (weight[:, 0] * exposure, weight[:, 1] * response, self.role(h).flatten()),
            dim=1,
        )
        if inspect:
            return terms, weight
        return terms.sum(1)
