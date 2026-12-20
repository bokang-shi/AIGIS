"""Optional PyTorch residual using positive and contrasting donor assignments."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .functional_alignment import ALIGN, VIEWS


def edge_names():
    fields = []
    for name in VIEWS:
        fields.append(name)
        if name in ALIGN:
            fields.extend((name + "_z", name + "_consistency"))
    return tuple(fields + ["frequency", "activity"])


def propose(design, *, limit=52):
    """Select donors from biological views and preserve their historical indices."""
    x = np.asarray(design, dtype=np.float32)
    if (
        x.ndim != 3
        or not x.size
        or x.shape[2] != len(edge_names())
        or not np.isfinite(x).all()
        or limit < 1
    ):
        raise ValueError(
            "Expected a finite alignment design and positive donor budget."
        )
    x = x.copy()
    n, d, _ = x.shape
    width = min(int(limit), d)
    strength = np.zeros((n, d), dtype=np.float32)
    first, second = np.zeros_like(strength), np.zeros_like(strength)
    for i, name in enumerate(edge_names()):
        v = x[:, :, i]
        if name in ("frequency", "activity"):
            v -= 3.5 if name == "frequency" else 0.5
            v *= 0.45 if name == "frequency" else 4.0
            continue
        if name.endswith("_z"):
            v /= 2.0
            continue
        if name.endswith("_consistency"):
            v *= 3.0
            continue
        factors = {
            "seq": 55.0,
            "esm": 3.0,
            "family": 4.0,
            "function": 4.0,
            "mf": 4.0,
            "expression": 5.0,
        }
        v *= factors.get(name, 2.0)
        relative = (v - v.mean(1, keepdims=True)) / np.maximum(
            0.13, v.std(1, keepdims=True)
        )
        strength = np.maximum(strength, relative)
        if name in ("seq", "esm", "family", "mf", "function", "curated_near", "path"):
            first += (0.8 if name in ("seq", "esm", "function") else 0.3) * v
        if name in (
            "function",
            "mf",
            "location",
            "process",
            "path",
            "expression_near",
            "curated_near",
            "raw_function",
        ):
            second += v
    rank = strength.clip(-1.0, 4.0) + first + 0.55 * second
    index = np.argpartition(-rank, width - 1, axis=1)[:, :width]
    row = np.arange(n)[:, None]
    edges = x[row, index].clip(-5.0, 5.0)
    base = np.stack((first, second), axis=2)[row, index]
    return (
        torch.as_tensor(edges),
        torch.as_tensor(index.astype(np.int64)),
        torch.as_tensor(base),
    )


class CrossField(nn.Module):
    """Learn one signed attention rule shared by every recipient.

    The first two channels can favour different sources of evidence. The
    third can subtract a conflicting donor neighbourhood. All conditioning
    features are calculated without recipient assay records.
    """

    def __init__(self, edge=35, meta=80, width=18):
        super().__init__()
        self.key = nn.Sequential(nn.Linear(edge, width), nn.SiLU(), nn.Linear(width, 5))
        self.base = nn.Parameter(torch.tensor([[0.85, 0.1, 0.15], [0.15, 0.72, 0.2]]))
        self.quality = nn.Sequential(
            nn.Linear(meta, 16), nn.SiLU(), nn.Dropout(0.15), nn.Linear(16, 4)
        )
        self.norm = nn.Parameter(torch.tensor([1.6, 0.45, 0.25, 0.3, 1.0]))
        self.natural = nn.Linear(meta, 1)
        for layer in (self.key[-1], self.quality[-1], self.natural):
            nn.init.zeros_(layer.bias)
            nn.init.zeros_(layer.weight)

    def forward(self, context, n_donors):
        edges, indices, reference, metadata = context
        raw = self.key(edges)
        votes = F.softmax(raw[:, :, :3] + reference @ self.base, dim=1)
        q = self.quality(metadata)
        route = torch.sigmoid(q[:, :1] + self.norm[1])
        gate = votes[:, :, 0] * route + votes[:, :, 1] * (1.0 - route)
        negative = 0.70 * torch.tanh(self.norm[2] + q[:, 1:2])
        weight = (gate - negative * votes[:, :, 2]) * (
            1.0 + 0.45 * torch.tanh(raw[:, :, 3])
        )
        donors = edges.new_zeros((len(edges), n_donors))
        donors.scatter_(1, indices, weight)
        donors = donors - donors.mean(1, keepdim=True) * self.norm[4]
        propensity = q[:, 3] + self.natural(metadata).squeeze(1)
        evidence = (raw[:, :, 4] * gate).sum(1)
        scale = self.norm[0].exp().clamp(1.0, 30.0) * (
            1.0 + 0.7 * torch.tanh(q[:, 2] + evidence)
        )
        return donors, scale, propensity

    def predict(self, context, donors, queries):
        """Return ligand-specific score and receptor-only offset separately."""
        weight, scale, offset = self(context, len(donors))
        code = F.normalize(weight @ donors, dim=1) * scale[:, None]
        return queries @ code.T, offset

    @staticmethod
    def objective(scores, offset, chosen, weight, prior_weight=0.15):
        """Categorical loss with a separate marginal receptor objective."""
        fit = F.cross_entropy(scores + offset[None], chosen, reduction="none")
        margin = -F.log_softmax(offset, dim=0)[chosen]
        loss = (1.0 - prior_weight) * fit + prior_weight * margin
        return (loss * weight).sum() / weight.sum().clamp_min(1.0e-8)

    @torch.no_grad()
    def coefficients(self, context, donor_centroids, donor_heads, ratio):
        """Compute ligand and shared-encoder coefficients for new receptors.

        Supply a fixed norm ratio from calibration. For each fitted model,
        that ratio is the norm of the reference exposure heads divided by
        the norm of the signed projection of donor_heads on the same bank.
        """
        if self.training:
            raise ValueError("Use eval() before compiling inference coefficients.")
        weights, scale, offset = self(context, len(donor_centroids))
        ligand = F.normalize(weights @ donor_centroids, dim=1) * scale[:, None]
        return ligand, (weights @ donor_heads) * ratio, offset
