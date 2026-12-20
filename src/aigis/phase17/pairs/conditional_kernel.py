"""Low-rank interaction kernel learnt through grouped cross-prediction.

An episode contains only its own reference Gram matrix K, the cross Gram Q
between its queries and reference observations, and reference labels y.
The learnt feature map supplies U for the reference and V for the queries.
Conditioning the residual on the reference kernel makes it unnecessary to
refit the dense base kernel inside the gradient loop.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def update_from_projection(raw, residual, response, strength):
    """Fit residual coefficients with a positive ridge on projected features.

    raw is U, residual is H U and response is H y, for centred inverse H.
    A strength s > 0 adds U U^T / s to the base covariance.
    """
    if strength <= 0:
        raise ValueError("Positive kernel regularisation required")
    p = raw.T @ residual
    p = 0.5 * (p + p.T) + strength * torch.eye(len(p), dtype=p.dtype, device=p.device)
    return torch.linalg.solve(p, raw.T @ response)


@dataclass
class ConditionalEpisode:
    """A reference fit and linear probes for differentiable kernel updates."""

    projection: torch.Tensor
    probe: torch.Tensor
    response: torch.Tensor
    baseline: torch.Tensor

    @classmethod
    @torch.no_grad()
    def from_factor(cls, factor, cross, labels, *, include_intercept=False):
        if cross.ndim != 2 or cross.shape[1] != len(factor):
            raise ValueError("Cross kernel must be query by reference")
        if labels.ndim != 2 or labels.shape[0] != len(factor):
            raise ValueError("Labels must be reference rows by outcomes")
        h = torch.cholesky_inverse(factor)
        u = h.sum(1)
        z = u / u.sum()
        h.addr_(u, z, alpha=-1.0)
        probe = cross @ h
        if include_intercept:
            probe.add_(z)
        return cls(h, probe, h @ labels, probe @ labels)

    def correction(self, ref, qry, strength):
        if (
            ref.shape[0] != self.projection.shape[0]
            or qry.shape[0] != self.probe.shape[0]
        ):
            raise ValueError("Feature rows must align with the episode")
        residual = self.projection @ ref
        scale = update_from_projection(ref, residual, self.response, strength)
        return (qry - self.probe @ ref) @ scale

    def predict(self, ref, qry, strength):
        return self.baseline + self.correction(ref, qry, strength)


def compressed_predict(
    factor, cross, labels, ref, qry, strength, *, include_intercept=False
):
    """Evaluate a trained feature map with no materialised inverse."""
    x = torch.cat((labels, ref), dim=1)
    a = torch.cholesky_solve(x, factor)
    u = torch.cholesky_solve(x.new_ones((len(x), 1)), factor)
    intercept = a.sum(0) / u.sum()
    a = a - u * intercept
    pred = cross @ a
    if include_intercept:
        pred = pred + intercept
    d = labels.size(1)
    scale = update_from_projection(ref, a[:, d:], a[:, :d], strength)
    return pred[:, :d] + (qry - pred[:, d:]) @ scale


class InteractionMap(nn.Module):
    """Encode two separately supplied feature matrices at observed row pairs.

    The multiplicative branch forms interactions before decoding. A second
    optional branch predicts a context-dependent coordinate mask. The purely
    additive and single-axis alternatives serve as matched controls.
    """

    def __init__(
        self, n_ligand, n_receptor, width=64, rank=16, mode="gated", dropout=0.1
    ):
        super().__init__()
        if mode not in {
            "gated",
            "product",
            "additive",
            "ligand",
            "receptor",
            "hybrid",
            "tangent",
        }:
            raise KeyError(mode)
        self.mode = mode
        self.ligand = nn.Linear(n_ligand, width)
        self.receptor = nn.Linear(n_receptor, width)
        self.drop = nn.Dropout(dropout)
        self.output = nn.Linear(width, rank, bias=False)
        if mode in {"gated", "hybrid"}:
            self.mask = nn.Linear(2 * width, width)
            self.value = nn.Linear(2 * width, width)

    def forward(self, drugs, proteins, ligand_index, receptor_index):
        x = torch.tanh(self.ligand(self.drop(drugs)))[ligand_index]
        y = torch.tanh(self.receptor(self.drop(proteins)))[receptor_index]
        if self.mode == "ligand":
            z = x
        elif self.mode == "receptor":
            z = y
        elif self.mode == "additive":
            z = x + y
        elif self.mode == "product":
            z = x * y
        elif self.mode == "tangent":
            z = torch.tanh(x + y) - 0.5 * (x + y)
        else:
            both = torch.cat((x, y), dim=1)
            merged = torch.sigmoid(self.mask(both)) * torch.tanh(self.value(both))
            z = x * y + merged
            if self.mode == "hybrid":
                z = z + 0.5 * (x + y)
        return F.normalize(self.output(z), dim=1, eps=1.0e-5)
