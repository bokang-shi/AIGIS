"""A balanced local interaction feature and ablations.

Tokens are soft chemical environments and sequence regions, not coordinates
in the same 3-D frame. The transport weights do not imply physical contact.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def transport(score, steps=4):
    """Approximate uniform-marginal entropy-regularised assignment.

    Last dimensions contain two token lists. Return a nonnegative matrix
    with total mass one. Bounds keep autocast and very early fits stable.
    """
    if score.ndim != 3 or steps < 1 or min(score.shape[1:]) < 1:
        raise ValueError(
            "Need nonempty batches of matrices and a positive iteration count"
        )
    q = (
        torch.exp(score.float().clamp(-8, 8))
        if score.dtype in (torch.float16, torch.bfloat16)
        else torch.exp(score.clamp(-8, 8))
    )
    for _ in range(steps):
        q = q / q.sum(-1, keepdim=True).clamp_min(1.0e-12)
        q = q / q.sum(-2, keepdim=True).clamp_min(1.0e-12)
    return q / q.shape[2]


class TokenAssignment(nn.Module):
    """Embed one drug and one candidate using a local covariance residual.

    Each encoded token contributes to a query-specific co-assignment term.
    The marginal product and additive terms are shared by all controls.
    A single shared choice of projection dimension avoids norm shortcuts.
    """

    def __init__(
        self,
        n_ligand,
        n_receptor,
        width=32,
        rank=16,
        mode="balanced",
        dropout=0.1,
        temperature=0.24,
    ):
        super().__init__()
        if mode not in ("balanced", "row", "marginal", "joint", "residual", "additive"):
            raise KeyError(mode)
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        self.mode = mode
        self.temperature = temperature
        self.molecule = nn.Linear(n_ligand, width, bias=False)
        self.sequence = nn.Linear(n_receptor, width, bias=False)
        self.left = nn.Linear(width, width, bias=False)
        self.right = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(3 * width, rank, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, drugs, proteins, d, p):
        xa = torch.tanh(self.molecule(self.drop(drugs)))
        xb = torch.tanh(self.sequence(self.drop(proteins)))
        a = xa[d]
        b = xb[p]
        mean_a = a.mean(1)
        mean_b = b.mean(1)
        if self.mode in ("marginal", "additive"):
            covariance = mean_a.new_zeros(mean_a.shape)
        else:
            key_a = F.normalize(self.left(xa), dim=-1, eps=1.0e-5)[d]
            key_b = F.normalize(self.right(xb), dim=-1, eps=1.0e-5)[p]
            score = torch.bmm(key_a, key_b.transpose(1, 2)) / self.temperature
            if self.mode == "row":
                mass = F.softmax(score, dim=-1) / a.shape[1]
            elif self.mode == "joint":
                mass = F.softmax(score.flatten(1), dim=-1).reshape_as(score)
            else:
                mass = transport(score)
            cov = torch.bmm(mass, b - mean_b[:, None, :])
            covariance = ((a - mean_a[:, None, :]) * cov).sum(1)
        additive = 0.12 * (mean_a + mean_b)
        marginal = (
            mean_a * mean_b if self.mode != "additive" else torch.zeros_like(additive)
        )
        if self.mode == "residual":
            marginal, additive = torch.zeros_like(additive), torch.zeros_like(additive)
        signal = self.output(torch.cat((additive, marginal, 4.0 * covariance), dim=1))
        return F.normalize(signal, dim=1, eps=1.0e-5)
