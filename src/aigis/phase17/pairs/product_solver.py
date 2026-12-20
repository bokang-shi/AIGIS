"""Matrix-free multi-response ridge regression on observed drug-protein pairs.

A block contains observations from a single receptor. Sufficient statistics
are reduced by receptor before applying the receptor kernel. The number of
rows can exceed the available memory for a dense observation Gram matrix.
"""

from __future__ import annotations

import torch


class ProductSystem:
    def __init__(self, molecule, receptor, ligand, target, *, block=32):
        n, m = len(molecule), len(receptor)
        if (
            receptor.shape != (m, m)
            or molecule.ndim != 2
            or ligand.shape != target.shape
            or ligand.ndim != 1
        ):
            raise ValueError("Invalid observation or kernel axes")
        if (
            block < 1
            or int(ligand.max()) >= n
            or int(target.max()) >= m
            or int(ligand.min()) < 0
            or int(target.min()) < 0
        ):
            raise ValueError("Observed entity outside feature bank")
        self.m = m
        self.n = len(ligand)
        order = target.argsort(stable=True)
        sizes = torch.bincount(target, minlength=m)
        length = (sizes + block - 1) // block
        start = length.cumsum(0) - length
        self.group = torch.repeat_interleave(
            torch.arange(m, device=target.device), length
        )
        index = (
            torch.arange(self.n, device=target.device)
            + (start * block - sizes.cumsum(0) + sizes)[target[order]]
        )
        self.slot = torch.empty_like(index)
        self.slot[order] = index
        x = molecule.new_zeros((block * len(self.group), molecule.size(1)))
        x[self.slot] = molecule[ligand]
        self.features = x.reshape(len(self.group), block, molecule.size(1))
        self.receptor = receptor
        self.diagonal = molecule[ligand].square().sum(-1) * receptor.diagonal()[target]

    def coefficients(self, alpha):
        x = self.features
        v = x.new_zeros((x.size(0) * x.size(1), alpha.size(1)))
        v[self.slot] = alpha
        terms = torch.bmm(x.transpose(1, 2), v.reshape(len(x), x.size(1), -1))
        out = x.new_zeros((self.m, x.size(-1), alpha.size(1)))
        out.index_add_(0, self.group, terms)
        return out

    def action(self, alpha):
        w = self.coefficients(alpha)
        h = (self.receptor @ w.flatten(1)).reshape_as(w)
        x = self.features
        return torch.bmm(x, h[self.group]).reshape(-1, alpha.size(1))[self.slot]

    def solve(self, y, noise, steps=(24, 64), *, tolerance=1.0e-5):
        if noise.ndim == 1:
            noise = noise[:, None]
        if y.shape[0] != self.n or noise.shape[0] != self.n or torch.any(noise <= 0):
            raise ValueError(
                "Positive observation regularisers and aligned labels required"
            )
        scale = 1 / (self.diagonal[:, None] + noise)
        alpha = torch.zeros_like(y)
        delta = y.clone()
        z = scale * delta
        direction = z
        norm = (delta * z).sum(0)
        base = torch.linalg.vector_norm(y, dim=0).clamp_min(1.0e-12)
        keep = {}
        active = norm > 0.0
        for iteration in range(1, max(steps) + 1):
            k = self.action(direction) + noise * direction
            rate = torch.where(
                active, norm / (k * direction).sum(0).clamp_min(1.0e-20), 0.0
            )
            alpha = alpha + direction * rate
            delta = delta - k * rate
            z = delta * scale
            nxt = (delta * z).sum(0)
            error = torch.linalg.vector_norm(delta, dim=0) / base
            active = active & (error > tolerance)
            direction = z + direction * (nxt / norm.clamp_min(1.0e-20))
            direction = direction * active
            norm = nxt
            if iteration in steps:
                keep[iteration] = (alpha.clone(), error)
        return keep

    def predict(self, beta, molecule, receptor, i, j, *, batch=1024):
        w = self.coefficients(beta)
        coeff = (receptor @ w.flatten(1)).reshape(len(receptor), w.size(1), -1)
        return torch.cat(
            [
                torch.bmm(molecule[i[k : k + batch], None, :], coeff[j[k : k + batch]])[
                    :, 0
                ]
                for k in range(0, len(i), batch)
            ],
            0,
        )
