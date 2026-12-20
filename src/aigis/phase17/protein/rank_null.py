"""Exact finite-library surprise of a closest measured ligand under exchangeability.

Each receptor is scored with the same molecule-to-ligand distances. Reproducible
ties use the conservative last rank. A donor with m ligand records has an
m-dependent null distribution. The positive, weak and observed donors are
handled separately. This is a sampling control, not a binding probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def disjoint_library(n_compounds, n_proteins, compound, protein, active):
    """Return one record per compound and protein. Any active takes precedence."""
    row = np.asarray(compound, dtype=np.int64)
    target = np.asarray(protein, dtype=np.int64)
    y = np.asarray(active)
    if (
        row.ndim != 1
        or not len(row)
        or row.shape != target.shape
        or y.shape != row.shape
        or n_compounds < 1
        or n_proteins < 1
        or np.any((row < 0) | (row >= n_compounds))
        or np.any((target < 0) | (target >= n_proteins))
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid ligand, receptor or class")
    key, inv = np.unique(row * n_proteins + target, return_inverse=True)
    state = np.zeros(len(key), dtype=np.int64)
    np.maximum.at(state, inv.reshape(-1), y.astype(np.int64))
    return key // n_proteins, key % n_proteins, state


def logfactorial(length, device):
    # Finite integers in the library fit exactly as double-precision inputs.
    return torch.cat(
        (
            torch.zeros(1, dtype=torch.float64, device=device),
            torch.arange(1, length + 1, dtype=torch.float64, device=device)
            .log()
            .cumsum(0),
        )
    )


def rank_surprise(rank, count, table):
    """Negative log of the probability of at least one hit within 'rank' draws."""
    n = len(table) - 1
    left = n - rank
    log_no_match = (
        table[left] - table[(left - count).clamp_min(0)] - table[n] + table[n - count]
    )
    p = (-torch.expm1(log_no_match.clamp_max(0.0))).clamp_min(1.0 / n)
    ok = (count > 0) & (left >= count)
    return torch.where(ok, -p.log(), 0.0).float()


def half_codes(similarity):
    """Preserve the exact order and ties of IEEE binary16 scores, including signed zero."""
    integer = similarity.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(integer < 0, -32768 - integer, integer) + 32768


@dataclass(frozen=True)
class ActivityIndex:
    n_compounds: int
    n_proteins: int
    ligand: torch.Tensor
    column: torch.Tensor
    support: torch.Tensor
    factorial: torch.Tensor

    @staticmethod
    def create(n_compounds, n_proteins, i, t, y, device="cpu"):
        row, col, b = disjoint_library(n_compounds, n_proteins, i, t, y)
        ix = col * 2 + (1 - b)
        counts = np.bincount(ix, minlength=n_proteins * 2).reshape(n_proteins, 2)
        return ActivityIndex(
            n_compounds,
            n_proteins,
            torch.as_tensor(row, device=device),
            torch.as_tensor(ix, device=device),
            torch.as_tensor(counts, device=device),
            logfactorial(n_compounds, device),
        )

    def rank(self, similarity):
        """Rank nearest active and weak neighbours for every query and historical donor."""
        if (
            similarity.ndim != 2
            or similarity.shape[1] != self.n_compounds
            or similarity.dtype != torch.float16
        ):
            raise ValueError(
                "Expected finite half-precision similarities, one per library ligand"
            )
        n = len(similarity)
        q = half_codes(similarity)
        # Exact counting sort by all legal half-precision values. No need to sort entire lists.
        hist = q.new_zeros((n, 65536))
        hist.scatter_add_(1, q.long(), torch.ones_like(q))
        frequency = self.n_compounds + hist - hist.cumsum(1, dtype=torch.int32)
        del hist
        peak = q.new_zeros((n, self.n_proteins * 2))
        peak.scatter_reduce_(
            1, self.column[None, :].expand(n, -1), q[:, self.ligand], reduce="amax"
        )
        return frequency.gather(1, peak.long()).reshape(n, self.n_proteins, 2).long()

    def evidence(self, similarity):
        r = self.rank(similarity)
        closest = r.amin(-1)
        total = self.support.sum(1)
        prior = self.support[:, 0] / total.clamp_min(1)
        p, rweak = rank_surprise(r, self.support, self.factorial).unbind(-1)
        seen = rank_surprise(closest, total, self.factorial)
        # Under random reassignment of donor marks the expected closest label
        # equals that donor's own measured positive fraction. Do not break ties.
        mark = torch.where(
            r[..., 0] == r[..., 1], 0.0, (r[..., 0] < r[..., 1]).float() - prior
        )
        return torch.stack([seen, p, rweak, mark * seen], dim=1)


def transport(evidence, weights, temperature=0.75):
    """Marginalize rank evidence over a distribution of potential donor proteins.

    Input shapes are [N,4,donors] and [recipients,donors]. Row weights need
    not sum to one. Confidence attenuates transferred log evidence.
    """
    if (
        evidence.ndim != 3
        or evidence.shape[1] != 4
        or evidence.shape[2] != weights.shape[1]
        or temperature <= 0
    ):
        raise ValueError("Incompatible donor evidence")
    norm = weights.sum(1)
    normalized = weights / norm[:, None].clamp_min(1.0e-8)
    z = evidence[:, :3]
    base = evidence @ weights.t()
    alt = torch.log1p(torch.expm1(temperature * z) @ normalized.t()) / temperature
    alt = alt * norm
    return torch.cat([base, alt], dim=1)
