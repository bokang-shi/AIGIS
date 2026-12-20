"""Exposure-stratified nearest-ligand surprise for finite reference libraries.

Condition each donor's exposure count on the ligand's experimental source and
panel breadth, or other pre-defined strata computed from training evidence.
"""

from __future__ import annotations

import numpy as np
import torch

from .rank_null import half_codes


def conditional_tail(ranks, population, counts, table):
    """Log probability of drawing no closer ligand in any stratum, then upper tail."""
    left = population - ranks
    # Counts correspond to target/class per stratum. Ranks depend on ligand.
    impossible = (left < counts).any(dim=1)
    z = (
        table[left]
        - table[(left - counts).clamp_min(0)]
        - table[population]
        + table[population - counts]
    ).sum(1)
    present = counts.sum(1) > 0
    return torch.where(
        present & ~impossible,
        -(-torch.expm1(z.clamp_max(0.0))).clamp_min(1.0e-30).log(),
        0.0,
    ).float()


class ConditionalIndex:
    """Exact hypergeometric null conditional on each donor's historical design."""

    def __init__(self, index, group):
        mark = np.asarray(group)
        if mark.shape != (index.n_compounds,) or not np.issubdtype(
            mark.dtype, np.integer
        ):
            raise ValueError("Supply one integral stratum code per reference ligand")
        labels, x = np.unique(mark, return_inverse=True)
        self.num_groups = len(labels)
        if self.num_groups > 256:
            raise ValueError("Use a small number of nonempty exposure strata")
        x = x.reshape(-1)
        self.lib = index
        self.stratum = torch.as_tensor(x, dtype=torch.long, device=index.column.device)
        self.population = self.stratum.bincount(minlength=self.num_groups)
        count = (
            self.stratum[index.ligand] * (2 * index.n_proteins) + index.column
        ).bincount(minlength=2 * self.num_groups * index.n_proteins)
        amount = count.reshape(self.num_groups, index.n_proteins, 2)
        self.support = torch.cat((amount.sum(2, keepdim=True), amount), 2).flatten(1)
        self.total = self.support.sum(0)
        self.offset = self.stratum * 65536

    def evaluate(self, sim, all=True):
        """Return [batch,3,receptors] for measured, active and weak respectively.

        The joint version additionally returns all three unconditional controls
        under the same global nearest rank and conservative handling of score ties.
        """
        if (
            sim.ndim != 2
            or sim.shape[1] != self.lib.n_compounds
            or sim.dtype != torch.float16
        ):
            raise ValueError(
                "Use a finite cosine matrix with one column per ligand in binary16"
            )
        n = len(sim)
        score = half_codes(sim)
        bins = score.new_zeros(n, 65536 * self.num_groups)
        bins.scatter_add_(1, score + self.offset[None, :], torch.ones_like(score))
        peak = score.new_zeros(n, self.lib.n_proteins * 2)
        peak.scatter_reduce_(
            1,
            self.lib.column[None, :].expand(n, -1),
            score.index_select(1, self.lib.ligand),
            reduce="amax",
        )
        del score
        b = peak.reshape(n, -1, 2)
        best = torch.cat((b.amax(2, keepdim=True), b), 2).flatten(1)
        bins = bins.view(n, self.num_groups, 65536)
        # Evaluate the CDF immediately before the chosen value, hence retaining all ties.
        cdf = bins.cumsum(2, dtype=torch.int32)
        del bins
        p = best[:, None, :].long() - 1
        smaller = cdf.gather(2, p.clamp_min(0).expand(n, self.num_groups, -1))
        smaller.masked_fill_(p < 0, 0)
        del cdf
        population = self.population[None, :, None]
        r = population - smaller.long()
        adjusted = (
            conditional_tail(r, population, self.support[None], self.lib.factorial)
            .view(n, -1, 3)
            .transpose(1, 2)
        )
        if not all:
            return adjusted
        base = (
            conditional_tail(
                r.sum(1, keepdim=True),
                population.sum(1, keepdim=True),
                self.total[None, None, :],
                self.lib.factorial,
            )
            .view(n, -1, 3)
            .transpose(1, 2)
        )
        return adjusted, base
