"""Attention over ligand records for each candidate target.

Development extension of the full-catalogue method. A caller provides an aligned
set of candidate tensors, frozen reference assignments and fitted parameters.
All operations are within one query. A zero support entry means no recorded
membership, which may include unmeasured pairs.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def evidence(
    queries: torch.Tensor,
    keys: torch.Tensor,
    source_bias: torch.Tensor,
    log_prior: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    eligible: torch.Tensor,
    supports: torch.Tensor,
    log_breadth: torch.Tensor,
    *,
    shared: bool = False,
    fixed: bool = False,
) -> torch.Tensor:
    """Return candidate evidence summaries.

    Dimensions use B queries, H heads, K targets, R ligand slots and D channels.
    - queries, keys are B x H x K x D and B x H x D x R.
    - source_bias and log_prior broadcast to B x H x 1 x R.
    - eligible and log_breadth are B x R.
    - supports is B x R x K. Repeated ligands in different modalities retain
      separate slots. Excluded slots are masked before the normalisation.
    The output is B x K x (3 H + 2). At least one slot should be eligible.
    """
    if shared:
        queries = queries.mean(2, keepdim=True)
    if fixed:
        scores = 0.0
    else:
        match = (queries @ keys).float() / math.sqrt(queries.shape[-1])
        scores = match + source_bias
    if isinstance(log_prior, tuple):
        scores = scores + log_prior[0] + log_prior[1]
    else:
        scores = scores + log_prior
    eligible = eligible.bool()
    scores = scores.masked_fill(~eligible[:, None, None, :], -1.0e4)
    supports = supports.float() * eligible[:, :, None]
    attention = scores.softmax(-1)
    contributions = attention * supports.transpose(1, 2).unsqueeze(1)
    mass = contributions.sum(-1)
    peak = contributions.amax(-1)
    effective = mass.square() / (contributions.square().sum(-1) + 1.0e-6)
    count = supports.sum(1).unsqueeze(1)
    breadth = (supports.transpose(1, 2) @ log_breadth.unsqueeze(-1)).transpose(1, 2)
    return torch.cat(
        [
            torch.log1p(60.0 * mass),
            torch.log1p(60.0 * peak),
            effective.log1p(),
            count.log1p(),
            breadth / count.clamp_min(1.0),
        ],
        dim=1,
    ).transpose(1, 2)


def pointwise(width: int, hidden: int, output: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, output),
    )


class CandidateTransport(nn.Module):
    """Full receiver with target-specific, molecule-shared or fixed ligand weights.

    The six consecutive donor windows contain the top 24 witnesses from a
    fingerprint, molecular-graph and sequence-of-chemical-tokens search, then
    the same three searches restricted to ligands with five or more labels.
    Features have the order defined by the training pipeline. The receiver
    accepts dense Boolean membership bits for all supplied candidates.
    """

    def __init__(self, width: int = 88):
        super().__init__()
        self.features = nn.Sequential(
            pointwise(width, 96, 96, 0.15), nn.LayerNorm(96), nn.SiLU()
        )
        self.destinations = nn.Linear(96, 64)
        self.origins = pointwise(24, 64, 68, 0.06)
        self.condition = pointwise(14, 96, 96, 0.15)
        self.message = nn.Sequential(nn.LayerNorm(96), nn.SiLU())
        self.context = nn.Linear(96, 3)
        self.mix = pointwise(288, 96, 96, 0.15)
        self.score = pointwise(288, 96, 1, 0.15)
        self.register_buffer("sources", torch.eye(6).repeat_interleave(24, dim=0))
        self.register_buffer(
            "sharpness", torch.tensor([0.9, 1.9, 3.5, 0.75])[None, :, None, None]
        )
        self.register_buffer(
            "counts", torch.tensor([-0.12, -0.48, -0.32, -0.81])[None, :, None, None]
        )
        self.register_buffer("bits", torch.arange(8, dtype=torch.uint8))

    def forward(self, candidates, prior, witnesses, eligible, support, mode="specific"):
        """Return one logit per candidate.

        candidates is B x K x width. prior is B x K. witnesses is B x 144 x 18.
        Its second field gives ten times the score gap to the closest donor
        in that window. Its fifth field is log annotation count. eligible is
        B x 144. support is B x 144 x K. The same logit scale applies within
        each query. It is not a measured-activity probability.
        """
        if mode not in {"specific", "shared", "frozen", "empty"}:
            raise ValueError(mode)
        n, k = prior.shape
        hidden = self.features(candidates)
        if mode == "empty":
            actions = hidden.new_zeros(n, k, 14)
        else:
            source = self.sources[None].expand(n, -1, -1)
            origin = self.origins(torch.cat([witnesses, source], dim=2))
            keys = origin[:, :, 4:].view(n, 144, 4, 16).permute(0, 2, 3, 1)
            query = self.destinations(hidden).view(n, k, 4, 16).transpose(1, 2)
            bias = origin[:, :, :4].transpose(1, 2).unsqueeze(2)
            gap = self.sharpness * witnesses[:, None, None, :, 1]
            size = self.counts * witnesses[:, None, None, :, 4]
            actions = evidence(
                query,
                keys,
                bias,
                (gap, size),
                eligible,
                support,
                witnesses[:, :, 4],
                shared=mode == "shared",
                fixed=mode == "frozen",
            )
        local = self.message(hidden + self.condition(actions))
        pools = self.context(local).transpose(1, 2).softmax(-1) @ local
        context = self.mix(pools.flatten(1))[:, None, :].expand(-1, k, -1)
        update = self.score(torch.cat([local, context, local * context], dim=2))
        return update.squeeze(2).float() + 0.68 * prior
