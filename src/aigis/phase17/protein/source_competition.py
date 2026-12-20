"""Quota-preserving late fusion of catalogue ranking and molecular evidence.

The quota here is the query-dependent sequence of groups in the reference
top-k, not a fixed number of rare or unseen proteins. Each group can reassign
its positions to any protein in that group. This avoids forcing unrelated
score scales onto the same threshold.
"""

from __future__ import annotations

import torch


def partition_indices(group):
    if group.ndim != 1 or len(group) == 0:
        raise ValueError("Expected one group label per protein")
    labels, g = torch.unique(group, sorted=True, return_inverse=True)
    pieces = tuple(torch.nonzero(g == k, as_tuple=True)[0] for k in range(len(labels)))
    return g, pieces


def source_slots(template, groups, k=10):
    """Return local slot indices into the concatenated per-group lists."""
    g, _pieces = groups
    if template.ndim != 2 or len(g) != template.shape[1] or k < 1 or k > len(g):
        raise ValueError(
            "Expected one template score per receptor and a valid target budget"
        )
    order = template.topk(k, dim=1).indices
    positions = g[order]
    local = (
        (positions[:, :, None] == positions[:, None, :])
        & torch.ones((k, k), device=positions.device, dtype=torch.bool).tril()
    ).sum(2) - 1
    return positions * k + local


def inside_groups(scores, groups, k=10):
    g, pieces = groups
    if scores.ndim != 2 or scores.shape[1] != len(g):
        raise ValueError("One score per protein is required")
    blocks = []
    for ix in pieces:
        vals = scores.index_select(1, ix)
        ids = ix[vals.topk(min(k, len(ix)), dim=1).indices]
        if len(ix) < k:
            pad = ids.new_full((len(ids), k - len(ix)), -1)
            ids = torch.cat([ids, pad], 1)
        blocks.append(ids)
    return torch.cat(blocks, dim=1)


def preserve_evidence_opportunities(template, proposal, group, k=10):
    """Take the original group slots and return re-ordered absolute target IDs."""
    groups = partition_indices(group)
    if template.shape != proposal.shape:
        raise ValueError("Score arrays do not align")
    return inside_groups(proposal, groups, k).gather(
        1, source_slots(template, groups, k)
    )


def excess(surprise, level=0.05):
    """Continuous evidence above a finite-library null threshold, with no hard declarations."""
    import math

    if not 0.0 < level < 1.0:
        raise ValueError("Expected a level between zero and one")
    return (surprise + math.log(level)).clamp_min(0.0)
