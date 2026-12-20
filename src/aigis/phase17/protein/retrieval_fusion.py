"""Ranking by evidence availability and nearest-ligand surprise.

This module consumes target scores on a common receptor axis. The mobility
of supported, linked and unsupported receptors comes from a query-dependent
allocation template. No group or count is computed from the evaluation set.
"""

from __future__ import annotations

from .source_competition import preserve_evidence_opportunities


def prior_order(slot, local_calibrated):
    """Blend within-group gate order and the gate's unconstrained magnitude."""
    if slot.ndim != 2 or local_calibrated.shape != slot.shape:
        raise ValueError("Two [query,protein] score matrices are required")
    return 0.75 * slot + 0.25 * local_calibrated


def messages(prior, local, group, surprise, *, allocation=0.15, reorder=1.5):
    """Return full assignment scores and local order scores for the same roster.

    The surprise measure averages excess observed and active nearest-ligand
    evidence across two molecular representations. It is not a probability.
    """
    if (
        group.ndim != 1
        or prior.ndim != 2
        or local.shape != prior.shape
        or surprise.shape != prior.shape
        or len(group) != prior.shape[1]
    ):
        raise ValueError(
            "Group and score matrices do not describe the same protein axis"
        )
    allocation_order = prior + allocation * (group != 2).to(prior.dtype) * surprise
    local_order = local + reorder * surprise
    return allocation_order, local_order


def select(prior, local, group, surprise, k=10, *, allocation=0.15, reorder=1.5):
    template, within = messages(
        prior, local, group, surprise, allocation=allocation, reorder=reorder
    )
    return preserve_evidence_opportunities(template, within, group, k)
