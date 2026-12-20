"""Protein-conditioned molecular predictions on explicit candidate axes.

The catalogue path applies the direct and representation-based readouts in
their trained order. The inductive path needs no ligand count, label, ID
embedding or trained output row for a new protein. Both return molecular
scores before the ligand and quantitative ranking stages.
"""

from pathlib import Path

import torch
from torch.nn import functional as F

from .receptor import ConditionedViews


def association(logits):
    """Association, measurement and conditional response channels on one common axis."""
    direct, observed, response, domain, shift, lane = logits.float().unbind(1)
    common = direct.log_softmax(dim=1)
    broad = (
        0.57 * (direct + domain) + 0.43 * (observed + F.logsigmoid(response + shift))
    ).log_softmax(1)
    general = (
        0.57 * (direct - domain) + 0.43 * (observed + F.logsigmoid(response - shift))
    ).log_softmax(1)
    return {
        "mass": torch.stack([common, broad, general], dim=1).exp().mean(1),
        "common": common,
        "broad": broad,
        "general": general,
        "selectivity": 0.57 * direct + 0.43 * (observed + F.logsigmoid(response)),
        "observation": observed,
        "response": response,
        "affinity": response - shift + lane,
        "inhibition": response - shift - lane,
    }


def restore(checkpoint, device="cpu"):
    """Load the project-authored multi-view receptor fit, with an explicit output axis."""
    saved = torch.load(
        Path(checkpoint), weights_only=True, map_location="cpu", mmap=True
    )
    params = saved["state"]
    targets = params["molecule.heads"].shape[-1] // 2
    size = params["receptor.mean"].numel()
    with torch.device("meta"):
        model = ConditionedViews(saved["config"], targets, size)
    model.load_state_dict(params, strict=True, assign=True)
    model.to(device).eval()
    return model, saved.get("support"), saved.get("targets")


def tensors(fingerprints, graphs, language, device):
    """Build a molecule batch. Unavailable graph and language rows are zero."""
    x = torch.as_tensor(fingerprints, device=device)
    g = torch.as_tensor(graphs, device=device, dtype=torch.float32)
    t = torch.as_tensor(language, device=device, dtype=torch.float32)
    if not (torch.isfinite(g).all() and torch.isfinite(t).all()):
        raise ValueError("Molecular vectors must be finite")
    valid = g.ne(0.0).any(1)
    has_text = t.ne(0.0).any(1)
    return x, g, valid, t, has_text


@torch.inference_mode()
def molecular_scores(
    model, inputs, proteins, *, catalogue_support=None, block_size=512
):
    """Preserve column order and normalise after joining all protein blocks.

    Pass catalogue_support only alongside the exact training protein axis.
    With no support supplied, use the inductive path for every recipient.
    """
    if model.training:
        raise ValueError("Select evaluation mode before predicting")
    proteins = torch.as_tensor(proteins, device=inputs[0].device, dtype=torch.float32)
    if (
        proteins.ndim != 2
        or proteins.shape[1] != model.receptor.mean.numel()
        or not torch.isfinite(proteins).all()
    ):
        raise ValueError("Expected a finite receptor representation per protein")
    if catalogue_support is None:
        out = association(
            torch.cat(list(model.score_blocks(inputs, proteins, block_size)), dim=2)
        )
    else:
        support = torch.as_tensor(
            catalogue_support, device=inputs[0].device, dtype=torch.float32
        )
        if not torch.isfinite(support).all():
            raise ValueError("Support must be finite")
        mixed, _, _, _, trust = model(inputs, proteins, support)
        out = association(mixed)
        out["protein_fraction"] = trust
    return out
