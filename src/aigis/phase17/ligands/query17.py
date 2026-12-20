"""Numerical inference on caller-supplied per-query 64-target panels.

Local model checkpoints and source records are kept outside this module.
No held label, known target anchor or study ID is an input to the predictor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .added17 import WIDTH, channels, coverage
from .conditional17 import transform
from .enriched17 import EnrichedProfiles
from .panel17 import aggregate, conditional_size, predict
from .profile_kernel17 import WitnessProfiles, direct_support, dose_support


@dataclass
class MoleculePanel:
    # Shapes below omit the shared leading query dimension.
    x: np.ndarray  # 64 x 88 descriptors
    vote: int  # position of the base spectrum_vote
    notes: np.ndarray  # 144 x 12 ligand descriptors
    valid: np.ndarray  # 144 ligand availability mask
    annotations: np.ndarray  # 144 x 64 recorded support
    local_hits: np.ndarray  # 144 x 64 support in kernel order
    local_degree: np.ndarray  # 144 ligand association counts
    dual: np.ndarray  # 144 x 2 GP coefficients
    variance: np.ndarray  # 2 residual variances
    deletion: np.ndarray | None = None  # 64 x 16 direct/conditional support


@dataclass
class Responses:
    similarity: np.ndarray  # 128 x 1 per query, stored as [N,128]
    rank: np.ndarray  # position in 256-retrieval order
    active: np.ndarray  # 128 x 64 evidence
    weak: np.ndarray  # 128 x 64 evidence
    n_active: np.ndarray  # total active references per donor
    n_weak: np.ndarray  # total weak references per donor
    conditional: np.ndarray | None = None  # 64 x 12 observed contrast features


def batches(panel, norm, kind, observed=None):
    convert = lambda m: torch.as_tensor(m, device=norm.device, dtype=torch.float32)
    data = convert(panel.x)
    if data.shape[1:] != (64, 88):
        raise ValueError("The model needs 64 candidates with 88 fields.")
    scale, center, std = norm.unbind(0)
    x = ((torch.asinh(data / scale) - center) / std).clamp(-6.0, 6.0)
    p = data[:, :, panel.vote]
    prior = torch.log(p + 0.00005) - torch.log((1.0 - p).clamp_min(0.035))
    notes = convert(panel.notes)
    valid = convert(panel.valid).bool()
    active = convert(panel.annotations)
    weak = torch.zeros_like(active)
    local = direct_support(
        convert(panel.local_hits),
        convert(panel.dual),
        convert(panel.local_degree),
        convert(panel.variance),
    )
    if kind in ("reference", "historical"):
        dose = x.new_zeros((*x.shape[:2], 12))
        if kind == "historical":
            dose = torch.cat([dose, coverage(convert(panel.deletion))], -1)
    else:
        if kind not in ("measured", "active", "occupancy", *WIDTH) or observed is None:
            raise ValueError("The observation bank must match a predictive checkpoint.")
        a = convert(observed.active)
        w = convert(observed.weak)
        s = convert(observed.similarity)
        r = convert(observed.rank)
        h = convert(observed.n_active)
        g = convert(observed.n_weak)
        if kind == "active":
            w = torch.zeros_like(w)
            g = torch.zeros_like(g)
        if kind == "occupancy":
            w = torch.zeros_like(w)
        mask = (h + g) > 0
        fields = torch.zeros((*s.shape, 12), device=s.device)
        fields[:, :, 0] = 3.0 * s
        fields[:, :, 1] = 10.0 * (s - s[:, :1])
        fields[:, :, 2] = -torch.log1p(r)
        fields[:, :, 3] = (h + g).log1p()
        fields[:, :, 4] = 6.0 * (s - s[:, -1:])
        fields[:, :, 5] = h.log1p()
        fields[:, :, 6] = g.log1p()
        notes = torch.cat([notes, fields], 1)
        valid = torch.cat([valid, mask], 1)
        active = torch.cat([active, a], 1)
        weak = torch.cat([weak, w], 1)
        part = [dose_support(a, s, mask, h), dose_support(w, s, mask, g)]
        for key in channels(kind):
            if key == "conditional":
                part.append(transform(convert(observed.conditional)))
            else:
                part.append(coverage(convert(panel.deletion)))
        dose = torch.cat(part, -1)
    return x, prior, notes, valid, active, weak, local, dose


def member(payload, device="cpu"):
    """Materialise one trusted state dictionary with its own training normalisation."""
    p = payload["config"]
    kind = p["evidence"]
    if p["gate"] != "ridge":
        raise ValueError("Use a ridge head for operational inference.")
    options = {"width": p["width"], "states": p["heads"], "drop": p["drop"]}
    model = (
        EnrichedProfiles(WIDTH[kind], **options)
        if kind in WIDTH
        else WitnessProfiles(**options)
    )
    model.load_state_dict(payload["state"], strict=True)
    return model.to(device).eval(), payload["norm"].to(device), kind


@torch.no_grad()
def posterior(committee, panel, observed=None):
    terms = []
    for model, norm, kind in committee:
        z, w = model(*batches(panel, norm, kind, observed))
        p, a, g = conditional_size(z.cpu().numpy(), w.cpu().numpy())
        terms.append({"probability": p, "alpha": a, "query": g[:, None]})
    return aggregate(terms)


def order(committee, panel, ids, frequency, rankers, observed=None, *, policy="equal"):
    """Equal profile and committee weight, or the optional adaptive control."""
    p, alpha, _ = posterior(committee, panel, observed)
    if policy not in ("equal", "conditional"):
        raise ValueError("Unknown mixing policy.")
    return predict(ids, frequency, rankers, p, 1.0 if policy == "equal" else alpha)[0]
