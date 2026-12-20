"""Compile annotation and assay evidence once for one or many unlinked proteins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .assay_increment import ReceiverHeads, ReferenceMoments
from .functional_alignment import matrices, projection, strongest
from .functional_attention import CrossField, propose


def reference_ids(training_ligands, *, seed=41788, count=2048):
    """Use distinct indices in the fitted ligand axis. Supply training indices only."""
    ids = np.asarray(training_ligands)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or count < 1:
        raise ValueError(
            "Expected a vector of training ligand identifiers and a positive count."
        )
    return np.sort(
        np.random.default_rng(seed).choice(np.unique(ids), count, replace=False)
    )


@torch.inference_mode()
def compile_readouts(
    views,
    field,
    response,
    *,
    centroids,
    measured,
    active,
    donor_heads,
    donor_response,
    link,
    prior,
    intercept,
    scale,
    signed,
):
    """Use descriptor rows against fixed donor columns. No outcomes for these rows are needed.

    The scale and neural head ratios are fixed from the fit's reference recipients.
    Do not estimate them using the current protein or the current batch.
    """
    inputs = matrices(views, centroids, measured, active)
    edge, meta = inputs
    p = projection(edge, link)
    w = strongest(p)
    m, b = scale.compile(p @ donor_heads, meta @ prior + intercept)
    heads = ReceiverHeads(field, response, m, 0.75 * (w @ donor_response), b, w)
    edges = propose(edge)
    if not signed:
        raise ValueError("The signed residual requires fitted transfer coefficients.")
    coefficients = []
    for item in signed:
        model = CrossField(edge.shape[2], meta.shape[1])
        model.load_state_dict(item["state"])
        mean = torch.as_tensor(item["mean"], dtype=torch.float32).cpu()
        spread = torch.as_tensor(item["scale"], dtype=torch.float32).cpu()
        ratio = float(item["head_ratio"])
        if (
            not np.isfinite(ratio)
            or ratio <= 0.0
            or not torch.isfinite(mean).all()
            or not torch.isfinite(spread).all()
            or torch.any(spread <= 0.0)
        ):
            raise ValueError("Invalid reference scale.")
        z = ((torch.as_tensor(meta, dtype=torch.float32) - mean) / spread).clamp(
            -4.0, 4.0
        )
        terms = model.eval().coefficients(
            (*edges, z),
            torch.as_tensor(centroids, dtype=torch.float32),
            torch.as_tensor(donor_heads, dtype=torch.float32),
            ratio,
        )
        coefficients.append(tuple(t.numpy() for t in terms))
    return CompiledResponse(heads, *(np.mean(x, axis=0) for x in zip(*coefficients)))


@dataclass(frozen=True)
class CompiledResponse:
    """Shared readouts and trained molecular coefficients for an unlinked recipient block."""

    heads: ReceiverHeads
    chemical: np.ndarray
    exposure: np.ndarray
    bias: np.ndarray

    def calibrate(self, bank, effect, reference_batches, *, count=2048):
        """Yield one reference mean and scale per receptor using the frozen ligand panel."""
        values = (
            effect.difference(self.heads.features(bank, *batch))
            for batch in reference_batches
        )
        return ReferenceMoments.estimate(values, count=count)

    def predict(
        self,
        baseline,
        bank,
        effect,
        moments,
        chemical,
        observation,
        response,
        *,
        method="standardised",
    ):
        """Return corrected unlinked scores and their components, retaining input row order."""
        h = self.heads
        features = h.features(bank, chemical, observation, response)
        delta = effect.difference(features)
        base = np.asarray(baseline, dtype=np.float32)
        if base.shape != delta.shape:
            raise ValueError("The starting scores must match query and recipient axes.")
        aligned = (
            base
            + features["exposure_link"]
            + features["response_link"]
            + features["launch"]
        )
        signed = chemical @ self.chemical.T + observation @ self.exposure.T + self.bias
        learned = aligned + 0.30 * signed
        return {
            "learned": learned,
            "increment": delta,
            "adjusted": moments.apply(learned, delta, method=method),
        }


def from_external(ranking, block, views, **resource):
    """Use one ExternalRanking and its matching RecipientBlock to initialise new readouts."""
    if np.any(block.overlap):
        raise ValueError("Shared-domain proteins use the linked scoring route.")
    fit = ranking.fit
    weights = fit.rep.relation(block.links, block.overlap)
    field = weights @ fit.rep.donor
    response = fit.rep.protein(block.esm)[:, 1]
    if field.shape != response.shape or len(field) != len(views["seq"]):
        raise ValueError("The external block does not match the recipient rows.")
    return compile_readouts(
        views,
        field,
        response,
        donor_heads=fit.rep.donor,
        donor_response=fit.donor_response,
        **resource,
    )
