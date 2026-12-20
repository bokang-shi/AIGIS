"""Target-inductive response and candidate scoring for unlabelled proteins.

Only the fixed donor bank carries assay summaries. A receptor description comprises
one contextual sequence vector, similarities against the ordered donor bank, and
an observed domain-overlap indicator. Scores are relative ranking values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .neighbour_field import DonorField
from .pair_space import PairSpace
from .receptor_field import fixed_weights, induced_weights, projected_inputs


def _array(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def chemistry_projection(graph, language, seed=41771):
    """Apply fixed signed feature grouping, independently for each encoder."""
    both = []
    rng = np.random.default_rng(seed)
    for x, n, d in [(graph, 2048, 256), (language, 768, 128)]:
        x = _array(x)
        if x.ndim != 2 or x.shape[1] != n or not np.isfinite(x).all():
            raise ValueError(f"Expected finite [compounds, {n}] representations")
        idx = rng.permutation(n)
        sign = rng.choice(np.array([-1.0, 1.0], "f"), n)
        both.append((x[:, idx] * sign).reshape(len(x), n // d, d).sum(1))
    return _array(np.column_stack(both))


def receptor_projection(esm, mean, sd):
    """Apply fixed calibration without using any incoming cohort statistics."""
    e = _array(esm)
    m, s = _array(mean), _array(sd)
    if e.ndim != 2 or e.shape[1:] != m.shape or m.shape != s.shape:
        raise ValueError(
            "Expected one sequence vector per row and reference feature scales"
        )
    if (
        not np.isfinite(e).all()
        or np.any(np.linalg.norm(e, axis=1) == 0.0)
        or s.mean() <= 0.0
    ):
        raise ValueError("Missing sequence representation or reference statistics")
    a = (e - m) / np.maximum(s, 0.08 * s.mean())
    return _array(
        (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-8))
        * np.sqrt(np.float32(e.shape[1]))
    )


@dataclass(frozen=True)
class SharedFit:
    encoder: PairSpace
    chemical_mean: np.ndarray
    chemical_sd: np.ndarray
    receptor_mean: np.ndarray
    receptor_sd: np.ndarray

    @torch.no_grad()
    def query(self, inputs):
        model = self.encoder.eval()
        x = projected_inputs(inputs, self.chemical_mean, self.chemical_sd)
        v = torch.as_tensor(x, device=next(model.parameters()).device)
        y = (
            model.encode(v, model.molecule)
            * model.temperature.exp().clamp(1.0, 80.0)[None, :, None]
        )
        return y.cpu().numpy()

    @torch.no_grad()
    def protein(self, esm):
        model = self.encoder.eval()
        x = receptor_projection(esm, self.receptor_mean, self.receptor_sd)
        v = torch.as_tensor(x, device=next(model.parameters()).device)
        return model.encode(v, model.protein).cpu().numpy()


@dataclass(frozen=True)
class RecipientCodes:
    exposure: np.ndarray
    response: np.ndarray

    def score(self, molecules, conditional_weight=0.30):
        if molecules.ndim != 3 or molecules.shape[1:] != (2, self.response.shape[1]):
            raise ValueError(
                "Expected query codes for both channels of the same encoder"
            )
        m = np.hstack([molecules[:, 0], molecules[:, 1]])
        t = np.hstack([self.exposure, self.response * conditional_weight])
        return m @ t.T


class ReceptorTransfer:
    """Construct a reusable recipient code from fixed reference features only.

    The donor sequence rows and summary counts must match the donor order of
    each incoming link matrix. Distinct donor proteins can have identical counts.
    No number, label, training weight or identifier for any new receptor is required.
    """

    def __init__(
        self,
        fits: Sequence[SharedFit],
        field: DonorField,
        donor_esm,
        counts,
        mass,
        active,
        weak,
    ):
        self.fits = tuple(fits)
        if not self.fits:
            raise ValueError("Expected at least one fitted representation")
        self.field = field.eval()
        self.counts = np.asarray(counts)
        self.mass, self.active, self.weak = map(_array, (mass, active, weak))
        if any(
            len(a) != len(donor_esm)
            for a in (self.counts, self.mass, self.active, self.weak)
        ):
            raise ValueError("Donor order and summary lengths must agree")
        if not np.allclose(
            self.active + self.weak, self.mass, atol=1.0e-5, rtol=1.0e-5
        ):
            raise ValueError("Active and weak evidence must sum to the supplied mass")
        self.donor = self.protein(donor_esm)[:, 0]

    def query(self, inputs):
        return np.concatenate(
            [f.query(inputs) / len(self.fits) for f in self.fits], axis=2
        )

    def protein(self, esm):
        return np.concatenate([f.protein(esm) for f in self.fits], axis=2)

    def relation(self, links: Mapping[str, np.ndarray], pfam_overlap):
        learned, _ = induced_weights(
            self.field, links, self.mass, self.active, self.weak
        )
        seq = fixed_weights(links, self.counts, "sequence")
        other = fixed_weights(links, self.counts, "relation")
        route = np.asarray(pfam_overlap)
        if route.shape != (len(learned),) or route.dtype != bool:
            raise ValueError(
                "Pass one boolean for any domain shared with the reference bank"
            )
        return np.where(
            route[:, None], 0.33 * seq + 0.34 * learned + 0.33 * other, learned
        )

    def recipients(self, esm, links, pfam_overlap):
        w = self.relation(links, pfam_overlap)
        if len(w) != len(esm):
            raise ValueError("Inconsistent recipient axes")
        return RecipientCodes(w @ self.donor, self.protein(esm)[:, 1])
