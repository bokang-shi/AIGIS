"""Array-to-rank interface for the mixed catalogue.

All registry inputs must already respect the training/test split. Training
uses a separate calibration view, with each query absent from its reference
bank. Neither inference function accepts query annotations as features.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..conditional17 import Interpolate
from ..projection17 import Projection
from ..query17 import order
from ..support17 import Gram
from .assemble import MeasurementBank, Retrieval, molecular_outputs
from .candidates import Driver
from .committee import RECIPES, fit_head, predict_heads
from .encoders import evidence
from .molecular import fit
from .search import Scanner, core_inputs
from .training import fit_profiles, load_profiles, memory_reader


@dataclass
class Libraries:
    search: str
    gram: str
    projection: str
    response: str | None = None


@dataclass
class Measured:
    bits: np.ndarray
    active: object
    weak: object

    def __post_init__(self):
        if len(self.bits) != self.active.shape[0] or self.active.shape != self.weak.shape:
            raise ValueError("Supplementary evidence axes must agree.")


@dataclass
class References:
    bits: np.ndarray
    associations: object
    series: np.ndarray
    mapper: np.ndarray
    relationships: Mapping
    embeddings: Mapping
    stats: Mapping
    projections: Mapping
    axis: np.ndarray | None = None
    measured: Measured | None = None

    def __post_init__(self):
        n, targets = self.associations.shape
        if n != len(self.bits) or n != len(self.series):
            raise ValueError("Core ligands, series IDs and association rows must align.")
        if self.measured is not None and self.measured.active.shape[1] != targets:
            raise ValueError("Both banks must use the same catalogue.")
        routes = ("seq", "family", "mf", "pathway", "physical", "esm")
        if tuple(self.relationships) != routes:
            raise ValueError(f"Use the ordered biomolecular relationship channels {routes}.")
        for a in self.relationships.values():
            if a.ndim != 2 or a.shape[0] != a.shape[1] or np.max(self.mapper) >= len(a):
                raise ValueError("Invalid biological correspondence lookup.")


@dataclass
class Slate:
    ids: np.ndarray
    x: np.ndarray
    names: tuple
    panel: object
    responses: object


@dataclass
class Fitted:
    heads: dict
    profiles: list
    names: tuple
    measured: bool


def fit_experts(bits, y, *, device="cpu", auxiliary=False, checkpoint=None):
    """Fit the four ingredient networks on the historical core only."""
    models = {}
    for key, parent in [
        ("base", None),
        ("refwide", None),
        ("set", "base"),
        ("wide", "refwide"),
    ]:
        state = None if parent is None else models[parent].state_dict()
        callback = (
            None
            if checkpoint is None
            else lambda e, loss, m, name=key: checkpoint(name, e, loss, m)
        )
        models[key] = fit(
            key, bits, y, parent=state, auxiliary=auxiliary, device=device, progress=callback
        ).cpu()
    return models


def membership(y, ids):
    if y.shape[0] != len(ids) or ids.shape[1] != 64 or y.format != "csr":
        raise ValueError("Align one binary calibration CSR row to each candidate slate.")
    if (ids < 0).any() or (ids >= y.shape[1]).any():
        raise ValueError("Target position is outside the catalogue.")
    q = np.repeat(np.arange(len(ids)), 64)
    return np.asarray(y[q, ids.ravel()]).reshape(ids.shape).astype("f")


def fit_rankers(full, core, labels, folds, *, workers=1, device="cpu", checkpoint=None):
    """Fit final committee and four held-chemistry profile replicas.

    full = engine.propose(...), core = engine.propose(..., fit_profile=True).
    Only the tree heads train on expanded nominees. The latent model uses
    supplementary measurements on the same original nominees as the control.
    The returned fitted states are intended for an entirely new evaluation.
    """
    observed = membership(labels, full.ids)
    total = np.diff(labels.indptr)
    measured = core.responses is not None
    if measured != (full.responses is not None):
        raise ValueError("Both calibration slates must use the same evidence sources.")
    heads = {
        name: fit_head(name, full.x, observed, total, labels.shape[1], workers=workers)
        for name in RECIPES
    }
    reader = memory_reader(core.panel, core.responses)
    states = []
    for state in fit_profiles(
        reader,
        core.panel.x,
        membership(labels, core.ids),
        folds,
        measured=measured,
        device=device,
    ):
        states.append(state)
        if checkpoint is not None:
            checkpoint(state)
    return Fitted(heads, states, tuple(full.names), measured)


class Engine:
    def __init__(self, reference, experts, libraries, *, device="cpu", workers=1):
        self.reference = ref = reference
        self.experts = experts
        self.workers = workers
        self.device = device
        self.search = libraries.search
        y = ref.associations
        self.driver = Driver(y, ref.mapper, ref.relationships)
        gram = Gram(libraries.gram, workers)
        projection = Projection(libraries.projection)
        measured = None
        if ref.measured is not None:
            b = ref.measured
            if libraries.response is None:
                raise ValueError("Supply the observed-response interpolation library.")
            measured = MeasurementBank(
                b.active, b.weak, lambda ids: b.bits[ids], Interpolate(libraries.response)
            )
        self.retrieve = Retrieval(
            self.driver, lambda ids: ref.bits[ids], ref.series, gram, projection, measured
        )

    def prepare(self, bits, vectors, *, exclude=None):
        """Construct reusable model inputs for one query batch.

        bits is [n,5,256], vectors maps graph and text to their respective
        frozen molecular encodings. exclude is an optional callable returning
        a query-specific mask for the supplementary pharmacology bank.
        """
        ref = self.reference
        neural = molecular_outputs(bits, self.experts, self.driver.count, device=self.device)
        windows, catalogue = core_inputs(
            bits, self.search, ref.bits, ref.associations, self.workers
        )
        partial, geometry = evidence(
            vectors,
            ref.embeddings,
            ref.stats,
            ref.projections,
            self.driver.degree,
            axis=ref.axis,
            device=self.device,
        )
        extra = None
        if ref.measured is not None:
            scan = Scanner(self.search, ref.measured.bits, workers=self.workers)
            extra = scan.supplementary(bits, exclude=exclude)
        return {
            "query": bits,
            "neural": neural,
            "neighbors": windows,
            "catalogue": catalogue,
            "partially_scaled": partial,
            "geometry": geometry,
            "response_windows": extra,
        }

    def propose(self, inputs, *, fit_profile=False):
        return Slate(*self.retrieve.propose(**inputs, fit_profile=fit_profile))

    def rank(self, slate, fitted):
        if fitted.measured != (slate.responses is not None) or tuple(slate.names) != tuple(
            fitted.names
        ):
            raise ValueError("Predictions and model feature fields are inconsistent.")
        profiles = load_profiles(fitted.profiles, measured=fitted.measured, device=self.device)
        raw = predict_heads(fitted.heads, slate.x, workers=self.workers)
        return order(
            profiles,
            slate.panel,
            slate.ids,
            self.driver.count,
            raw,
            slate.responses,
            policy="equal",
        )

    def predict(self, bits, vectors, fitted, *, exclude=None):
        return self.rank(self.propose(self.prepare(bits, vectors, exclude=exclude)), fitted)
