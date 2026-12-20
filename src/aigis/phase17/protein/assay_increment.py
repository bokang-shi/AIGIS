"""Fit a recipient-specific reference level and apply frozen assay residuals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .assay_context import mixture
from .assay_objective import ConditionalStudy, standardise


@dataclass(frozen=True)
class ReferenceMoments:
    """One scalar mean and scale per new recipient, derived without its labels."""

    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def estimate(cls, batches, *, count=2048):
        """Calculate population moments over training reference molecules in batches."""
        total = square = None
        n = 0
        for x in batches:
            a = np.asarray(x, dtype=np.float32)
            if a.ndim != 2 or not a.size or not np.isfinite(a).all():
                raise ValueError(
                    "Each calibration batch must be a finite ligand × recipient matrix."
                )
            if n == 0:
                total = np.zeros(a.shape[1], dtype=np.float64)
                square = np.zeros_like(total)
            if a.shape[1] != len(total):
                raise ValueError("Calibration requires an unchanged recipient axis.")
            total += a.sum(axis=0, dtype=np.float64)
            square += np.square(a).sum(axis=0, dtype=np.float64)
            n += len(a)
        if n != count or n == 0:
            raise ValueError("Unexpected number of reference ligands.")
        mean = total / n
        sd = np.sqrt(np.maximum(square / n - mean**2, 0.00025))
        return cls(mean.astype(np.float32), sd.astype(np.float32))

    def apply(self, learned, delta, *, method="standardised"):
        """Return adjusted scores in the same unlinked recipient order as the input."""
        x, prior = (np.asarray(z, dtype=np.float32) for z in (delta, learned))
        mean, sd = (np.asarray(z, dtype=np.float32) for z in (self.mean, self.sd))
        if (
            mean.ndim != 1
            or sd.shape != mean.shape
            or x.ndim != 2
            or not x.size
            or x.shape != prior.shape
            or x.shape[1] != len(mean)
            or not all(np.isfinite(z).all() for z in (mean, sd, prior, x))
            or np.any(sd <= 0.0)
        ):
            raise ValueError("Invalid inputs or incompatible recipient axis.")
        if method == "standardised":
            return prior + 0.60 * np.clip((x - mean) / sd, -3.0, 3.0)
        if method == "centred":
            return prior + 0.80 * (x - mean)
        raise ValueError("Use standardised or centred.")


@dataclass(frozen=True)
class ReceiverHeads:
    """Linear maps in a common recipient order, with pre-applied alignment coefficients."""

    exposure_field: np.ndarray
    response_field: np.ndarray
    exposure_link: np.ndarray
    response_link: np.ndarray
    launch: np.ndarray
    donor_probabilities: object

    def features(self, bank, molecular, observation, conditional):
        q = mixture(molecular, observation, conditional)
        profile = bank.project(q, self.donor_probabilities)
        shape = profile["rate"].shape
        o, r = (np.asarray(x, dtype=np.float32) for x in (observation, conditional))
        fixed = {
            "exposure_field": o @ np.asarray(self.exposure_field).T,
            "response_field": r @ np.asarray(self.response_field).T,
            "exposure_link": o @ np.asarray(self.exposure_link).T,
            "response_link": r @ np.asarray(self.response_link).T,
            "launch": np.broadcast_to(self.launch, shape),
        }
        if any(x.shape != shape for x in fixed.values()):
            raise ValueError("All heads must have one row per recipient.")
        return {**fixed, **profile}


class AssayCorrection:
    """Two matched sets of shared coefficients. All inputs are supplied by the caller."""

    def __init__(self, records, *, method="full"):
        if method not in ("full", "shuffled"):
            raise ValueError("Use full or shuffled.")
        self.conditioned = method
        self.models = {}
        self.names = None
        for mode in (method, "moments"):
            self.models[mode] = []
            for ck in records[mode]:
                if ck["mode"] != mode:
                    raise ValueError("Incorrect model assigned to the residual.")
                names = tuple(ck["names"])
                mean = torch.as_tensor(ck["mean"], dtype=torch.float32).detach().cpu()
                sd = torch.as_tensor(ck["sd"], dtype=torch.float32).detach().cpu()
                if self.names is None:
                    self.names = names
                    self.mean, self.sd = mean.clone(), sd.clone()
                if (
                    self.names != names
                    or not torch.equal(mean, self.mean)
                    or not torch.equal(sd, self.sd)
                ):
                    raise ValueError(
                        "Both models need the same frozen feature order and scaling."
                    )
                model = ConditionalStudy(names, mode)
                model.load_state_dict(ck["weights"])
                self.models[mode].append(model.eval())
        if not self.models[method] or len(self.models[method]) != len(
            self.models["moments"]
        ):
            raise ValueError("Use equally many fitted heads for both conditions.")

    @torch.inference_mode()
    def difference(self, features):
        """Return mean conditioned score minus mean matched score."""
        raw = np.stack([features[k] for k in self.names], axis=-1).astype(
            np.float32, copy=False
        )
        if raw.ndim != 3 or not raw.size or not np.isfinite(raw).all():
            raise ValueError("Use finite ligand × recipient matrices.")
        x, bias = standardise(torch.from_numpy(raw), self.mean, self.sd)

        def average(key):
            heads = self.models[key]
            return sum(model(x, bias)[0] for model in heads) / len(heads)

        return (average(self.conditioned) - average("moments")).numpy()

    def predict(
        self,
        learned,
        moments,
        bank,
        heads,
        molecular,
        observation,
        conditional,
        *,
        method="standardised",
    ):
        """Score a query batch without fitting to its chemistry, labels or neighbours."""
        features = heads.features(bank, molecular, observation, conditional)
        delta = self.difference(features)
        return moments.apply(learned, delta, method=method)
