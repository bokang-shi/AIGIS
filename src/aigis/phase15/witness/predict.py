"""New-molecule inference from the full pre-pair predictor."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .features import candidates, families
from .history import BANKS, Candidates, History, default_location
from .policy import accept, correction_terms, nominate
from .retrieval import search
from .trees import Trees, tree_files


@dataclass(frozen=True)
class Prediction:
    """Scores remain the front logits, even where pairwise comparisons change their order."""

    targets: np.ndarray
    scores: np.ndarray
    before_dose: np.ndarray
    pre_dose_scores: np.ndarray
    nominees: np.ndarray
    entry: np.ndarray
    front: np.ndarray
    acceptance: np.ndarray


def inventory(root, *, directory=None, cohort="23"):
    """All private inputs consumed by this stage, including the two dose reference lanes."""
    if cohort not in BANKS:
        raise ValueError("Unknown witness cohort")
    folder = default_location(root) if directory is None else Path(directory)
    for filename in ("model.json", "history.npz", "donor.pt"):
        yield folder / filename
    for _, path in tree_files(folder):
        yield path
    if cohort == "23":
        outputs = Path(root) / "phase13_2026-12-18/competition/outputs"
        for lane in ("C", "P23"):
            yield outputs / f"study_context/{lane}.npz"
            yield outputs / f"local/{lane}/matrix.npy"


def score_panel(batch, history, panel, trees, networks, policy):
    terms = correction_terms(batch, history, panel, trees.predict(panel), networks)
    entry, front, acceptance = accept(batch, panel, terms, policy)
    selected, scores = nominate(panel.ids, entry, front)
    return selected, scores, entry, front, acceptance


def finish(root, batch, cohort, panel, result, dose):
    selected, scores, entry, front, acceptance = result
    if cohort == "23":
        if dose is None:
            from ..molecular.dose import order

            dose = order
        targets = dose(
            root, batch.fp, selected, scores, cohort=cohort, variant="count", beta=5.0
        )
        if targets.shape != selected.shape or not np.array_equal(
            np.sort(targets, 1), np.sort(selected, 1)
        ):
            raise ValueError("Dose correction must preserve the ten selected targets")
    else:
        # The original ChEMBL 34 development route has no historical-dose step.
        targets = selected.copy()
    permutation = (targets[:, :, None] == selected[:, None, :]).argmax(axis=2)
    aligned = np.take_along_axis(scores, permutation, axis=1)
    return Prediction(
        targets, aligned, selected, scores, panel.ids, entry, front, acceptance
    )


class Witness:
    """Load the fitted correction once; no historical outcome lookup by query ID."""

    def __init__(
        self,
        root,
        *,
        device="cpu",
        directory=None,
        history=None,
        dose=None,
        supply=None,
    ):
        from .reader import Reader

        self.root = Path(root)
        self.device = device
        path = default_location(root) if directory is None else Path(directory)
        spec = json.loads((path / "model.json").read_text(encoding="utf-8"))
        if spec.get("version") != 1 or spec.get("selector") != "pure_global":
            raise ValueError(
                "A full specific_witness fit with the pure_global policy is required"
            )
        self.policy = spec["policy"]
        self.history = (
            History.load(path / "history.npz") if history is None else history
        )
        if (
            not isinstance(self.history, History)
            or len(self.history) != spec["training_queries"]
        ):
            raise ValueError("Use the donor history that belongs to the fitted weights")
        self.trees = Trees(path)
        self.reader = Reader(path, "donor", device)
        self.dose = dose
        self.supply = supply

    def _block(self, batch, cohort):
        from .messages import MessageBank

        neighbors = search(batch, self.history)
        panel = families(
            candidates(batch, self.history, neighbors, supply=self.supply), self.history
        )
        reader = MessageBank(self.history, self.device, neighbors[0].ids)
        messages = reader.messages(batch, panel)
        networks = {"donor": self.reader.predict(panel, messages)}
        result = score_panel(
            batch, self.history, panel, self.trees, networks, self.policy
        )
        del messages, reader
        return finish(self.root, batch, cohort, panel, result, self.dose)

    def predict_details(self, features, *, cohort):
        if cohort not in BANKS:
            raise ValueError("Select '23' or 'public_dev' explicitly")
        if "fold" in features or "folds" in features:
            raise ValueError("Use the development replay for held folds")
        batch = Candidates.build(features, cohort=cohort)
        if not self.history.eligible[batch.t].all():
            raise ValueError("Pre-pair candidates outside the shared target catalogue")
        blocks = [
            self._block(batch.take(np.arange(i, min(i + 96, len(batch)))), cohort)
            for i in range(0, len(batch), 96)
        ]
        if len(blocks) == 1:
            return blocks[0]
        return Prediction(
            **{
                k: np.concatenate([getattr(r, k) for r in blocks])
                for k in Prediction.__dataclass_fields__
            }
        )

    def predict(self, features, *, cohort):
        return self.predict_details(features, cohort=cohort).targets


def predict_details(
    root,
    features,
    *,
    cohort,
    device="cpu",
    directory=None,
    history=None,
    dose=None,
    supply=None,
):
    """All returned IDs use 0-based coordinates on the 2,637-protein catalogue."""
    model = Witness(
        root,
        device=device,
        directory=directory,
        history=history,
        dose=dose,
        supply=supply,
    )
    return model.predict_details(features, cohort=cohort)


def predict(
    root,
    features,
    *,
    cohort,
    device="cpu",
    directory=None,
    history=None,
    dose=None,
    supply=None,
):
    return predict_details(
        root,
        features,
        cohort=cohort,
        device=device,
        directory=directory,
        history=history,
        dose=dose,
        supply=supply,
    ).targets
