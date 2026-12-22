"""Integrate the fitted two-bank scorer with the single-SMILES predictor."""

import json
from dataclasses import replace

import numpy as np

from .competition import columns
from .memory import Transfer
from .panel_models import PanelModels, digest
from .stacked import Ranking, Stack, _review


class _Columns:
    """Collect this call's candidates while preserving the configured challenge."""

    def __init__(self, names, challenge=None):
        self.names = names
        self.challenge = challenge

    def utility(self, slate, article, heads, votes, study):
        positions, self.fields = columns(slate, article, votes, study, self.names)
        self.ids = np.take_along_axis(slate.ids, positions, 1)
        if self.challenge is not None:
            return self.challenge.utility(slate, article, heads, votes, study)
        return None


def _restore(slate, selected, before, entry, priority):
    matches = (slate.ids[:, None, :] == selected[:, :, None]) & slate.valid[:, None, :]
    if not np.all(matches.sum(2) == 1):
        raise ValueError("Each selected target must have one valid slot in the adapted panel")
    loc = matches.argmax(2)
    return Ranking(
        selected, before, np.take_along_axis(entry, loc, 1),
        np.take_along_axis(priority, loc, 1), loc,
    )


class PanelReview:
    """Run the two candidate banks from the same encoded molecule."""

    def __init__(self, predictor, index, development, library, *, rerank):
        if not isinstance(rerank, bool):
            raise ValueError("Choose whether to rerank using a Boolean")
        self.rerank = rerank
        self.primary = predictor.model
        transfer = self.primary.transfer
        if transfer is None or transfer.challenge is None or transfer.local is None:
            raise ValueError("Enable competition, witness and local pharmacology first")
        fold = json.loads(predictor.manifest.read_text(encoding="utf8"))["excluded"]
        settings = dict(device=predictor.device, threads=self.primary.threads)
        self.models = PanelModels(index, fold=fold, **settings)
        if digest(predictor.manifest) != digest(self.models.paths["adapted_index"]):
            raise ValueError("The fitted panel and predictor use different adapted manifests")
        full = self.models.paths["full_index"]
        if json.loads(full.read_text(encoding="utf8"))["excluded"] != fold:
            raise ValueError("The two banks must exclude the same fold")
        second = Stack.load(full, **settings)
        if not np.array_equal(second.history.eligible, self.primary.history.eligible):
            raise ValueError("The two banks use different eligibility masks")
        second.transfer = Transfer.load(
            second, predictor.root, full, development, library, challenge=_Columns(self.models.names)
        )
        self.secondary = second

    def predict(self, batch, graph, language, *, supply, dose_solver, source):
        primary = self.primary
        capture = _Columns(self.models.names, primary.transfer.challenge)
        slate, heads = primary._panel(batch, graph, language, supply=supply)
        entry, priority, utility = replace(primary.transfer, challenge=capture).compute(
            slate, batch, graph, language, heads, source=source
        )
        original = _review(slate, entry, priority, dose_solver, utility, primary.transfer.challenge)

        second = self.secondary
        counterpart = _Columns(self.models.names)
        other, heads = second._panel(batch, graph, language, supply=supply)
        replace(second.transfer, challenge=counterpart).compute(
            other, batch, graph, language, heads, source=source
        )
        evidence = self.models.score(
            ids=capture.ids, full_ids=counterpart.ids,
            adapted=capture.fields, full=counterpart.fields, packed=batch.fp,
            eligible=primary.history.eligible,
        )
        return _restore(
            slate, evidence.independent(original.ids, rerank=self.rerank),
            original.before, entry, priority,
        )
