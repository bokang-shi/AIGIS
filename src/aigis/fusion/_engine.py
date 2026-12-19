"""CPU inference with immutable local model files and memory-mapped ligand indexes."""

from __future__ import annotations

import numpy as np
from lightgbm import Booster
from scipy.special import softmax

from ..expanded._engine import load
from . import _features, _ranking
from ._members import Members
from ._neighbours import Index


def raw_scores(models, features, columns):
    """Use each fitted model's original column names and order."""
    scores = {}
    for name, model in models.items():
        names = model.feature_name()
        view = features
        if names != columns:
            view = np.ascontiguousarray(features[:, :, [columns.index(k) for k in names]])
        logits = model.predict(
            view.reshape(-1, len(names)), raw_score=True, num_threads=1
        )
        scores[name] = logits.reshape(features.shape[:2]).astype(np.float32)
    return scores


class Engine:
    def __init__(self, root, settings):
        self.axis = load(root / "targets.npz")
        self.indices = {k: Index.open(root, k) for k in ("B", "C", "P23", "W")}
        self.banks = {k: load(root / f"{k}.npz") for k in (*self.indices, "links")}
        self.members = Members(root, settings, len(self.banks["W"]["support"]))
        self.models = {
            k: Booster(model_file=str(root / name)) for k, name in settings["rankers"].items()
        }
        self.coefficients = settings["coefficients"]
        self.shortlist = settings["shortlist"]
        self.counts = (self.axis["chembl"] + self.axis["patent"]).sum(axis=0)
        if self.counts.shape != (2, settings["eligible"]):
            raise ValueError("Target axis and model configuration disagree.")

    def features(self, values, hits, *, details=False):
        wide, endpoint = self.members.predict(values)
        broad = _features.molecular(wide, self.banks["W"]["support"])
        general = _features.general(endpoint, self.axis)
        return _features.candidates(
            broad, general, hits, self.banks, self.axis, self.shortlist, details=details
        )

    def rank(self, values, count):
        onbits = [np.flatnonzero(f) for f in values.reshape(5, 2048)]
        hits = {k: index.search(onbits, broad=k == "W") for k, index in self.indices.items()}
        proposals, x, columns, meta = self.features(values[None, :], hits, details=True)
        predictions = raw_scores(self.models, x, columns)
        logits, weights = _ranking.score(x, columns, predictions, self.coefficients)
        # The tail preserves proposal order. Its entries are not assigned a model score.
        scores = np.zeros(proposals.shape[1], dtype=np.float32)
        head = proposals[0, : self.shortlist]
        scores[head] = softmax(logits[0])
        mixing = dict(zip(head, weights[0], strict=True))
        order = proposals[0].copy()
        order[: self.shortlist] = head[np.argsort(-logits[0], kind="stable")]

        results = []
        for rank, i in enumerate(order[:count], 1):
            reranked = i in mixing
            nearest = float(meta["closest_active"][0, i])
            results.append(
                dict(
                    rank=rank,
                    symbol=str(self.axis["gene_symbol"][i]),
                    accession=str(self.axis["uniprot_accession"][i]),
                    chembl_target_id=str(self.axis["chembl_target_id"][i]),
                    score=float(scores[i]) if reranked else None,
                    stage="reranked" if reranked else "proposal",
                    broad_rank=int(meta["broad_rank"][0, i]) or None,
                    general_rank=int(meta["general_rank"][0, i]),
                    broad_weight=float(mixing[i]) if reranked else None,
                    broad_records=int(meta["broad_records"][i]),
                    closest_active=nearest if nearest > 0 else None,
                    assay_active=int(self.counts[0, i]),
                    assay_weak=int(self.counts[1, i]),
                )
            )
        return results
