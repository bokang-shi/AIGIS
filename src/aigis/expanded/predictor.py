"""Offline rankings from approved ChEMBL and patent-trained weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .resources import model_path, verify_model


class ExpandedPredictor:
    """Optional broad, affinity and inhibition predictions, with a separate pocket comparison."""

    def __init__(self, model_dir: str | Path | None = None):
        self.directory = model_path(model_dir)
        self.info = verify_model(self.directory)
        try:
            from threadpoolctl import threadpool_limits
            from ._engine import Engine
        except ImportError as exc:
            raise ImportError('Install AIGIS with the expanded extra.') from exc
        self._limit = threadpool_limits
        self._engine = Engine(self.directory)
        self._pockets = None
        self.settings = json.loads((self.directory / "settings.json").read_text(encoding="utf-8"))
        if self.settings["eligible"] != self._engine.eligible:
            raise ValueError("The target counts do not match the model.")
        self._ids = {}
        for key in ("gene_symbol", "uniprot_accession", "chembl_target_id"):
            for i, value in enumerate(self._engine.axis[key]):
                if value:
                    self._ids.setdefault(str(value).upper(), set()).add(i)

    def _resolve(self, identifier):
        if not isinstance(identifier, str):
            raise ValueError("Use a gene symbol, UniProt accession or ChEMBL target ID.")
        matching = self._ids.get(identifier.strip().upper(), set())
        if len(matching) != 1:
            raise ValueError("Unknown or ambiguous target. Use a unique UniProt accession.")
        return next(iter(matching))

    def _identifier(self, i):
        a = self._engine.axis
        return dict(symbol=str(a["gene_symbol"][i]), accession=str(a["uniprot_accession"][i]),
                    chembl_target_id=str(a["chembl_target_id"][i]))

    def _result(self, data, canonical, disconnected, task, top_k, excluded):
        engine = self._engine
        mask = engine.masks[task].copy()
        mask[list(excluded)] = False
        ids = np.flatnonzero(mask)
        if task == "general":
            scores = data.mean(0)
        else:
            scores = data[0 if task == "affinity" else 1]
        order = np.lexsort((engine.axis["global_index"][ids], -scores[ids]))
        targets = []
        for rank, i in enumerate(ids[order[:top_k]], 1):
            counts = {}
            for source in ("chembl", "patent"):
                for e, label in enumerate(("affinity", "inhibition")):
                    a, w = engine.axis[source][e, :, i]
                    counts[f"{source}_{label}_active"] = int(a)
                    counts[f"{source}_{label}_weak"] = int(w)
            mass = [float(data[j, i]) if support else 0.0 for j, support in enumerate(
                (engine.counts[0, 0, i], engine.counts[1, 0, i], engine.broad[i]))]
            targets.append(dict(rank=rank, **self._identifier(i), score=float(scores[i]),
                                affinity_mass=mass[0], inhibition_mass=mass[1], broad_mass=mass[2],
                                broad_records=int(engine.broad[i]), **counts))
        return dict(bundle=self.info["bundle"], reference_view=self.info["reference_view"],
                    integration="expanded", score_type="relative_target_mass", task=task,
                    requested_targets=top_k, candidate_count=len(ids), candidate_universe_size=len(mask),
                    excluded_accessions=[self._identifier(i)["accession"] for i in sorted(excluded)],
                    parent_smiles=canonical, disconnected_input=disconnected, targets=targets)

    def predict_many(self, smiles, *, task="general", top_k=10, exclude=()):
        """Omit known targets from the final list only. All inputs share the same exclusions."""
        from ._engine import inputs

        if type(top_k) is not int or not 1 <= top_k <= len(self._engine.broad):
            raise ValueError("Choose a target count between 1 and 2637.")
        if task not in self._engine.masks:
            raise ValueError("Choose general, affinity or inhibition.")
        if isinstance(smiles, str):
            raise ValueError("Use predict for one SMILES or provide a sequence of molecules.")
        excluded = {self._resolve(n) for n in ([exclude] if isinstance(exclude, str) else exclude)}
        if all(i in excluded for i in np.flatnonzero(self._engine.masks[task])):
            raise ValueError("These exclusions remove every eligible target.")
        items = list(smiles)
        out = []
        with self._limit(limits=1, user_api="blas"):
            for start in range(0, len(items), 64):
                batch = [inputs(s) for s in items[start:start + 64]]
                values = self._engine.predict(np.stack([x[0] for x in batch]))
                out.extend(self._result(v, x[1], x[2], task, top_k, excluded)
                           for v, x in zip(values, batch, strict=True))
        return out

    def predict(self, smiles, *, task="general", top_k=10, exclude=()):
        return self.predict_many([smiles], task=task, top_k=top_k, exclude=exclude)[0]

    def probes(self, first, second, *, panel=None):
        """Select two contrasting assay candidates from the caller's accessible kinase panel."""
        from ._engine import load
        from .probes import select

        if self._pockets is None:
            self._pockets = load(self.directory / "pockets.npz")
        if isinstance(panel, str):
            raise ValueError("Provide the available kinases as a list.")
        axis = self._pockets["targets"]
        requested = [self._resolve(n) for n in (first, second)]
        available = None if panel is None else [self._resolve(n) for n in panel]
        choices, size = select(self._pockets, requested, available)
        return dict(bundle=self.info["bundle"], method="aligned_pocket_identity",
                    candidates=[self._identifier(i) for i in requested],
                    eligible_probes=size,
                    probes=[dict(**self._identifier(int(axis[i])), first_identity=float(a),
                                 second_identity=float(b), difference=float(a - b))
                            for i, a, b in choices])
