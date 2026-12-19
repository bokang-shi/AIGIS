"""Adapter for locally verified model bundles. The application has one inference worker."""

from __future__ import annotations

import time
from dataclasses import asdict

from rdkit import Chem

from ..predictor import TargetPredictor
from .backends import ModelSpec

TASKS = {
    "general": (
        "General target ranking",
        "Compact",
        "Ranks human proteins using ligand, measured response and study evidence.",
    ),
    "affinity": (
        "Binding affinity · Ki / Kd",
        "Transfer",
        "Ranks proteins for reported binding affinity with inhibition as supporting evidence.",
    ),
    "inhibition": (
        "Inhibition · IC50",
        "Transfer",
        "Ranks proteins for reported inhibition with affinity as supporting evidence.",
    ),
}


class WorkbenchBackend:
    def __init__(self, compact=None, transfer=None, general_mode="auto", expanded=None, fusion=None):
        self.predictor = TargetPredictor(
            compact_dir=compact, transfer_dir=transfer, general_mode=general_mode,
            expanded_dir=expanded, fusion_dir=fusion,
        )

    def models(self):
        tasks = TASKS.copy()
        if self.predictor.fusion:
            tasks["fusion"] = (
                "Fusion",
                "Fusion",
                "Ranks candidates using broad associations, measured activity and similar ligands.",
            )
        if self.predictor.general_mode == "integrated":
            tasks["general"] = (
                "General target ranking",
                "Integrated",
                "Combines the compact ranking with affinity, inhibition and protein links.",
            )
        if self.predictor.expanded:
            extra = {
                "general": ("General", "Combines affinity, inhibition and broader activity records."),
                "affinity": ("Affinity", "Ranks targets using Ki and Kd evidence."),
                "inhibition": ("Inhibition", "Ranks targets using IC50 evidence."),
            }
            solo = not (self.predictor.compact or self.predictor.transfer)
            for task, (label, note) in extra.items():
                name = task if solo else ("expanded" if task == "general" else "expanded-" + task)
                tasks[name] = (label + " · expanded", "Expanded", note)
        return [
            asdict(ModelSpec(k, tasks[k][0], True, *tasks[k][1:]))
            for k in self.predictor.tasks
        ]

    def resources(self):
        entries = {}
        if self.predictor.fusion:
            client = self.predictor.fusion
            entries["fusion"] = dict(client.info, eligible=client.settings["eligible"])
        if self.predictor.compact:
            client = self.predictor.compact
            entries["compact"] = dict(
                client.info,
                eligible=len(client._model.axis),
                ligands=int(client._model.db.sizes.shape[1]),
            )
        if self.predictor.transfer:
            client = self.predictor.transfer
            data = client._model.metadata["data"]
            entries["transfer"] = dict(
                client.info,
                eligible=client._model.n,
                ligands=sum(v["ligands"] for v in data.values()),
            )
        if self.predictor.expanded:
            client = self.predictor.expanded
            entries["expanded"] = dict(client.info, eligible=client.settings["eligible"],
                                       training=client.settings["training"])
        return {
            "mode": "local",
            "protein_count": 2637,
            "installed": entries,
            "general_mode": self.predictor.general_mode,
        }

    def predict(self, smiles, model, top_k, exclude=()):
        started = time.perf_counter()
        obj = self.predictor.predict(smiles, task=model, top_k=top_k, exclude=exclude)
        return {
            "model": model,
            "mode": "local prediction",
            "synthetic": False,
            "smiles": smiles,
            "canonical_smiles": Chem.MolToSmiles(Chem.MolFromSmiles(smiles)),
            "seconds": round(time.perf_counter() - started, 4),
            "results": obj["targets"],
            **{k: v for k, v in obj.items() if k not in ("targets", "model")},
        }

    def network(self, smiles, model, top_k):
        raise ValueError("Inspect the evidence for individual targets in this view.")

    def close(self):
        pass
