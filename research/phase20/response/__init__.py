"""Private response-evidence scorer for the mixed-endpoint development experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.phase19.response import ResponseScorer, checked, chemistry

HERE = Path(__file__).resolve().parent
MANIFEST = "e13b239ed4c4dea1d23b15a72b9f05ff7d78fc8b9ca51ff5ba31ac0f613fee75"


def mixed_margin(parameters):
    """Uniform endpoint mixture, conditioned on a sign and standardised within one molecule."""
    x = parameters.astype(np.float64)
    mu, scale = x[:, :4], x[:, 4:]
    if not np.isfinite(x).all() or not (scale > .125).all():
        raise ValueError("Invalid endpoint estimate.")
    pos = -np.logaddexp(0., (.5 - mu) / scale)
    neg = -np.logaddexp(0., (.5 + mu) / scale)
    odds = np.logaddexp.reduce(pos, axis=1) - np.logaddexp.reduce(neg, axis=1)
    centered = odds - odds.mean(axis=1, keepdims=True)
    return centered / centered.std(axis=1, keepdims=True).clip(.0001)


class MixedResponseScorer(ResponseScorer):
    """Read only signed weights and an accession list. No query history or retrieval cache."""

    def __init__(self, original_weights: str | Path, graded_weights: str | Path, axis: str | Path,
                 *, chemistry_python: str | None = None):
        import torch
        from .model import EndpointModel

        spec = json.loads(checked(HERE / "weights.json", MANIFEST).read_bytes())
        self.accessions = tuple(json.loads(checked(Path(axis), spec["accession_sha256"]).read_bytes()))
        self.index = {k: i for i, k in enumerate(self.accessions)}
        if len(self.index) != spec["proteins"] or len(self.index) != len(self.accessions):
            raise ValueError("Inconsistent protein axis.")
        if tuple(spec["views"]) != chemistry.VIEWS:
            raise ValueError("Invalid channel order.")
        self.chemistry_python = chemistry_python
        self.fractions = spec["fractions"]
        self.models = []
        with torch.random.fork_rng(devices=[]):
            for name in spec["components"]:
                root = Path(original_weights if name == "moleculeV" else graded_weights).resolve(strict=True)
                files = {(r["seed"], r["epoch"]): r for r in spec["members"][name]}
                ensemble = []
                for seed in spec["seeds"]:
                    snapshots = []
                    for epoch, weight in zip(spec["epochs"], spec["weights"], strict=True):
                        rec = files[seed, epoch]
                        path = (root / rec["file"]).resolve(strict=True)
                        if not path.is_relative_to(root) or path.stat().st_size != rec["bytes"]:
                            raise ValueError("Unexpected weight path or length.")
                        checked(path, rec["sha256"])
                        state = torch.load(path, weights_only=True, map_location="cpu")
                        config = state["spec"]
                        if (config["seed"] != seed or config["model"] != name or state["epoch"] != epoch
                                or config["training"] != spec["training_sha256"]
                                or config["axis"] != spec["basis_sha256"]):
                            raise ValueError("Mismatched model specification.")
                        model = EndpointModel(name)
                        model.load_state_dict(state["model"], strict=True)
                        snapshots.append((weight, model.eval()))
                    ensemble.append(snapshots)
                self.models.append(ensemble)

    def score_packed(self, packed: np.ndarray, *, batch_size: int = 48) -> np.ndarray:
        import torch

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid batch size.")
        if packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[1:] != (5, 256) or not len(packed):
            raise ValueError("Expected a nonempty 5 by 256 byte fingerprint packet per molecule.")
        rows = []
        with torch.inference_mode():
            for batch in torch.from_numpy(packed).split(batch_size):
                margins = []
                for ensemble in self.models:
                    means = []
                    for snapshots in ensemble:
                        value = sum(weight * net(batch).double() for weight, net in snapshots)
                        means.append(value.float().numpy())
                    parameters = np.mean(means, axis=0, dtype=np.float32)
                    margins.append(mixed_margin(parameters).astype(np.float32))
                rows.append(np.average(margins, axis=0, weights=self.fractions).astype(np.float32))
        result = np.concatenate(rows)
        if result.shape != (len(packed), len(self.accessions)) or not np.isfinite(result).all():
            raise RuntimeError("Invalid mixed responses.")
        return result
