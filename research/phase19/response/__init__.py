"""A separate, optional measured-response score. Runs locally without endpoint data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Sequence

import numpy as np

from . import chemistry

HERE = Path(__file__).resolve().parent
MANIFEST = "43de6c092ffb503a471157128df5e12c4c0627743de1d0a9f9e59ad177411b74"


def checked(path: Path, digest: str) -> Path:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {path.name}.")
    return path


def fingerprints(smiles: Sequence[str], chemistry_python: str | None = None) -> np.ndarray:
    if isinstance(smiles, (bytes, str)) or not len(smiles):
        raise ValueError("Supply a sequence of SMILES.")
    if chemistry_python:
        raw = subprocess.run(
            [chemistry_python, "-B", str(HERE / "chemistry.py")],
            input=json.dumps(list(smiles), ensure_ascii=True).encode("ascii"),
            stdout=subprocess.PIPE, check=True,
        ).stdout
    else:
        raw = chemistry.encode(list(smiles))
    if len(raw) != len(smiles) * 5 * 256:
        raise ValueError("Unexpected fingerprint packet size.")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 5, 256).copy()


class ResponseScorer:
    """A CPU ensemble returning uncalibrated shared margins on a fixed protein axis."""

    def __init__(self, weights: str | Path, axis: str | Path, *,
                 chemistry_python: str | None = None):
        import torch
        from .model import MoleculeResponse

        spec = json.loads(checked(HERE / "weights.json", MANIFEST).read_bytes())
        self.accessions = tuple(json.loads(checked(Path(axis), spec["accession_sha256"]).read_bytes()))
        self.index = {name: i for i, name in enumerate(self.accessions)}
        self.chemistry_python = chemistry_python
        if len(self.index) != len(self.accessions) or len(self.index) != spec["proteins"]:
            raise ValueError("Invalid protein axis.")
        if tuple(spec["views"]) != chemistry.VIEWS:
            raise ValueError("Molecular view order changed.")
        root = Path(weights).resolve(strict=True)
        paths = {(r["seed"], r["epoch"]): r for r in spec["members"]}
        self.models = []
        with torch.random.fork_rng(devices=[]):
            for seed in spec["seeds"]:
                panel = []
                for epoch, weight in zip(spec["epochs"], spec["weights"], strict=True):
                    desc = paths[seed, epoch]
                    path = (root / desc["name"]).resolve(strict=True)
                    if not path.is_relative_to(root) or path.stat().st_size != desc["bytes"]:
                        raise ValueError("Invalid response checkpoint.")
                    checked(path, desc["sha256"])
                    state = torch.load(path, weights_only=True, map_location="cpu")
                    config = state["spec"]
                    if (config["seed"] != seed or state["epoch"] != epoch
                            or config["training"] != spec["training_sha256"]
                            or config["axis"] != spec["basis_sha256"]
                            or config["model"] != spec["version"]):
                        raise ValueError("Response model identity mismatch.")
                    model = MoleculeResponse()
                    model.load_state_dict(state["model"], strict=True)
                    panel.append((weight, model.eval()))
                self.models.append(panel)

    def score(self, smiles: Sequence[str], *, batch_size: int = 96) -> np.ndarray:
        """Return [compound, protein] scores for supplied raw molecules in input order."""
        return self.score_packed(fingerprints(smiles, self.chemistry_python), batch_size=batch_size)

    def score_packed(self, packed: np.ndarray, *, batch_size: int = 96) -> np.ndarray:
        import torch

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Batch size must be a positive integer.")
        if packed.dtype != np.uint8 or packed.shape != (len(packed), 5, 256) or not len(packed):
            raise ValueError("Expected a nonempty 5 by 256 byte packet per molecule.")
        rows = []
        with torch.inference_mode():
            for batch in torch.from_numpy(packed).split(batch_size):
                means = []
                for panel in self.models:
                    total = sum(weight * model(batch).double() for weight, model in panel)
                    means.append(total.float())
                rows.append(torch.stack(means).mean(0).numpy())
        result = np.concatenate(rows)
        if result.shape != (len(packed), len(self.accessions)) or not np.isfinite(result).all():
            raise RuntimeError("Invalid response scores.")
        return result

    def annotate(self, smiles: Sequence[str], targets: Sequence[Sequence[str]]) -> list[list[float | None]]:
        """Attach by exact accession, leaving unrepresented proteins missing. Never reorder."""
        if len(targets) != len(smiles):
            raise ValueError("Expected a list of target accessions for each query.")
        scores = self.score(smiles)
        return [
            [float(row[self.index[name]]) if name in self.index else None for name in names]
            for row, names in zip(scores, targets, strict=True)
        ]
