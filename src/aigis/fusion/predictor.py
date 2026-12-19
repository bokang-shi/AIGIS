"""One offline ranking for human proteins from the two molecular evidence sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .resources import model_path, verify_model


class FusionPredictor:
    """Rank by combined evidence. The same ordering is used for every requested list length."""

    def __init__(self, model_dir: str | Path | None = None):
        self.directory = model_path(model_dir)
        self.info = verify_model(self.directory)
        try:
            from threadpoolctl import threadpool_limits
            from ._engine import Engine
        except ImportError as exc:
            raise ImportError("Install AIGIS with the fusion extra.") from exc
        self._limit = threadpool_limits
        self.settings = json.loads((self.directory / "settings.json").read_text(encoding="utf-8"))
        self._engine = Engine(self.directory, self.settings)

    def predict(self, smiles: str, top_k: int = 10) -> dict:
        """Predict targets for one parent molecule."""
        return self.predict_many([smiles], top_k)[0]

    def predict_many(self, smiles: Iterable[str], top_k: int = 10) -> list[dict]:
        """Rank a batch in input order, reusing one set of model resources."""
        from ..expanded._engine import inputs

        if type(top_k) is not int or not 1 <= top_k <= self.settings["eligible"]:
            raise ValueError(f"Choose a target count between 1 and {self.settings['eligible']}.")
        if isinstance(smiles, str):
            raise ValueError("Use predict for one SMILES or provide a sequence of molecules.")
        values = []
        with self._limit(limits=1, user_api="blas"):
            for text in smiles:
                features, canonical, disconnected = inputs(text)
                entries = self._engine.rank(features, top_k)
                values.append(
                    {
                        "parent_smiles": canonical,
                        "disconnected_input": disconnected,
                        "bundle": self.info["bundle"],
                        "reference_view": self.info["reference_view"],
                        "integration": "fusion",
                        "task": "fusion",
                        "score_type": self.settings["score_type"],
                        "candidate_count": self.settings["eligible"],
                        "candidate_universe_size": self.settings["eligible"],
                        "requested_targets": top_k,
                        "targets": entries,
                    }
                )
        return values
