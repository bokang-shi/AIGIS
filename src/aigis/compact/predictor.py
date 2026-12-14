"""Public CPU predictor. Loading a model never runs training code."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .._molecule import clean_smiles
from .resources import model_path, verify_model


class CompactPredictor:
    """Rank targets using a verified compact model. Reuse an instance for multiple molecules."""

    def __init__(self, model_dir: str | Path | None = None):
        self.directory = model_path(model_dir)
        self.info = verify_model(self.directory)
        try:
            from threadpoolctl import threadpool_limits

            from ._engine import Engine
        except ImportError as exc:
            raise ImportError(
                'Compact inference needs the optional dependencies. Run python -m pip install ".[compact]" from the checkout.'
            ) from exc
        self._threads = threadpool_limits
        with self._threads(limits=1, user_api="blas"):
            self._model = Engine(self.directory)
        if self._model.db.view != self.info["reference_view"]:
            raise ValueError("Unexpected reference filter in the compact model.")

    def predict(self, smiles: str, top_k: int = 10) -> dict:
        """Return up to top_k candidates in rank order. Scores are relative to this query."""
        if type(top_k) is not int or not 1 <= top_k <= len(self._model.db.global_index):
            raise ValueError(
                "top_k must be a positive integer within the protein index."
            )
        text = clean_smiles(smiles)
        with self._threads(limits=1, user_api="blas"):
            row = self._model.predict(text, top=top_k)
        row["bundle"] = self.info["bundle"]
        row["requested_targets"] = top_k
        row["protein_index_size"] = len(self._model.db.global_index)
        row["candidate_universe_size"] = len(self._model.axis)
        return row

    def predict_many(self, smiles: Iterable[str], top_k: int = 10) -> list[dict]:
        """Return results in input order. Report the failing position for an invalid structure."""
        if isinstance(smiles, str):
            raise TypeError(
                "Pass a sequence to predict_many or a single string to predict."
            )
        output = []
        for i, text in enumerate(smiles, 1):
            try:
                output.append(self.predict(text, top_k=top_k))
            except ValueError as exc:
                raise ValueError(f"Input {i}: {exc}") from exc
        if not output:
            raise ValueError("No molecules supplied.")
        return output
