"""Endpoint-specific CPU inference with verified resources."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .._molecule import clean_smiles
from .resources import model_path, verify_model


class TransferPredictor:
    """Score the entire development index. The endpoint specifies the ranking task."""

    def __init__(self, model_dir: str | Path | None = None):
        self.directory = model_path(model_dir)
        self.info = verify_model(self.directory)
        try:
            from threadpoolctl import threadpool_limits

            from ._engine import Engine
        except ImportError as exc:
            raise ImportError(
                'Transfer inference needs the optional dependencies. Run python -m pip install ".[transfer]" from the checkout.'
            ) from exc
        self._threads = threadpool_limits
        with self._threads(limits=1, user_api="blas"):
            self._model = Engine(self.directory)

    def predict(self, smiles: str, *, endpoint: str, top_k: int = 10) -> dict:
        """Select a budget of targets, then order within that budget."""
        if endpoint not in ("affinity", "inhibition"):
            raise ValueError("Choose the affinity or inhibition endpoint.")
        if type(top_k) is not int or not 1 <= top_k <= self._model.n:
            raise ValueError(
                "top_k must be a positive integer within the protein index."
            )
        with self._threads(limits=1, user_api="blas"):
            return self._model.predict(clean_smiles(smiles), endpoint, top_k)

    def predict_many(
        self, smiles: Iterable[str], *, endpoint: str, top_k: int = 10
    ) -> list[dict]:
        if isinstance(smiles, str):
            raise TypeError("Pass an iterable of SMILES strings or use predict.")
        results = []
        for i, row in enumerate(smiles, 1):
            try:
                results.append(self.predict(row, endpoint=endpoint, top_k=top_k))
            except ValueError as exc:
                raise ValueError(f"Input {i}: {exc}") from exc
        if not results:
            raise ValueError("No molecules supplied.")
        return results
