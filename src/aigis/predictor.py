"""One local entry point for general and endpoint-specific target rankings."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from .compact import CompactPredictor
from .transfer import TransferPredictor


class TargetPredictor:
    """Load verified bundles once, then choose the scientific question for each query.

    Explicit directories take precedence. With no paths, use AIGIS_COMPACT_DIR
    and/or AIGIS_TRANSFER_DIR. With a compact and a fused paired bundle, General
    uses both. Pass general_mode="compact" to reproduce the compact ranking.
    """

    def __init__(
        self,
        *,
        compact_dir: str | Path | None = None,
        transfer_dir: str | Path | None = None,
        general_mode: str = "auto",
    ):
        if general_mode not in ("auto", "compact", "integrated"):
            raise ValueError("general_mode must be auto, integrated or compact.")
        if compact_dir is None and transfer_dir is None:
            compact_dir = os.environ.get("AIGIS_COMPACT_DIR")
            transfer_dir = os.environ.get("AIGIS_TRANSFER_DIR")
        if not compact_dir and not transfer_dir:
            raise ValueError("Configure a compact or transfer model directory.")
        self.compact = CompactPredictor(compact_dir) if compact_dir else None
        self.transfer = TransferPredictor(transfer_dir) if transfer_dir else None
        self.general = self.compact
        self.general_mode = "compact" if self.compact else None
        compatible = (
            self.compact
            and self.transfer
            and self.transfer.info["bundle"] == "transfer-fused34-01"
        )
        if general_mode == "integrated" and not compatible:
            raise ValueError(
                "Integrated General requires compact and transfer-fused34-01 bundles."
            )
        if compatible and general_mode != "compact":
            from ._general import IntegratedGeneral

            self.general = IntegratedGeneral(self.compact, self.transfer)
            self.general_mode = "integrated"

    @property
    def tasks(self) -> tuple[str, ...]:
        return (("general",) if self.compact else ()) + (
            ("affinity", "inhibition") if self.transfer else ()
        )

    def _resolve(self, task):
        if task not in self.tasks:
            raise ValueError(
                "Choose an installed task from " + ", ".join(self.tasks) + "."
            )
        if task == "general":
            return self.general, {}
        return self.transfer, {"endpoint": task}

    def predict(self, smiles: str, *, task: str = "general", top_k: int = 10) -> dict:
        client, args = self._resolve(task)
        return client.predict(smiles, top_k=top_k, **args)

    def predict_many(
        self, smiles: Iterable[str], *, task: str = "general", top_k: int = 10
    ) -> list[dict]:
        client, args = self._resolve(task)
        return client.predict_many(smiles, top_k=top_k, **args)
