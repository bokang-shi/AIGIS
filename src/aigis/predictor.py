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
    and/or AIGIS_TRANSFER_DIR and AIGIS_EXPANDED_DIR. An expanded-only setup
    uses the regular task names. When combined with older bundles, choose
    expanded, expanded-affinity or expanded-inhibition explicitly.
    Use task="fusion" with a fusion_dir or AIGIS_FUSION_DIR.
    With a compact and a fused paired bundle, General
    uses both. Pass general_mode="compact" to reproduce the compact ranking.
    """

    def __init__(
        self,
        *,
        compact_dir: str | Path | None = None,
        transfer_dir: str | Path | None = None,
        general_mode: str = "auto",
        expanded_dir: str | Path | None = None,
        fusion_dir: str | Path | None = None,
    ):
        if general_mode not in ("auto", "compact", "integrated"):
            raise ValueError("general_mode must be auto, integrated or compact.")
        if compact_dir is None and transfer_dir is None and expanded_dir is None and fusion_dir is None:
            compact_dir = os.environ.get("AIGIS_COMPACT_DIR")
            transfer_dir = os.environ.get("AIGIS_TRANSFER_DIR")
            expanded_dir = os.environ.get("AIGIS_EXPANDED_DIR")
            fusion_dir = os.environ.get("AIGIS_FUSION_DIR")
        if not any((compact_dir, transfer_dir, expanded_dir, fusion_dir)):
            raise ValueError("Configure a compact, transfer, expanded or fusion model directory.")
        self.fusion = None
        if fusion_dir:
            from .fusion import FusionPredictor

            self.fusion = FusionPredictor(fusion_dir)
        self.expanded = None
        if expanded_dir:
            from .expanded import ExpandedPredictor
            self.expanded = ExpandedPredictor(expanded_dir)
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
        standard = (("general",) if self.compact else ()) + (
            ("affinity", "inhibition") if self.transfer else ()
        )
        if self.expanded:
            if standard:
                standard += ("expanded", "expanded-affinity", "expanded-inhibition")
            else:
                standard = ("general", "affinity", "inhibition")
        return (("fusion",) if self.fusion else ()) + standard

    def _resolve(self, task, exclude=()):
        if task not in self.tasks:
            raise ValueError(
                "Choose an installed task from " + ", ".join(self.tasks) + "."
            )
        if task == "fusion":
            if exclude:
                raise ValueError("Exclusions require an expanded task.")
            return self.fusion, {}
        if self.expanded and (task.startswith("expanded") or not (self.compact or self.transfer)):
            mode = "general" if task == "expanded" else task.removeprefix("expanded-")
            return self.expanded, {"task": mode, "exclude": exclude}
        if exclude:
            raise ValueError("Exclusions require an expanded task.")
        if task == "general":
            return self.general, {}
        return self.transfer, {"endpoint": task}

    def predict(self, smiles: str, *, task: str = "general", top_k: int = 10, exclude=()) -> dict:
        client, args = self._resolve(task, exclude)
        return client.predict(smiles, top_k=top_k, **args)

    def predict_many(
        self, smiles: Iterable[str], *, task: str = "general", top_k: int = 10, exclude=()
    ) -> list[dict]:
        client, args = self._resolve(task, exclude)
        return client.predict_many(smiles, top_k=top_k, **args)
