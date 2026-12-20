"""Bind one immutable input root per interpreter to protect loaded banks."""

import os
from pathlib import Path
from .. import biology as _biology, molecular as _molecular

__all__ = [
    "_biology",
    "_molecular",
    "_DATA",
    "NATIVE",
    "PH12",
    "PH13",
    "PH14",
    "PH15",
    "OUTPUTS",
    "SUPPLEMENT",
]

_DATA = Path(os.environ["AIGIS_ROOT"]).expanduser().resolve(strict=True)
PH12 = _DATA / "phase12_expansion_2026-12-16"
PH13 = _DATA / "phase13_2026-12-18"
PH14 = _DATA / "phase14_2026-12-19"
PH15 = _DATA / "phase15_2026-12-19"
OUTPUTS = PH13 / "competition/outputs"
SUPPLEMENT = _DATA / "phase15_promotion_2026-12-20"


def NATIVE(name):
    """Load only a compiled kernel from the explicitly configured build."""
    path = Path(os.environ["AIGIS_NATIVE"]).resolve(strict=True)
    return (path / (name + (".dll" if os.name == "nt" else ".so"))).resolve(strict=True)
