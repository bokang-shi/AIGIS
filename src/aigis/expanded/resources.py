"""Manage offline expanded resources. Only release-pinned files are read by the ranker."""

from __future__ import annotations

import json
import os
from importlib.resources import files
from pathlib import Path

from .. import _bundles


def registry() -> dict:
    """Known data releases with no network or account dependency."""
    return json.loads(
        files(__package__).joinpath("bundles.json").read_text(encoding="utf-8")
    )


def model_path(directory: str | Path | None = None) -> Path:
    path = directory or os.environ.get("AIGIS_EXPANDED_DIR")
    if not path:
        raise ValueError(
            "Pass --model-dir or set AIGIS_EXPANDED_DIR to an installed model directory."
        )
    return Path(path).expanduser()


def verify_model(directory: str | Path | None = None) -> dict:
    """Check every file before inference."""
    return _bundles.verify(model_path(directory), registry(), "expanded")


def install_model(archive: str | Path, directory: str | Path | None = None) -> dict:
    """Install an approved local ZIP into a new directory."""
    return _bundles.install(archive, model_path(directory), registry(), "expanded")
