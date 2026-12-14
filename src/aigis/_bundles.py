"""Verify data-only resource bundles shared by both offline predictors."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .framework.artifacts import digest


def verify(root: Path, candidates: dict, kind: str) -> dict:
    """Verify the exact payload before loading any arrays or models."""
    if not root.is_dir():
        raise ValueError(
            f"Model directory does not exist: {root}. Run 'aigis {kind} install --help'."
        )
    settings = root / "settings.json"
    if not settings.is_file() or settings.is_symlink():
        raise ValueError(
            f"Missing or invalid settings.json. Use a released {kind} bundle."
        )
    key = digest(settings)
    match = [
        (name, spec)
        for name, spec in candidates.items()
        if spec["files"]["settings.json"] == key
    ]
    if len(match) != 1:
        raise ValueError(
            f"Unrecognised {kind} model settings. Check the bundle version."
        )
    name, spec = match[0]
    for filename, expected in spec["files"].items():
        path = root / filename
        if not path.is_file() or path.is_symlink() or digest(path) != expected:
            raise ValueError(f"Missing or damaged model file: {filename}")
    return {"bundle": name, "reference_view": spec["view"], "files": len(spec["files"])}


def install(archive: str | Path, root: Path, candidates: dict, kind: str) -> dict:
    """Verify an authorised, flat data-only ZIP in a staging directory, then publish it locally."""
    if root.exists() or root.is_symlink():
        raise FileExistsError(
            f"Destination already exists: {root}. Choose a new folder or use 'aigis {kind} verify'."
        )
    try:
        with ZipFile(Path(archive).expanduser()) as z:
            entries = z.infolist()
            names = {entry.filename for entry in entries}
            size = sum(e.file_size for e in entries)
            allowed = [
                r
                for r in candidates.values()
                if set(r["files"]) == names and r["unpacked_bytes"] == size
            ]
            if not allowed or len(entries) != len(names):
                raise ValueError(
                    "Expected a released data-only model ZIP with no extra or duplicate entries."
                )
            root.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root.parent, prefix=".aigis-") as tmp:
                stage = Path(tmp) / "model"
                stage.mkdir()
                total = 0
                for filename in sorted(allowed[0]["files"]):
                    # Build paths from the installed registry, never from an arbitrary archive path.
                    if Path(filename).name != filename:
                        raise ValueError("Invalid path in the model registry.")
                    sha = hashlib.sha256()
                    with z.open(filename) as src, (stage / filename).open("xb") as dst:
                        for chunk in iter(lambda: src.read(1024 * 1024), b""):
                            total += len(chunk)
                            if total > size:
                                raise ValueError("Unexpected model size.")
                            sha.update(chunk)
                            dst.write(chunk)
                    allowed = [
                        r for r in allowed if r["files"][filename] == sha.hexdigest()
                    ]
                    if not allowed:
                        raise ValueError(f"Model checksum failed for {filename}")
                info = verify(stage, candidates, kind)
                if root.exists() or root.is_symlink():
                    raise FileExistsError(f"Destination already exists: {root}")
                stage.rename(root)
    except (BadZipFile, RuntimeError, EOFError) as exc:
        raise ValueError(
            "Cannot open model archive. Check that it is a complete, unencrypted ZIP."
        ) from exc
    return info
