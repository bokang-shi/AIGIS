"""Create an isolated, verified import layout for one private native worker."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .interface import checked_json, digest, write_new

SOURCE_MANIFEST = "10e2c323e9bccb7c88308369f68c7485908e1f2931e1d285d3bdd29c4aa21eab"
ROOT = Path(__file__).resolve().parent.parent


@contextmanager
def installation():
    """No model data is staged here. The existing model installation stays read only."""
    raw = (ROOT / "phase20/native/assets.json").read_bytes()
    if digest(raw) != SOURCE_MANIFEST:
        raise ValueError("Unrecognised worker code manifest.")
    with TemporaryDirectory(prefix="inference_") as stage:
        base = Path(stage)
        for rel, expected in checked_json(raw).items():
            original = ROOT / rel
            content = original.read_bytes()
            if digest(content) != expected:
                raise ValueError(f"Source mismatch for {original.name}. Check LF line endings.")
            target = base / original.parent.name / original.name
            target.parent.mkdir(mode=0o700, exist_ok=True)
            write_new(target, content)
        yield base / "native"
