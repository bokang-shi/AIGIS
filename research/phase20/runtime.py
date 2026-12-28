"""Create an isolated, verified import layout for one private native worker."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .interface import checked_json, digest, write_new

SOURCE_MANIFEST = "b7410d4f926f21f3bea0c4eeaf9dd82b22a9ea9605446c6576e96bd89ca7d25f"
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
