"""File integrity checks required by the inference-only shared-report predictor."""
from pathlib import Path
import hashlib


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pin(p, digest):
    if sha(p) != digest:
        raise ValueError(f'Input signature {Path(p).name}')
    return p
