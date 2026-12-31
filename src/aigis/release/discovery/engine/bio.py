"""Aligned sequence and embedding channels for the Established axis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse as sp


LEGACY = ("seq", "esm", "family", "mf", "pathway", "physical")
DEFAULT = ("seq", "esm", "family", "pfam", "mf", "pathway", "physical", "structure", "pocket")
SEQUENCE = ("seq", "esm")
SCHEMA = "aigis-protein-view-v1"


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _axis(root, axis, accessions, strict):
    names = (Path(root) / (axis + ".txt")).read_text(encoding="ascii").splitlines()
    index = {k: i for i, k in enumerate(names)}
    if len(index) != len(names) or not names:
        raise ValueError("Invalid protein axis.")
    if isinstance(accessions, (str, bytes)):
        raise TypeError("Pass a sequence of accessions, not one string.")
    actual = names if accessions is None else list(accessions)
    if not all(isinstance(k, str) and k for k in actual):
        raise ValueError("Expected nonempty UniProt accessions.")
    if len(actual) != len(set(actual)):
        raise ValueError("Resolve duplicate accessions before loading protein similarities.")
    row = np.asarray([index.get(k, -1) for k in actual], np.int32)
    if strict and (row < 0).any():
        missing = [k for k, i in zip(actual, row) if i < 0]
        raise KeyError("Outside " + axis + " axis: " + ", ".join(missing[:8]))
    return len(index), row


def _keys(channels, default):
    chosen = default if channels is None else (channels,) if isinstance(channels, str) else tuple(channels)
    if len(chosen) != len(set(chosen)) or any(
        not isinstance(k, str) or not k.replace("_", "").isalnum() for k in chosen
    ):
        raise ValueError("Invalid or repeated channel name.")
    return chosen


def load_legacy(root, accessions=None, channels=None, *, strict=True, verify=False):
    """Original AIGIS six protein-only views in the given order as float32 CSR.

    ESM is signed. There is no truncation, clipping, or rank rescaling. With
    accessions=None the axis is legacy.txt, all 2,637 before eligibility masking.
    """
    root = Path(root)
    size, row = _axis(root, "legacy", accessions, strict)
    keys = _keys(channels, LEGACY)
    if not set(keys).issubset(LEGACY):
        raise KeyError("Only six original AIGIS channels are available.")
    path = root / "legacy.npz"
    meta = json.loads((root / "legacy.json").read_text(encoding="utf8"))
    if (
        meta["schema"] != SCHEMA
        or meta["axis_sha256"] != _sha(root / "legacy.txt")
        or meta["bytes"] != path.stat().st_size
        or (verify and meta["sha256"] != _sha(path))
    ):
        raise ValueError("Legacy bundle or order differs from the recorded version.")
    result = {}
    with np.load(path, allow_pickle=False) as z:
        good = np.flatnonzero(row >= 0)
        for key in keys:
            x = z[key]
            if (
                x.shape != (size, size)
                or x.dtype != np.float32
                or x.diagonal().any()
                or not np.isfinite(x).all()
            ):
                raise ValueError("Malformed historical protein channel: " + key)
            if len(good) == len(row):
                y = sp.csr_matrix(x[np.ix_(row, row)])
            else:
                sub = sp.coo_matrix(x[np.ix_(row[good], row[good])])
                y = sp.csr_matrix((sub.data, (good[sub.row], good[sub.col])), shape=(len(row), len(row)))
            result[key] = y
    return result
