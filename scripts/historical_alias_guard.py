"""Offline preflight for the H receiver's exact historical Morgan alias stop.

Only the fingerprint array of the authenticated full history is read. This
companion cannot bypass the receiver or check every later specialist guard.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator as fg

from research.phase20.interface import Request, checked_json, digest, encode


HISTORY = "8ece33c3e916b17dcbffc28f8af22f2b77bf83f988b28b75d6369531ea86cbfc"
LIMIT = 1 << 20


class Screen(Request):
    # The longer limit is only for a preflight of a complete ordered library.
    established_limit = 5_120


def load_history(path: Path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Require the full history file.")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != HISTORY:
            raise ValueError("History digest mismatch.")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as data:
            packed = data["fp"]
    if packed.shape != (21_856, 5, 256) or packed.dtype != np.uint8:
        raise ValueError("Unexpected history layout.")
    return packed[:, 0].copy().view("V256").ravel()


def matches(words, known):
    """Return one-based positions. Preserve duplicates and the entire library."""
    generator = fg.GetMorganGenerator(radius=2, fpSize=2048)
    forms = [
        DataStructs.BitVectToBinaryText(generator.GetFingerprint(Chem.MolFromSmiles(item)))
        for item in words
    ]
    return (np.flatnonzero(np.isin(np.asarray(forms, dtype="V256"), known)) + 1).tolist()


def check(path: Path, history: Path):
    if rdBase.rdkitVersion != "2024.03.4":
        raise ValueError("Use RDKit 2024.03.4 for the pinned H receiver.")
    if not path.is_file() or path.is_symlink():
        raise ValueError("Require one request file.")
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("The request exceeds 1 MiB.")
    data = checked_json(raw)
    if (data.get("coverage") != "established" or data.get("objective") != "balanced"
            or data.get("response") is not False):
        raise ValueError("Require an established Balanced request without response.")
    request = Screen.parse(data)
    rows = matches(request.smiles, load_history(history))
    return dict(rule="historical-morgan-r2-exact", history_sha256=HISTORY,
                request_sha256=digest(raw), canonical_sha256=digest(request.tsv()),
                rdkit=rdBase.rdkitVersion, rows=request.size,
                overlap_rows_one_based=rows, status="refused" if rows else "clear")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = check(args.request, args.history)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    sys.stdout.write(encode(report).decode("ascii"))
    return 3 if report["overlap_rows_one_based"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
