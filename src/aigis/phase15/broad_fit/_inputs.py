"""Locate the immutable Broad training inputs without opening evaluation outcomes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..biology._resources import competition, read, tissue


BASE_TREES = frozenset(("noedges", "plain", "small", "whole"))
GROW_TREES = frozenset(
    ("gactive", "gdeep", "gentry", "gnoedge", "gpositive", "gprot", "grow")
)
STUDY_TREES = frozenset(
    ("sbase", "sbio", "sboost", "sdeep", "sdose", "slate", "spaper", "ssource")
)
HEADS = frozenset(("competitive", "views", "reverse", "wide", "margin", "prior"))
LISTS = frozenset(("lbase", "ldense", "lflat", "lgraph", "lhot"))
BROAD_TARGETS = 7546
STAGES = ("heads", "trees", "lists", "all")


def folder(root):
    return competition(root) / "breadth"


def bind(root):
    """The shared inference modules bind their data paths when first imported."""
    root = Path(root).expanduser().resolve(strict=True)
    current = os.environ.get("AIGIS_ROOT")
    if current and Path(current).expanduser().resolve() != root:
        raise ValueError(
            "The Broad fit and the loaded inference stack must have the same AIGIS_ROOT."
        )
    os.environ["AIGIS_ROOT"] = str(root)
    from .._stack._location import _DATA

    if _DATA != root:
        raise ValueError("Start a new process to switch the training root.")
    return root


def expected_members():
    """Identifiers include the molecular seed, plus rounds or epoch for rankers."""
    deep = {"gdeep": 1000, "sdeep": 1000, "sboost": 1225, "slate": 1300}
    return {
        "nets": {
            f"{key}_{7153 if key in ('competitive', 'views', 'reverse') else 7105}"
            for key in HEADS
        },
        "models": (
            {f"{key}_2063_210" for key in BASE_TREES}
            | {f"{key}_2261_{deep.get(key, 1125)}" for key in GROW_TREES | STUDY_TREES}
        ),
        "sets": {f"{key}_8641_{24 if key == 'lgraph' else 32}" for key in LISTS},
    }


def read_lock(root):
    """Validate identifiers in the private frozen configuration before using them as paths."""
    lock = json.loads((folder(root) / "frozen.json").read_text(encoding="utf-8"))
    if lock["cache"] != "v2" or lock["era"] != "all" or len(lock["fields"]) != 203:
        raise ValueError("Unrecognised Broad field bank.")
    for key, allowed in expected_members().items():
        names = lock[key]
        if len(names) != len(allowed) or set(names) != allowed:
            raise ValueError(f"Missing or unexpected Broad {key}.")
    return lock


def inventory(root, stage="all", era="all"):
    """Yield exactly the input paths needed for a fit from the archived features."""
    if stage not in STAGES or era not in ("all", "early"):
        raise ValueError("Unknown Broad fit stage or reference horizon.")
    out = competition(root)
    w = folder(root)
    yield w / "frozen.json"
    yield w / "table.npz"
    yield w / "parts.npz"
    yield out / "ppb36" / "axes.tsv"
    if stage in ("heads", "all"):
        yield w / "weak.npz"
        yield w / era / "matrix.npy"
        yield w / era / "shape.npz"
    if stage in ("trees", "lists", "all"):
        yield w / "grow" / "rows.npz"
        for i in range(0, 61440, 1024):
            yield w / "grow" / "fields" / f"{i:06d}.npz"
    if stage in ("trees", "all"):
        for i in range(0, 61440, 1024):
            yield w / "support" / "grow" / f"{i:06d}.npz"
        for i in range(0, 24576, 1024):
            yield w / "dev" / "v2" / f"{i:06d}.npz"
    if stage in ("lists", "all"):
        yield w / "early" / "links.npz"
        yield out.parent / "external" / "17628968" / "TARGETCLASSIFICATION_2nd.txt"
        yield tissue(root)


def development_rows(root, grow):
    w = folder(root)
    if grow:
        rows = read(w / "grow/rows.npz", "grow", "order")
        if not np.array_equal(np.sort(rows["order"]), np.arange(len(rows["grow"]))):
            raise ValueError("Invalid growth-row permutation.")
        # The selected models used all rows sorted by their position in the feature cache.
        rows = rows["grow"]
    else:
        rows = read(w / "parts.npz", "dev")["dev"]
    n = 61440 if grow else 24576
    if rows.shape != (n,) or rows.min() < 0 or len(np.unique(rows)) != n:
        raise ValueError("Missing or duplicated Broad development rows.")
    return rows


def truth(root, rows):
    from scipy.sparse import csr_matrix

    d = read(folder(root) / "table.npz", "q", "t", "m")
    return csr_matrix(
        (np.ones(len(d["q"]), "f"), (d["q"], d["t"])),
        shape=(len(d["m"]), BROAD_TARGETS),
    )[rows]


def labels(truth_matrix, candidates):
    """Candidate positives and full per-molecule label counts before truncation."""
    if len(candidates) != truth_matrix.shape[0]:
        raise ValueError("The candidate rows and indexed labels disagree.")
    row = np.repeat(np.arange(len(candidates)), candidates.shape[1])
    y = np.asarray(truth_matrix[row, candidates.ravel()]).reshape(candidates.shape)
    return y.astype("i1"), np.diff(truth_matrix.indptr)


def blocks(root, lock, grow, extra, rows):
    """Read one original 1,024-row tile at a time and check all candidate axes."""
    w = folder(root)
    source = w / "grow/fields" if grow else w / "dev" / lock["cache"]
    if extra and not grow:
        raise ValueError("Additional study fields are only defined on the growth arm.")
    width = 24 if grow else 80
    columns = None
    for start in range(0, rows, 1024):
        path = source / f"{start:06d}.npz"
        tile = read(path, "x", "ix", "names", "keys")
        if list(tile["keys"]) != lock["nets"] or list(tile["names"]) != lock["fields"]:
            raise ValueError(f"Broad training schema mismatch at {path.name}.")
        length = min(rows - start, 1024)
        ids, x = tile["ix"][:length], tile["x"][:length]
        names = tile["names"].tolist()
        if ids.shape != (length, width) or x.shape != (*ids.shape, len(names)):
            raise ValueError(f"Missing rows in {path.name}.")
        if ids.min() < 0 or ids.max() >= BROAD_TARGETS:
            raise ValueError("Broad candidate ID outside range.")
        if extra:
            more = read(w / "support/grow" / path.name, "x", "ix", "names")
            if not np.array_equal(ids, more["ix"][:length]):
                raise ValueError("Misaligned study and base candidates.")
            x = np.concatenate((x, more["x"][:length]), axis=2)
            names += more["names"].tolist()
        if columns is not None and names != columns:
            raise ValueError("Broad feature columns changed between tiles.")
        columns = names
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Nonfinite or mistyped Broad features.")
        yield start, ids, x, names
