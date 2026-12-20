"""Lossless storage for experiments sharing an immutable set of expanded candidates.

Each entry stores one target-addressed XOR against a sibling full panel. No
labels or rounded values are needed to reconstruct the original float32 bits.
"""

from pathlib import Path

import numpy as np

from aigis.phase15.molecular.assets import sha256
from aigis.phase17.slates import Slate


def sibling(root, folder):
    parent = Path(root).resolve()
    if (
        not folder
        or folder in {".", ".."}
        or "/" in folder
        or "\\" in folder
        or ":" in folder
    ):
        raise ValueError("A reference must name one sibling run")
    other = (parent.parent / folder).resolve()
    if other == parent or other.parent != parent.parent:
        raise ValueError("A distinct sibling is required")
    return other


def align(original, ids, names):
    """Return indices to original rows by candidate ID, including empty slots."""
    if names != original.names:
        raise ValueError("Column definitions differ from the reference run")
    if (
        len(ids) != len(original.ids)
        or ids.ndim != 2
        or ids.min() < -1
        or original.ids.min() < -1
    ):
        raise ValueError("Different rows or unknown slot markers")
    size = max(int(original.ids.max()), int(ids.max())) + 1
    if size > 1000000:
        raise ValueError("Unexpected target range")
    rows = np.arange(len(ids))[:, None]
    index = np.full((len(ids), size + 1), -1, "i4")
    index[rows, original.ids] = np.arange(original.ids.shape[1])
    index[:, -1] = -1
    return index[rows, ids]


def transform(slate, reference, *, difference=None):
    """Reversible on all float32 bit patterns. Only one column is aligned at a time."""
    if slate.x.dtype != np.float32 or reference.x.dtype != np.float32:
        raise TypeError("Expected native float32")
    if len(slate.names) == len(reference.names):
        columns = range(len(slate.names))
    else:
        if (
            len(set(slate.names)) != len(slate.names)
            or len(set(reference.names)) != len(reference.names)
            or not set(slate.names).issubset(reference.names)
        ):
            raise ValueError("No matching reference for some columns")
        columns = [reference.names.index(k) for k in slate.names]
    ix = align(
        reference,
        slate.ids,
        reference.names if len(slate.names) < len(reference.names) else slate.names,
    )
    rows = np.arange(len(ix))[:, None]
    shape = (len(slate.names), 4, *ix.shape)
    if difference is None:
        delta = np.empty(shape, dtype=np.uint8)
    elif difference.shape != shape or difference.dtype != np.uint8:
        raise ValueError("Invalid delta layout")
    for i, source in enumerate(columns):
        ref = reference.x[:, :, source].view(np.uint32)
        mask = ref[rows, ix]
        mask[ix < 0] = 0
        if difference is None:
            bits = slate.x[:, :, i].view(np.uint32) ^ mask
            delta[i] = bits.view(np.uint8).reshape(*ix.shape, 4).transpose(2, 0, 1)
        else:
            bits = (
                np.ascontiguousarray(difference[i].transpose(1, 2, 0))
                .view(np.uint32)
                .reshape(ix.shape)
            )
            slate.x[:, :, i] = (bits ^ mask).view(np.float32)
    if difference is None:
        return delta
    return slate


def read_panel(file, expect=None):
    path = Path(file)
    if expect is not None and sha256(path) != expect:
        raise ValueError("Reference changed since the cache was built")
    with np.load(path, allow_pickle=False) as z:
        q = z["query"]
        names = tuple(z["names"].tolist())
        ids = z["ids"]
        if "x" in z:
            return q, Slate(ids, names, z["x"].transpose(1, 2, 0))
        if expect is not None:
            raise ValueError("Chained references are not supported")
        ref = (
            sibling(path.parent.parent, str(z["relative"].item()))
            / path.parent.name
            / path.name
        )
        oq, base = read_panel(ref, str(z["digest"].item()))
        if not np.array_equal(q, oq):
            raise ValueError("Query identifiers differ in the reference run")
        empty = Slate(ids, names, np.empty((*ids.shape, len(names)), dtype=np.float32))
        result = transform(empty, base, difference=z["delta"])
        return q, result


def save_panel(dest, query, slate, *, relative=None):
    path = Path(dest)
    values = {"ids": slate.ids, "query": query, "names": np.asarray(slate.names)}
    if relative is None:
        values["x"] = np.ascontiguousarray(slate.x.transpose(2, 0, 1))
    else:
        file = sibling(path.parent.parent, relative) / path.parent.name / path.name
        digest = sha256(file)
        oq, base = read_panel(file, digest)
        if not np.array_equal(oq, query):
            raise ValueError("Queries differ from the reference experiment")
        values.update(relative=relative, digest=digest, delta=transform(slate, base))
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.rename(path)
