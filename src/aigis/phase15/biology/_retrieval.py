"""Exact per-target mean Dice, runner-up and Morgan maxima from packed fingerprints.

The full W pass is streamed. The optional native routine implements the same reduction
for longer batches, including the 3,072-ligand calibration run.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from ._resources import (
    N,
    SOURCES,
    directory,
    packed_bank,
    read,
    shared_axis,
    sparse_axis,
)


_BIT_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    1, dtype=np.uint8
)


def fingerprints(five):
    five = np.asarray(five)
    if (
        five.dtype != np.uint8
        or five.ndim != 3
        or five.shape[1:] != (5, 256)
        or len(five) == 0
    ):
        raise ValueError(
            "Expected nonempty packed uint8 fingerprints with shape [queries, 5, 256]."
        )
    return np.ascontiguousarray(five)


def popcounts(five):
    return _BIT_COUNTS[five].sum(-1, dtype=np.int32).astype("f")


def _intersection(block, view):
    """Vectorised uint64 SWAR count on NumPy 1.26, which predates np.bitwise_count."""
    x = block & view
    x -= (x >> 1) & np.uint64(0x5555555555555555)
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x *= np.uint64(0x0101010101010101)
    return (x >> 56).sum(1, dtype=np.uint32).astype("f")


def _grouped_numpy(q, counts, reference, sizes, ptr):
    # ptr indexes a target-sorted list with no empty intervals. Distinct ligands
    # with the same similarity still contribute both a best and second-best score.
    begin = ptr[:-1]
    group = np.repeat(np.arange(len(begin)), np.diff(ptr))
    out = np.zeros((len(q), len(begin), 3), "f")
    for row, query in enumerate(q):
        total = np.zeros(len(reference), "f")
        for view in range(5):
            n = _intersection(reference[:, view], query[view])
            similarity = (n + n) / np.maximum(1.0, sizes[:, view] + counts[row, view])
            if view == 0:
                out[row, :, 2] = np.maximum.reduceat(similarity, begin)
            total += similarity
        peak = np.maximum.reduceat(total, begin)
        leaders = total == peak[group]
        tie = np.add.reduceat(leaders, begin, dtype=np.int32) > 1
        total[leaders] = 0
        second = np.maximum.reduceat(total, begin)
        second[tie] = peak[tie]
        out[row, :, 0] = peak * np.float32(0.2)
        out[row, :, 1] = second * np.float32(0.2)
    return out


class NativeScan:
    """Explicit opt-in for a locally compiled copy of phase15/native/scan.cpp."""

    def __init__(self, library):
        self.lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self.run = self.lib.aigis_scan_groups
        self.run.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 6
        self.run.restype = ctypes.c_int

    def __call__(self, q, counts, reference, sizes, ptr):
        n = len(ptr) - 1
        if (
            q.dtype != np.uint64
            or q.shape != (len(q), 5, 32)
            or counts.dtype != np.float32
            or counts.shape != (len(q), 5)
            or reference.dtype != np.uint64
            or reference.shape != (len(reference), 5, 32)
            or sizes.dtype != np.float32
            or sizes.shape != (len(reference), 5)
            or ptr.dtype != np.int32
            or ptr.ndim != 1
            or n < 1
            or ptr[0] != 0
            or ptr[-1] != len(reference)
            or np.any(ptr[1:] < ptr[:-1])
        ):
            raise ValueError("Invalid target-conditional scan buffers.")
        out = np.empty((len(q), n, 3), "f")
        args = q, counts, ptr, reference, sizes, out
        if not all(v.flags.c_contiguous for v in args):
            raise ValueError("Native scan requires contiguous buffers.")
        if self.run(len(q), n, *(v.ctypes.data for v in args)):
            raise RuntimeError("Native scan rejected the supplied buffers.")
        return out


def _gather(path, rows):
    """Read a 16-ligand interleaved bank without copying the entire matrix."""
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        matrix.dtype != np.uint64
        or matrix.shape[0] != 5
        or matrix.shape[2:] != (32, 16)
    ):
        raise ValueError("Invalid packed reference layout.")
    if np.any((rows < 0) | (rows >= matrix.shape[1] * 16)):
        raise ValueError("Reference row outside the fingerprint bank.")
    batch = np.empty((len(rows), 5, 32), dtype=np.uint64)
    blocks, offsets = divmod(rows, 16)
    for view in range(5):
        batch[:, view] = matrix[view, blocks, :, offsets]
    return batch


def _panel(root, source, era, targets):
    folder = directory(root, source, era)
    row_ptr, signed = packed_bank(root, source, era)
    shape = read(folder / "shape.npz", "rc", "n")
    n = int(shape["n"])
    if len(row_ptr) != n + 1 or shape["rc"].shape[0] < 5 or shape["rc"].shape[1] < n:
        raise ValueError(f"{source} reference matrix does not match the ligand bank.")
    position = np.full(N, -1, np.int32)
    position[targets] = np.arange(len(targets))
    col = position[np.where(signed < 0, -signed - 1, signed)]
    ok = col >= 0
    row = np.repeat(np.arange(n, dtype=np.int32), np.diff(row_ptr))[ok]
    # Keep active and weak annotations separate after target lookup.
    group = col[ok] + (signed[ok] < 0).astype(np.int32) * len(targets)
    support = (
        np.bincount(group, minlength=2 * len(targets)).reshape(2, -1).astype(np.int32)
    )
    return folder / "matrix.npy", shape["rc"], row, group, support


def _merge(current, fresh):
    """Merge exact best, second best and Morgan best for disjoint reference blocks."""
    fresh[..., 1] = np.maximum(
        np.maximum(fresh[..., 1], current[..., 1]),
        np.minimum(fresh[..., 0], current[..., 0]),
    )
    fresh[..., 0] = np.maximum(fresh[..., 0], current[..., 0])
    fresh[..., 2] = np.maximum(fresh[..., 2], current[..., 2])
    return fresh


def scan_targets(
    root, five, targets, source="W", era="all", *, native=None, chunk=32768
):
    """Scan every relevant source record and return P[n,t,3], N[n,t] and counts[2,t]."""
    query = fingerprints(five)
    targets = np.asarray(targets)
    if (
        targets.ndim != 1
        or not len(targets)
        or np.any((targets < 0) | (targets >= N))
        or len(np.unique(targets)) != len(targets)
    ):
        raise ValueError("Expected unique, global protein positions.")
    if chunk <= 0:
        raise ValueError("Reference block size must be positive.")
    path, sizes, row, group, support = _panel(root, source, era, targets)
    count = popcounts(query)
    fp = query.view(np.uint64)
    score = native if native is not None else _grouped_numpy
    n = len(targets)
    result = np.zeros((len(fp), 2 * n, 3), "f")
    for start in range(0, len(row), chunk):
        sl = slice(start, start + chunk)
        g = group[sl]
        order = np.argsort(g, kind="stable")
        groups, counts = np.unique(g, return_counts=True)
        ptr = np.r_[0, counts.cumsum()].astype(np.int32)
        refs = row[sl][order]
        bank = _gather(path, refs)
        sizes0 = np.ascontiguousarray(sizes[:5, refs].T, "f")
        if not np.array_equal(popcounts(bank[:16].view("u1")), sizes0[:16]):
            raise ValueError("Packed ligand bits and stored counts disagree.")
        for q0 in range(0, len(fp), 512):
            batch = slice(q0, q0 + 512)
            current = result[batch, groups]
            value = score(fp[batch], count[batch], bank, sizes0, ptr)
            result[batch, groups] = _merge(current, value)
    return result[:, :n].copy(), result[:, n:, 0].copy(), support


def sparse_scan(root, five, era="all", *, wide=None, native=None):
    """Retrieve W, C, P23 and B active evidence plus W, C and P23 weak evidence.

    Passing the full (P,N,C) result of GatedTransfer.scan as wide reuses W exactly.
    """
    five = fingerprints(five)
    targets = sparse_axis(root)
    out = {"t": targets}
    for source in SOURCES:
        if source == "W" and wide is not None:
            pos, neg, counts = wide
            u = shared_axis(root)
            if (
                pos.shape != (len(five), len(u), 3)
                or neg.shape != pos.shape[:2]
                or counts.shape != (2, len(u))
            ):
                raise ValueError("Wide scan is not aligned with this molecular batch.")
            loc = np.searchsorted(u, targets)
            pos, neg, counts = pos[:, loc], neg[:, loc], counts[:, loc]
        else:
            pos, neg, counts = scan_targets(
                root, five, targets, source, era, native=native
            )
        out[source] = pos
        out[source + "_support"] = counts[0]
        if source != "B":
            out["-" + source] = neg[:, :, None]
            out["-" + source + "_support"] = counts[1]
    return out
