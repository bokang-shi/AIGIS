"""An optional secondary index over the installed marginal and carrier evidence.

Each target owns a contiguous list of support and control entries. The index
stores no query-dependent features. Every request uses the original chemistry
bins, tie policy, exact excess calculation and conditional carrier solver.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys

import numpy as np

from . import acceleration as ac
from .installation import INDEX_KERNEL

_PROFILES = 953_394
_TARGETS = 2_117
_LINKS = 2_073_160
_BYTES = 33_187_500


def _library(folder):
    ac._check(Path(__file__).with_name("target_index.cpp"), INDEX_KERNEL)
    lib = ac._compile("target_index.cpp", include=folder)
    for func, integers, pointers in ((lib.prepare_index, 2, 8), (lib.scan_index, 5, 10)):
        func.argtypes = [ctypes.c_int] * integers + [ctypes.c_void_p] * pointers
        func.restype = ctypes.c_int
    return lib


def _index(lib, count, arrays):
    z, counts, ptr, target, code, decoy, support = arrays
    if (not 1 <= count <= _PROFILES or not 1 <= len(code) <= _LINKS
            or support.min() < 0 or support.max() > len(code)
            or int(support[0].sum()) != len(code) or int(support[-1].sum()) != len(code)):
        raise ValueError("Inconsistent marginal or permuted-control support.")
    start = np.empty(_TARGETS + 1, dtype="i4")
    longest = np.empty(_TARGETS, dtype="i4")
    events = np.empty(len(code) * 2, dtype="u8")
    args = (ptr, target, code, decoy, support, start, longest, events)
    status = lib.prepare_index(count, _TARGETS, *(v.ctypes.data for v in args))
    if (status or not np.array_equal(np.diff(start), support[0] + support[-1])
            or not np.array_equal(np.sort(longest), np.arange(_TARGETS))):
        raise ArithmeticError(f"Invalid historical target index ({status}).")
    for a in (start, longest, events):
        a.setflags(write=False)
    return z, counts, support, start, longest, events


class _Indexed(ac._Census):
    """Derive a read-only secondary index from the verified standard scanner."""

    def __init__(self, original):
        if type(original) is not ac._Census or original.count != _PROFILES:
            raise ValueError("The target index requires the verified established census.")
        self.source = original.source
        self.count = original.count
        carrier = self.source.dual.carrier
        folder = Path(sys.modules[type(carrier).__module__].__file__).resolve().parent
        self.lib = _library(folder)
        self.arrays = _index(self.lib, self.count, original.arrays)
        if sum(a.nbytes for a in self.arrays[-3:]) != _BYTES:
            raise ValueError("Unrecognised historical support bank.")

    def compute(self, fp, threads, *, sample=False):
        n = len(fp)
        if fp.dtype != np.uint8 or fp.shape != (n, 5, 256) or not 1 <= n <= 48 or not 1 <= threads <= 8:
            raise ValueError("Wrong chemistry dimensions or CPU budget.")
        x = np.require(fp, requirements=["C", "A"])
        summary = np.empty((n, 12, _TARGETS, 11), dtype="f4")
        local = np.empty((n, _TARGETS, 3, 15), dtype="f4")
        witness = np.empty((n, _TARGETS, 12), dtype="i4") if sample else None
        values = (x, *self.arrays, summary, local)
        status = self.lib.scan_index(self.count, n, _TARGETS, threads, 192,
                                     *(v.ctypes.data for v in values),
                                     witness.ctypes.data if sample else None)
        if status or not np.isfinite(summary).all() or not np.isfinite(local).all():
            raise ArithmeticError(f"Indexed evidence scan failed ({status}).")
        return summary, local, witness


def enable(models):
    """Replace only this worker's verified reader. Keep the original solver."""
    census = getattr(models.molecule.offer, "__self__", None)
    indexed = _Indexed(census)
    indexed.verify()
    models.molecule.offer = indexed.offer
