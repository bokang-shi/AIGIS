import json, types
import numpy as np
from paths24 import sha, pin
from prepare import R, SIZE, KEY

"""Lightweight extension for 2025 projection seeds. Historical kernels remain immutable."""
from signals import Kernels
from operational import OUT, HISTORY

FOLDER = OUT / "kernels_2025"


class Matrix:
    """Index two mmap-backed arrays as a concatenation without duplicating the base bank."""

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.offset = x.shape[0]
        assert x.shape[1:] == y.shape[1:] and x.dtype == y.dtype
        self.shape = (x.shape[0] + y.shape[0], x.shape[1])
        self.dtype = x.dtype

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, cols = np.broadcast_arrays(*key)
            ids = rows >= self.offset
            out = np.empty(rows.shape, self.x.dtype)
            out[~ids] = self.x[rows[~ids], cols[~ids]]
            out[ids] = self.y[rows[ids] - self.offset, cols[ids]]
            return out
        rows = np.asarray(key)
        ids = rows >= self.offset
        out = np.empty(rows.shape + (self.shape[1],), self.x.dtype)
        out[~ids] = self.x[rows[~ids]]
        out[ids] = self.y[rows[ids] - self.offset]
        return out


def extend(core=None, supplement=None):
    if core is None:
        core = Kernels()
    if supplement is None:
        supplement = Kernels(FOLDER)
    assert len(np.intersect1d(core.idx, supplement.idx)) == 0
    obj = types.SimpleNamespace()
    obj.idx = np.r_[core.idx, supplement.idx]
    obj.ptr = np.full(SIZE, -1, "i4")
    obj.ptr[obj.idx] = np.arange(len(obj.idx))
    obj.arr = {k: Matrix(v, supplement.arr[k]) for k, v in core.arr.items()}
    obj.bio = types.MethodType(Kernels.bio, obj)
    return obj


def live():
    meta = json.loads(pin(OUT / "kernel_receipt.json").read_text())
    assert meta["historical"] == sha(HISTORY) and meta["core"] == sha(R / "kernels/provenance.json")
    assert meta["extra"] == sha(FOLDER / "provenance.json") and meta["axis"] == KEY
    return extend()
