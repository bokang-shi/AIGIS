"""Rerank positions 4–10 with evidence from individually measured historical neighbours."""
from __future__ import annotations
from pathlib import Path
import ctypes
import subprocess
import tempfile

import numpy as np
from scipy.special import expit

from .joint.check import verify

KERNEL = "ceeb339e09d74de31ba0bae4e3a37c61dfc9d3c7708996fb7616f184cb05a64f"
SIGNALS = ("direct", "protein", "consensus")


def ordered(values, limit=10):
    return np.argsort(-values, axis=1, kind="stable")[:, :limit]


def weights(logits, names):
    """Use every eligible target when normalizing each independent molecular estimate."""
    keys = list(names)
    if (logits.ndim != 3 or logits.shape[2] != len(keys) or len(set(keys)) != len(keys)
            or not set(SIGNALS).issubset(keys) or not np.isfinite(logits).all()):
        raise ValueError("Unexpected posterior signals.")
    block = expit(logits[:, :, [keys.index(k) for k in SIGNALS]].astype("f"))
    total = block.sum(axis=1, dtype=np.float64, keepdims=True)
    if not (total > 0).all():
        raise ValueError("Degenerate molecular evidence.")
    return (block / total).astype("f")


def combine(signal, active, weak):
    d, p, c = np.moveaxis(signal, 2, 0)
    rise = np.clip((active - .4) / .3, 0., 1.)
    local = rise * d + (1. - rise) * p
    penalty = np.minimum(np.clip((weak - .24) / .26, 0., 1.),
                         np.clip((weak - active) / .15, 0., 1.))
    return np.sqrt(local * c) * np.exp(-1.6 * penalty)


def select(signal, lookup):
    """Exact decision without querying weak or active history for every receptor.

    Start with 32 leaders of each participating model. Outside this pool the score
    cannot exceed sqrt(max(d,p)*c), up to floating-point rounding. Evaluate every
    unresolved challenger. The screening step does not require a null predictor.
    """
    if (signal.ndim != 3 or signal.shape[2] != 3 or signal.shape[1] < 10
            or not np.isfinite(signal).all() or (signal < 0).any() or (signal > 1).any()):
        raise ValueError("Invalid molecular evidence.")
    d, p, c = np.moveaxis(signal, 2, 0)
    rows = np.arange(len(d))[:, None]
    seen = np.zeros_like(d, dtype=bool)
    order = ordered(p, 32)
    for positions in (order, ordered(d, 32), ordered(c, 32)):
        seen[rows, positions] = True
    first = order[:, :3]
    score = np.full_like(d, -np.inf)

    def fill(mask):
        a, w = lookup(mask)
        for v in (a, w):
            if (v.shape != d.shape or not np.isfinite(v).all() or (v < 0).any() or (v > 1).any()):
                raise ValueError("Unknown similarity scale.")
        updated = combine(signal, a, w)
        score[mask] = updated[mask]

    fill(seen)
    score[rows, first] = np.array([4., 3., 2.], dtype=score.dtype)
    cutoff = np.partition(score, score.shape[1] - 10, axis=1)[:, -10:]
    minimum = cutoff.min(axis=1, keepdims=True)
    possible = np.sqrt(np.maximum(d, p) * c) * (1. + 1.e-5) + 1.e-15
    extra = (~seen) & (possible >= minimum)
    if extra.any():
        fill(extra)
    result = ordered(score)
    if not np.array_equal(result[:, :3], first):
        raise ArithmeticError("The original first three targets changed.")
    return result, dict(initial=int(seen.sum()), additional=int(extra.sum()))


def compile_kernel():
    path = verify(Path(__file__).with_name("closest20.cpp"), KERNEL)
    with tempfile.TemporaryDirectory(prefix="neighbours_") as work:
        so = Path(work) / "nearest.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", "-march=native",
                        "-shared", "-fPIC", str(path), "-o", str(so)], check=True)
        func = ctypes.CDLL(str(so)).closest
        func.restype = None
        func.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 9
        return func


class Neighbours:
    """Expose two signed projections of the already authenticated historical scanner."""
    def __init__(self, scanner, target_count=2117):
        bank, counts, info = scanner.z, scanner.cnt, scanner.obj
        n = len(bank)
        if (bank.dtype != np.uint8 or bank.shape != (n, 5, 256)
                or counts.shape != (n, 5) or not 0 < n < 2**31
                or not (info.ptr[0] == 0 and len(info.ptr) == n + 1
                        and (np.diff(info.ptr) > 0).all() and info.ptr[-1] == len(info.target))
                or not 0 < len(info.target) < 2**31
                or info.target.min() < 0 or info.target.max() >= target_count
                or info.code.shape != info.target.shape or info.support.shape != (12, target_count)):
            raise ValueError("Invalid historical index.")
        self.kernel = compile_kernel()
        self.targets = target_count
        self.primary = np.ascontiguousarray(bank[:, 0])
        self.pop = np.ascontiguousarray(counts[:, 0], dtype="i4")
        self.indices = []
        owners = np.repeat(np.arange(n, dtype="i4"), np.diff(info.ptr))
        for bit in (2, 3):
            use = (info.code & (1 << bit)) != 0
            targets = info.target[use]
            freq = np.bincount(targets, minlength=target_count)
            np.testing.assert_array_equal(freq, info.support[bit])
            start = np.r_[0, freq.cumsum()].astype("i4")
            indices = owners[use][np.argsort(targets, kind="stable")]
            self.indices.append((start, indices))

    def similarities(self, fingerprints, mask):
        n = len(fingerprints)
        if (fingerprints.dtype != np.uint8 or fingerprints.shape != (n, 5, 256)
                or not 1 <= n <= 160 or mask.shape != (n, self.targets) or mask.dtype != bool):
            raise ValueError("Invalid historical search.")
        rows, cols = [a.astype("i4") for a in np.nonzero(mask)]
        q = np.ascontiguousarray(fingerprints[:, 0])
        pop = np.unpackbits(q, axis=1).sum(1, dtype="i4")
        result = []
        for start, addresses in self.indices:
            out = np.zeros((len(rows), 2), dtype="i4")
            buffers = [q, self.primary, pop, self.pop, rows, cols, start, addresses, out]
            if not all(v.flags.c_contiguous and v.flags.aligned for v in buffers):
                raise ValueError("Unsupported search layout.")
            self.kernel(len(rows), *(v.ctypes.data for v in buffers))
            if (out[:, 0] < 0).any() or (out[:, 0] > out[:, 1]).any() or (out[:, 1] <= 0).any():
                raise ArithmeticError("Invalid similarity result.")
            s = np.zeros(mask.shape, dtype="f")
            s[rows, cols] = out[:, 0] / out[:, 1]
            result.append(s)
        return result

    def rank(self, fp, logits, names):
        return select(weights(logits, names), lambda mask: self.similarities(fp, mask))
