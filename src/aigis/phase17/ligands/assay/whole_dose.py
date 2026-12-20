"""Per-target potency profiles over the complete historical reference.

The five views use packed 2,048-bit fingerprints in a common molecular order.
For each target and sign, return the highest similarity and two kernel masses.
The sixth view computes the mean Dice before the nonlinear kernel operation.
"""

from __future__ import annotations

import ctypes as ct

import numpy as np

from .dose_profile import collapse

CATEGORIES = (
    "observed",
    "window",
    "free",
    "active",
    "weak",
    "sub1",
    "sub10",
    "sub100",
    "above100",
)
SELECT = (0, 1, 2, 3, 4, 5, 7, 9, 10)
POPCOUNT = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1).astype("u1")


def packed(x):
    if (
        not isinstance(x, np.ndarray)
        or not x.ndim == 3
        or x.dtype != np.uint8
        or x.shape[1:] != (5, 256)
    ):
        raise ValueError("Expected five packed fingerprints, 256 bytes per view")
    return np.ascontiguousarray(x)


class AllDoses:
    def __init__(self, path, events, n_targets, reference, donors):
        donors = np.asarray(donors)
        if donors.ndim != 1 or donors.dtype.kind not in "iu" or n_targets <= 0:
            raise ValueError(
                "Expected a vector of integer donor identifiers and a positive target count"
            )
        self.reference = packed(reference)
        if len(donors) != len(reference) or len(np.unique(donors)) != len(donors):
            raise ValueError("Distinct reference identities required")
        owner, values = collapse(events)
        used = owner["donor"]
        if (
            owner["target"].max() >= n_targets
            or max(n_targets, len(used), len(donors)) >= 2**31
        ):
            raise ValueError("Invalid index size")
        t = owner["target"].astype("i4")
        if t.min() < 0 or t.max() >= n_targets:
            raise ValueError("Target index")
        order = np.argsort(donors)
        code = np.searchsorted(donors[order], used)
        if not np.all(code < len(donors)) or not np.array_equal(donors[order[code]], used):
            raise ValueError("Out-of-library donor")
        source = order[code]
        f = values[:, SELECT].astype("u2")
        label = (f << np.arange(f.shape[1], dtype="u2")).sum(axis=1, dtype="u2")
        # One entry per target and donor. A repeated biochemical category
        # cannot add further support for the same ligand-target pair.
        sort = np.lexsort((source, t))
        key = t[sort].astype("i8") * len(donors) + source[sort]
        start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
        compact = sort[start]
        self.tags = np.bitwise_or.reduceat(label[sort], start)
        self.donors = np.ascontiguousarray(source[compact], dtype="u4")
        count = np.bincount(t[compact], minlength=n_targets)
        self.offset = np.r_[0, np.cumsum(count)].astype("i4")
        self.n_targets = n_targets
        self.length = np.empty((len(donors), 5), "u2")
        for i in range(0, len(donors), 4096):
            sl = slice(i, i + 4096)
            self.length[sl] = POPCOUNT[self.reference[sl]].sum(2, dtype="u2")
        self.library = ct.CDLL(str(path))
        self.call = self.library.all_doses
        self.call.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 9
        self.call.restype = ct.c_int

    def __call__(self, query, rows, targets, *, threads=1):
        x = packed(query)
        if not (rows.ndim == 1 and rows.shape == targets.shape and len(rows)):
            raise ValueError("Expected two non-empty index arrays")
        if rows.dtype.kind not in "iu" or targets.dtype.kind not in "iu":
            raise ValueError("Integer indices required")
        if (
            rows.min() < 0
            or rows.max() >= len(x)
            or targets.min() < 0
            or targets.max() >= self.n_targets
        ):
            raise ValueError("Invalid coordinate")
        sort = np.argsort(targets, kind="stable")
        src = np.ascontiguousarray(rows[sort], dtype="i4")
        dest = np.ascontiguousarray(targets[sort], dtype="i4")
        result = np.empty((len(src), 6, len(CATEGORIES), 3), "f")
        code = self.call(
            len(src),
            len(CATEGORIES),
            threads,
            *(
                x.ctypes.data
                for x in (
                    self.reference,
                    self.length,
                    self.offset,
                    self.donors,
                    self.tags,
                    x,
                    src,
                    dest,
                    result,
                )
            ),
        )
        if code != 0 or not np.isfinite(result).all():
            raise ArithmeticError("Profile kernel failed")
        return result[np.argsort(sort)]


def rescue(bundle):
    """Generate comparable exposure, window and response feature sets."""
    v = bundle.astype("d")
    v[:, :, :, 1] = np.log1p(v[:, :, :, 1] / (0.70**8))
    v[:, :, :, 2] = np.log1p(v[:, :, :, 2] / (0.70**24))
    out = {}
    for version, tags in {
        "observed": ("observed",),
        "window": ("observed", "window"),
        "free": ("observed", "free"),
        "direct": ("observed", "active", "weak"),
        "thresholds": ("observed", "active", "weak", "sub1", "sub10", "sub100", "above100"),
    }.items():
        c = v[:, :, [CATEGORIES.index(k) for k in tags]]
        u = c[:, -1]
        out["mean_" + version] = u.reshape(len(u), -1)
        out["views_" + version] = np.concatenate((u[:, None], c[:, :-1]), axis=1).reshape(
            len(u), -1
        )
    return out
