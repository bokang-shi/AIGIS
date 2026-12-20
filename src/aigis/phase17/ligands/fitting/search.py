"""Stream exact Dice votes from aligned molecular training fingerprints.

Pass a shared object compiled from search.cpp. All inputs refer to the same
training-only axis, after applying chemistry and held-out source exclusions.
Supplementary donors can additionally have a per-query document mask.
"""

from __future__ import annotations

import ctypes as ct

import numpy as np

from .candidates import pack_catalogue

LUT = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1).sum(1).astype("u1")


def counts(x):
    return LUT[x].sum(-1, dtype="i4").astype("f")


def validate(x):
    if x.dtype != np.uint8 or x.ndim != 3 or x.shape[1:] != (5, 256):
        raise ValueError("Expected uint8 fingerprints [n,5,256].")
    if not 1 <= len(x) < 2**24:
        raise ValueError("Expected a nonempty library with exact float32 indices.")


def ptr(x):
    return x.ctypes.data_as(ct.c_void_p)


def input_block(x):
    validate(x)
    q = np.ascontiguousarray(np.pad(x, ((0, -len(x) % 32), (0, 0), (0, 0))))
    return q, counts(q)


class Scanner:
    def __init__(self, library, bank, rows=None, workers=1):
        validate(bank)
        if not 1 <= workers <= 128:
            raise ValueError("Choose between 1 and 128 workers.")
        self.lib = ct.CDLL(str(library))
        self.workers = int(workers)
        if rows is None:
            rows = np.arange(len(bank), dtype="i4")
        rows = np.asarray(rows)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or len(rows) == 0
            or rows.min() < 0
            or rows.max() >= len(bank)
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("Invalid reference subset.")
        self.rows = rows.astype("i4")
        self.n = len(rows)
        size = self.n + (-self.n % 16)
        self.rc = np.empty((5, size), "f")
        self.matrix = np.empty((5, size // 16, 32, 16), "u8")
        for i in range(0, self.n, 4096):
            b = np.ascontiguousarray(bank[self.rows[i : i + 4096]])
            if len(b) % 16:
                b = np.pad(b, ((0, -len(b) % 16), (0, 0), (0, 0)))
            self.rc[:, i : i + len(b)] = counts(b).T
            stripe = b.view("u8").reshape(-1, 16, 5, 32).transpose(2, 0, 3, 1)
            self.matrix[:, i // 16 : (i + len(b)) // 16] = stripe

    def neighbors(self, x, k, *, all_views=True):
        if not 1 <= k <= min(4096, self.n):
            raise ValueError(
                "Neighbor depth exceeds the usable library or the 4096 search bound."
            )
        q, qc = input_block(x)
        ids = np.zeros((len(x), 6, k), dtype="i4")
        scores = np.zeros_like(ids, dtype="f")
        f = self.lib.neighbours
        f.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 7 + [ct.c_void_p] * 2
        f.restype = ct.c_int
        status = f(
            ptr(q),
            ptr(self.matrix),
            ptr(qc),
            ptr(self.rc),
            len(x),
            self.n,
            5,
            k,
            self.workers,
            1 if all_views else 2,
            1,
            ptr(ids),
            ptr(scores),
        )
        if status:
            raise RuntimeError(f"Neighbor lookup failed with status {status}.")
        views = slice(None) if all_views else [0, 5]
        return self.rows[ids[:, views]], scores[:, views]

    def catalogue(self, x, associations):
        """Return per-target statistics for the training-only CSR matrix."""
        q, qc = input_block(x)
        y = associations
        if (
            y.format != "csr"
            or y.shape[0] != self.n
            or not np.array_equal(self.rows, np.arange(self.n))
        ):
            raise ValueError("The full reference axis is required for catalogue pooling.")
        y.check_format(full_check=True)
        if (
            not y.has_canonical_format
            or y.nnz >= 2**31
            or not 1 <= y.shape[1] < 32768
            or not (y.data == 1).all()
            or (np.diff(y.indptr) < 1).any()
        ):
            raise ValueError("Require sorted, binary, duplicate-free CSR and labelled donors.")
        offsets = np.ascontiguousarray(y.indptr, dtype="i4")
        labels = np.ascontiguousarray(y.indices, dtype="i4")
        out = np.zeros((len(x), y.shape[1], 16), "f")
        f = self.lib.catalogue
        f.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 5 + [ct.c_void_p] * 3
        f.restype = ct.c_int
        status = f(
            ptr(q),
            ptr(self.matrix),
            ptr(qc),
            ptr(self.rc),
            len(x),
            self.n,
            5,
            y.shape[1],
            self.workers,
            ptr(offsets),
            ptr(labels),
            ptr(out),
        )
        if status:
            raise RuntimeError(f"Catalogue scan failed with status {status}.")
        return out

    def core(self, x, k):
        ids, score = self.neighbors(x, k)
        return {
            "index": ids[:, -1],
            "sim": score[:, -1],
            "other": ids[:, :-1, :32],
            "simother": score[:, :-1, :32],
        }

    def supplementary(self, x, exclude=None):
        """exclude(i, ids) returns one Boolean per donor to withhold for query i."""
        if self.n < 256:
            raise ValueError("The supplementary route needs 256 eligible donors per query.")
        raw, sim = self.neighbors(x, min(self.n, 512), all_views=False)
        result = {}
        for channel, k, name, label in [
            (-1, 256, "index", "sim"),
            (0, 40, "other", "simother"),
        ]:
            pos = np.empty((len(x), k), dtype="i4")
            values = np.empty((len(x), k), dtype="f")
            for i in range(len(x)):
                ids, score = raw[i, channel], sim[i, channel]
                for attempt in range(2):
                    if attempt:
                        j, v = self.neighbors(x[i : i + 1], min(4096, self.n), all_views=False)
                        ids, score = j[0, channel], v[0, channel]
                    mask = (
                        np.zeros(len(ids), bool)
                        if exclude is None
                        else np.asarray(exclude(i, ids))
                    )
                    if mask.shape != ids.shape or mask.dtype != np.bool_:
                        raise ValueError("Invalid donor exclusion mask.")
                    if (~mask).sum() >= k:
                        break
                else:
                    raise ValueError("Insufficient eligible donors after document masking.")
                pos[i], values[i] = ids[~mask][:k], score[~mask][:k]
            result[name], result[label] = pos, values
        return result


def core_inputs(query, library, bank, y, workers=1):
    """Return all three retrieval windows and the strongest 256 catalogue entries.

    For throughput, keep each Scanner alive for multiple batches or process each
    route in a separate pass. This helper keeps just one packed bank at a time.
    """
    c = np.asarray(y.sum(0)).ravel()
    scan = Scanner(library, bank, workers=workers)
    catalogue = pack_catalogue(scan.catalogue(query, y), c)
    windows = {"all": scan.core(query, 192)}
    del scan
    subsets = {"multi5": np.diff(y.indptr) >= 5, "rare70": (y @ (c <= 70).astype("f")) > 0}
    for key, include in subsets.items():
        windows[key] = Scanner(library, bank, np.flatnonzero(include), workers).core(query, 96)
    return windows, catalogue
