"""Exact counting ranks for bounded-memory CPU lookup on a marked ligand library.

The decoded input order is the order of binary16 similarities, with equal
values treated conservatively. Only histograms, marker maxima and a chunk of
pairwise similarities need be present during a pass over the enrolled library.
"""

from __future__ import annotations

import numpy as np


def bins(similarity):
    x = np.asarray(similarity, dtype=np.float16)
    if not np.isfinite(x).all():
        raise ValueError("A finite binary16 score is required for each ligand")
    y = x.view(np.int16).astype(np.int32)
    return np.where(y < 0, -y, y + 32768)


class RankAccumulator:
    """One pass over contiguous blocks in a NearestReference object.

    A rank accumulator represents one molecular similarity score. Its memory
    scales with the number of queries and source strata, not the library size.
    The reference index and its measured rows are shared across all queries.
    """

    def __init__(self, index, n_queries):
        if not 1 <= index.size < 2**32 or n_queries < 1:
            raise ValueError("Invalid library or query count")
        self.index = index
        self.peak = np.zeros((n_queries, 2 * index.width), dtype=np.int32)
        self.hist = np.zeros((n_queries, len(index.groups), 65536), dtype=np.uint32)
        self.start = 0
        self.closed = False

    def add(self, scores):
        codes = bins(scores)
        if (
            self.closed
            or codes.ndim != 2
            or len(codes) != len(self.peak)
            or not codes.shape[1]
            or self.start + codes.shape[1] > self.index.size
        ):
            raise ValueError("Blocks must cover the registered library once, in order")
        stop = self.start + codes.shape[1]
        # The reference retains ligand-sorted, duplicate-collapsed measured pairs.
        begin, end = np.searchsorted(self.index.ligands, [self.start, stop])
        i = self.index.ligands[begin:end] - self.start
        t = self.index.col[begin:end]
        for q, x in enumerate(codes):
            np.maximum.at(self.peak[q], t, x[i])
        for s, (rows, _) in enumerate(self.index.groups):
            first, last = np.searchsorted(rows, [self.start, stop])
            if last == first:
                continue
            j = rows[first:last] - self.start
            for q, x in enumerate(codes):
                np.add.at(self.hist[q, s], x[j], 1)
        self.start = stop

    def finish(self):
        if self.closed or self.start != self.index.size:
            raise ValueError("Library incomplete or already scored")
        self.closed = True
        np.cumsum(self.hist, axis=2, dtype=np.uint32, out=self.hist)
        a = self.peak.reshape(len(self.peak), self.index.width, 2)
        peak = np.concatenate([a.max(2, keepdims=True), a], axis=2)
        valid = peak > 0
        p = np.maximum(0, peak - 1)
        log_no_match = np.zeros_like(peak, dtype=float)
        row = np.arange(len(peak))[:, None, None]
        w = self.index.table
        for k, (ids, count) in enumerate(self.index.groups):
            left = self.hist[row, k, p].astype(np.int64)
            n = len(ids)
            valid &= left >= count
            log_no_match += (
                w[left] - w[np.maximum(0, left - count)] - w[n] + w[n - count]
            )
        chance = -np.expm1(np.minimum(log_no_match, 0.0))
        values = np.where(valid, -np.log(np.maximum(1.0e-30, chance)), 0.0)
        return values.transpose(0, 2, 1)
