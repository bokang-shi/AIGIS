"""Graph projection for one independent request.

Keep the original matrix-vector sizes, CUDA precision and donor order. A
bank's similarities are transferred once instead of synchronizing the GPU
for every 2,048 donors. Statistics remain sequential NumPy float32 reductions
in the original observation order, including the P23 graph crosswalk.
"""
from __future__ import annotations

import numpy as np

from .fast_encoder_search import TARGETS


class _Bank:
    def __init__(self, records, ntypes, order):
        self.records = records
        self.ntypes = ntypes
        self.order = order
        ligand, target, lane = records.T
        if np.any(ligand[1:] < ligand[:-1]):
            raise ValueError("Donor evidence must be ordered by ligand.")
        self.freq = np.bincount(ligand)
        counts = np.bincount(target + lane * TARGETS, minlength=ntypes * TARGETS)
        self.counts = counts.reshape(ntypes, TARGETS).astype("i4")

    def select(self, t):
        inverse = np.full(TARGETS, -1, "i4")
        inverse[t] = np.arange(len(t))
        records = self.records[inverse[self.records[:, 1]] >= 0]
        if not len(records):
            return [], None
        first = np.flatnonzero(np.r_[True, records[1:, 0] != records[:-1, 0]])
        ids = records[first, 0]
        length = np.diff(np.r_[first, len(records)])
        chunks = list(self.order(ids))
        weights = self.freq[ids].astype("f") ** -.5
        # C and W are already ordered by logical row. P23 reads in physical
        # block order, keeping all observations of one ligand together.
        if self.ntypes == 4:
            order = np.searchsorted(ids, np.concatenate(chunks))
            length = length[order]
            weights = weights[order]
        rep = np.repeat(np.arange(len(length)), length)
        if self.ntypes == 4:
            offset = first[order] - (length.cumsum() - length)
            records = records[np.arange(len(records)) + offset[rep]]
        destinations = inverse[records[:, 1]] * self.ntypes + records[:, 2]
        return chunks, (rep, destinations, weights)

    def aggregate(self, engine, query, rows, t):
        total = np.zeros((len(t) * self.ntypes, 3), "f")
        chunks, index = self.select(t)
        if chunks:
            rep, destinations, weights = index
            sim = rows.similarities(engine, query, chunks)
            v = sim[rep]
            z = weights[rep]
            k = np.exp(16.0 * (v - 1.0))
            np.maximum.at(total[:, 0], destinations, v)
            np.add.at(total[:, 1], destinations, k * z)
            np.add.at(total[:, 2], destinations, k * k * z)
        total[:, 1:] = np.log(np.maximum(total[:, 1:], 1.e-20))
        return total.reshape(len(t), self.ntypes, 3), self.counts.copy()


class Projection:
    def __init__(self, archive):
        from history_vectors20 import order_cp, order_w

        self.cp = _Bank(archive.cp, 4, lambda ids: order_cp(archive.mapping, ids))
        self.w = _Bank(archive.w, 2, order_w)
        self.archive = archive

    def project(self, rows, graph, q, t):
        if len(graph) != 1 or q.any() or len(q) != len(t) or len(np.unique(t)) != len(t):
            raise ValueError("Graph projection requires a singleton with distinct target coordinates.")
        ev = self.archive.ev
        owner = self.archive.owner
        with ev.matmul("highest"):
            query = ev.normalise(owner.as_tensor(graph), owner.normalisation["graph"])
            left, lc = self.cp.aggregate(owner, query, rows[0], t)
            right, rc = self.w.aggregate(owner, query, rows[1], t)
        return left, lc, right, rc
