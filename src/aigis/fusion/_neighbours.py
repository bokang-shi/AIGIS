"""Exact mean Dice and radius-two neighbour retrieval from a packed offline bank."""

from __future__ import annotations

import numpy as np


def first(scores, k):
    """Tie-break at the cutoff by ascending reference row."""
    k = min(len(scores), k)
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    higher = np.flatnonzero(scores > cutoff)
    equal = np.flatnonzero(scores == cutoff)[: k - len(higher)]
    ids = np.concatenate((higher, equal))
    return ids[np.lexsort((ids, -scores[ids]))]


class Index:
    """The last axis stores one bit per reference molecule, little-endian."""

    def __init__(self, bits, counts):
        self.bits = bits
        self.counts = counts
        self.size = counts.shape[1]
        self.block = bits.shape[3] * 8
        if (
            self.size <= 0
            or bits.shape[:3] != (5, (self.size + self.block - 1) // self.block, 2048)
            or counts.shape[0] != 5
            or bits.dtype != np.uint8
        ):
            raise ValueError("Invalid reference matrix.")

    @classmethod
    def open(cls, folder, name):
        return cls(
            np.load(folder / f"{name}-bits.npy", mmap_mode="r", allow_pickle=False),
            np.load(folder / f"{name}-counts.npy", mmap_mode="r", allow_pickle=False),
        )

    def _view(self, j, active):
        result = np.empty(self.size, dtype=np.float32)
        if len(active) == 0:
            result.fill(0)
            return result
        for k, part in enumerate(self.bits[j]):
            start = k * self.block
            end = min(start + self.block, self.size)
            # Read only the columns set in the query, bounding working memory by block size.
            data = part[active]
            count = np.unpackbits(data, axis=1, bitorder="little").sum(axis=0, dtype=np.uint16)
            den = self.counts[j, start:end].astype(np.float32) + len(active)
            result[start:end] = (2 * count[: end - start]) / den
        return result

    def search(self, onbits, *, broad=False):
        """Return five-view neighbours and, for the broad bank, 32 additional Morgan neighbours."""
        if len(onbits) != 5:
            raise ValueError("Five fingerprint views are required.")
        total = self._view(0, onbits[0])
        if broad:
            extra = first(total, 32)
            values = total[extra]
        for j in range(1, 5):
            total += self._view(j, onbits[j])
        idx = first(total, 192 if broad else 128)
        sim = total[idx] * np.float32(0.2)
        if broad:
            idx = np.concatenate((idx, extra))
            sim = np.concatenate((sim, values))
        return {"index": idx[None], "sim": sim[None]}
