"""Exact binary Dice for a single molecule against a packed fingerprint bank."""

from __future__ import annotations

import numpy as np

# One byte is eight consecutive ligands. Expand it to eight one-byte counters.
_COUNTERS = (
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")
    .view(np.uint64)
    .ravel()
)


class DiceIndex:
    """Transpose once at load time. The verified archive on disk stays unchanged."""

    def __init__(self, packed):
        n, width = packed.shape
        self.planes = np.empty((8 * width, (n + 7) // 8), np.uint8)
        self.totals = np.empty(n, np.uint16)
        for start in range(0, n, 1024):
            bits = np.unpackbits(
                packed[start : start + 1024], axis=1, bitorder="little"
            )
            self.totals[start : start + len(bits)] = bits.sum(1, dtype=np.uint16)
            block = np.packbits(np.ascontiguousarray(bits.T), axis=1, bitorder="little")
            offset = start // 8
            self.planes[:, offset : offset + block.shape[1]] = block

    def scores(self, query):
        active = np.asarray(query.GetOnBits(), dtype=int)
        n = len(self.totals)
        if not len(active):
            return np.zeros(n, np.float32)
        common = np.zeros(n, np.uint16)
        # No byte can overflow into its neighbour in a sum of at most 255 bits.
        for start in range(0, len(active), 192):
            data = self.planes[active[start : start + 192]]
            common += _COUNTERS[data].sum(0).view(np.uint8)[:n]
        return (2.0 * common / (len(active) + self.totals)).astype(np.float32)
