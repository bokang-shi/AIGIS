"""NumPy reference for volume-corrected nearest-ligand evidence on large banks."""

from __future__ import annotations

import numpy as np


class NearestReference:
    def __init__(self, n_ligands, n_targets, i, t, active, stratum=None):
        i, t, y = map(np.asarray, (i, t, active))
        if (
            i.ndim != 1
            or not len(i)
            or t.shape != i.shape
            or y.shape != i.shape
            or not np.issubdtype(i.dtype, np.integer)
            or not np.issubdtype(t.dtype, np.integer)
            or np.any((i < 0) | (i >= n_ligands))
            or np.any((t < 0) | (t >= n_targets))
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError("Invalid reference records")
        order, key = np.unique(i.astype("i8") * n_targets + t, return_inverse=True)
        mark = np.zeros(len(order), dtype="i8")
        np.maximum.at(mark, key.reshape(-1), y.astype("i8"))
        self.ligands = order // n_targets
        self.col = (order % n_targets) * 2 + (1 - mark)
        self.width = n_targets
        self.size = n_ligands
        group = (
            np.zeros(n_ligands, dtype="i4") if stratum is None else np.asarray(stratum)
        )
        if group.shape != (n_ligands,):
            raise ValueError("One exposure stratum per ligand")
        labels, ix = np.unique(group, return_inverse=True)
        self.groups = []
        for j in range(len(labels)):
            row = np.flatnonzero(ix.reshape(-1) == j)
            pair = ix.reshape(-1)[self.ligands] == j
            c = np.bincount(self.col[pair], minlength=n_targets * 2).reshape(
                n_targets, 2
            )
            self.groups.append((row, np.column_stack([c.sum(1), c])))
        self.table = np.r_[
            0.0, np.log(np.arange(1, n_ligands + 1, dtype=float)).cumsum()
        ]

    def score_one(self, query):
        x = np.asarray(query)
        if x.shape != (self.size,) or not np.isfinite(x).all():
            raise ValueError("Expected finite similarity for each reference ligand")
        peak = np.full(self.width * 2, -np.inf)
        np.maximum.at(peak, self.col, x[self.ligands])
        peak = peak.reshape(self.width, 2)
        best = np.column_stack([peak.max(1), peak])
        w = self.table
        prob = np.zeros_like(best)
        valid = np.isfinite(best)
        for rows, count in self.groups:
            n = len(rows)
            left = np.searchsorted(np.sort(x[rows]), best, side="left")
            valid &= left >= count
            prob += w[left] - w[np.maximum(0, left - count)] - w[n] + w[n - count]
        return np.where(
            valid, -np.log(np.maximum(1.0e-30, -np.expm1(np.minimum(0.0, prob)))), 0.0
        ).T

    def score(self, similarities):
        """Pass a block or a generator of individual rows. Returns [rows,3,targets]."""
        return np.stack([self.score_one(x) for x in similarities])
