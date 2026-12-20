"""Remove a publication's witnesses from the global and local routes together.

Use these updates for training pseudoqueries. The fingerprint metric stays
fixed across masks. A target losing its last active ligand is ineligible,
including for normalising scores and for the fallback nomination list.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .profile_kernel import _packed


def _labels(y):
    y = csr_matrix(y, dtype=np.float64, copy=True)
    y.sum_duplicates()
    if not np.all(y.data == 1):
        raise ValueError("Expected binary ligand-target incidence")
    return y


def _rows(i, n):
    i = np.asarray(i)
    if i.ndim != 1 or (len(i) and i.dtype.kind not in "iu"):
        raise ValueError("Supply a vector of ligand indices")
    if np.any(i < 0) or np.any(i >= n) or np.unique(i).size != i.size:
        raise ValueError("Ligand indices must be in range without repetitions")
    return i.astype(np.intp)


@dataclass
class ProfileCounts:
    """Counts before any query exclusion. Reuse for every mask in a split."""

    counts: np.ndarray
    support: np.ndarray
    probability: np.ndarray
    metric: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, evidence, blocks):
        """Visit each reference ligand once via (indices, fingerprint bytes).

        Supply the training reference after removing pseudoquery identities.
        Only rows with at least one active record enter the marginal bit model.
        """
        y = _labels(evidence)
        n, t = y.shape
        seen = np.zeros(n, bool)
        freq = None
        total = 0
        for rows, packed in blocks:
            packed = _packed(packed)
            rows = _rows(rows, n)
            if seen[rows].any() or len(rows) != len(packed):
                raise ValueError("Unaligned or repeated reference rows")
            seen[rows] = True
            shape = packed.shape[1], packed.shape[2] * 8
            if freq is None:
                freq = np.zeros(shape, np.float64)
                count = np.zeros((t, freq.size), np.float32)
            if shape != freq.shape:
                raise ValueError("Inconsistent fingerprint shapes")
            yes = np.diff(y[rows].indptr) > 0
            bits = np.unpackbits(packed[yes], axis=2)
            if not len(bits):
                continue
            total += len(bits)
            freq += bits.sum(axis=0, dtype=np.float64)
            part = y[rows[yes]]
            ids = np.unique(part.indices)
            count[ids] += part[:, ids].T @ bits.reshape(len(bits), -1).astype(
                np.float32
            )
        if not seen.all() or total == 0 or freq.size == 0:
            raise ValueError("Empty or incomplete reference")
        p = (freq + 0.5) / (total + 1.0)
        var = p * (1.0 - p)
        metric = 1.0 / np.sqrt(np.maximum(var, 0.001))
        metric /= np.sum(metric * var, axis=1, keepdims=True)
        scale = np.broadcast_to(
            1.0 / np.maximum(var.sum(1, keepdims=True), 1.0), p.shape
        )
        return cls(
            count,
            np.bincount(y.indices, minlength=t),
            p.ravel(),
            metric.ravel(),
            scale.ravel(),
        )

    def masked(self, query, targets, removed_evidence, removed_bits):
        """Return remaining support and [angular, Bernoulli] for one query.

        Pass the excluded ligand rows in the same order in both inputs.
        The target indices refer to the original training catalogue. Restrict
        them to targets with deleted witnesses to update scores sparsely.
        """
        y = _labels(removed_evidence)
        select = _rows(targets, len(self.support))
        packed = _packed(removed_bits)
        q = _packed(np.asarray(query)[None])
        if len(packed) != y.shape[0] or len(self.support) != y.shape[1]:
            raise ValueError("Exclusions must align with the reference catalogue")
        if q.shape[1:] != packed.shape[1:] or q.size * 8 != self.probability.size:
            raise ValueError("Query and excluded bits have incompatible sizes")
        remove = y[:, select]
        n = self.support[select] - np.asarray(remove.sum(axis=0)).ravel().astype(
            np.int64
        )
        c = self.counts[select].astype(np.float64, copy=True)
        for i in range(0, len(packed), 1024):
            s = slice(i, i + 1024)
            c -= remove[s].T @ np.unpackbits(
                packed[s].reshape(len(packed[s]), -1), axis=1
            ).astype(np.float32)
        if np.any(c < 0) or np.any(c > n[:, None]):
            raise ValueError("Removed evidence exceeds original counts")
        return n, self.features(q[0], n, c)

    def features(self, query, support, counts):
        """Score a single query against any already adjusted counts."""
        x = np.unpackbits(_packed(np.asarray(query)[None])).astype(np.float64)
        n = np.asarray(support, dtype=np.float64).reshape(-1, 1)
        c = np.asarray(counts, dtype=np.float64)
        p = self.probability
        if c.shape != (len(n), len(p)) or x.shape != p.shape or np.any(n < 0):
            raise ValueError("Invalid feature dimensions or support")
        delta = c / n.clip(1) - p
        qnorm = np.sqrt(np.sum(self.metric * (x - p) ** 2)).clip(1e-10)
        norm = np.sqrt((delta**2 * self.metric).sum(axis=1)).clip(1e-10)
        similarity = ((x - p) * self.metric * delta).sum(axis=1) / (qnorm * norm)
        theta = (c + 8.0 * p) / (n + 8.0)
        log_ratio = np.where(
            x > 0, np.log(theta) - np.log(p), np.log1p(-theta) - np.log1p(-p)
        )
        result = np.column_stack([similarity, (self.scale * log_ratio).sum(1)])
        result[n.ravel() == 0] = 0.0
        return result
