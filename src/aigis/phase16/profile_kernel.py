"""Global structure-only nominations complementary to local ligand votes.

Fit once on a source-exclusive reference, using the same binary ligand
fingerprints and positive associations as retrieval. No target names, query
activity records or query collection statistics enter this module.

References are rows of a binary scipy.sparse CSR matrix. Features are
packed bytes [ligand, view, bytes]. Each view gets equal expected squared
length in the angular comparison. The Bernoulli log ratio compares each
target to the reference bit frequencies under an empirical Beta prior.
The log ratio is a score, not a calibrated probability of activity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _packed(x):
    x = np.asarray(x)
    if x.ndim != 3 or x.dtype != np.uint8:
        raise ValueError("Fingerprints must be three-dimensional byte arrays.")
    return x


@dataclass
class GlobalKernel:
    """Affine sufficient statistics indexed by supported targets only."""

    target: np.ndarray
    support: np.ndarray
    weight: np.ndarray
    intercept: np.ndarray
    norm_weight: np.ndarray
    norm_offset: float

    @classmethod
    def learn(cls, evidence, blocks, *, prior=8.0, floor=0.001):
        """Stream (row_indices, packed_bytes) batches, visiting each ligand once."""
        if prior <= 0 or not 0 < floor < 0.25:
            raise ValueError("Invalid regularisation.")
        labels = evidence.tocsr(copy=True)
        labels.sum_duplicates()
        if not np.all(labels.data == 1) or np.any(np.diff(labels.indptr) == 0):
            raise ValueError(
                "Expected binary associations and positive reference ligands."
            )
        labels = labels.astype("f", copy=False)
        n = labels.shape[0]
        support = np.bincount(labels.indices, minlength=labels.shape[1])
        target = np.flatnonzero(support)
        small = labels[:, target]
        seen = np.zeros(n, bool)
        stats = None
        for row, packed in blocks:
            packed = _packed(packed)
            row = np.asarray(row)
            if row.ndim != 1 or row.dtype.kind not in "iu" or len(row) != len(packed):
                raise ValueError("Mismatched row and feature batches.")
            if not len(row):
                continue
            if (
                row.max() >= n
                or row.min() < 0
                or seen[row].any()
                or np.unique(row).size != row.size
            ):
                raise ValueError("Invalid, repeated or out-of-range reference row.")
            seen[row] = True
            views, width = packed.shape[1], 8 * packed.shape[2]
            if stats is None:
                stats = np.zeros((len(target), 2, views * width), "f")
                freq = np.zeros((views, width), "d")
            if freq.shape != (views, width):
                raise ValueError("Inconsistent fingerprint shape.")
            batch = small[row]
            index, inverse = np.unique(batch.indices, return_inverse=True)
            batch.indices = inverse.astype(batch.indices.dtype, copy=False)
            batch.resize(len(row), len(index))
            link = batch.T.tocsr()
            for j in range(views):
                bits = np.unpackbits(packed[:, j], axis=1).astype("f")
                freq[j] += bits.sum(0, dtype="d")
                sl = slice(j * width, (j + 1) * width)
                stats[index, 0, sl] += link @ bits
            del bits, link
        if stats is None or not seen.all():
            raise ValueError("Empty or incomplete reference stream.")

        # Jeffreys smoothing for background frequencies. Angular weights
        # attenuate rare, near-deterministic bits using a fixed variance floor.
        p = (freq + 0.5) / (n + 1.0)
        var = p * (1.0 - p)
        metric = 1.0 / np.sqrt(np.maximum(var, floor))
        metric /= np.sum(metric * var, axis=1, keepdims=True)
        scale = 1.0 / np.maximum(var.sum(axis=1, keepdims=True), 1.0)
        scale = np.broadcast_to(scale, p.shape).ravel()
        p = p.ravel()
        metric = metric.ravel()
        norm_offset = float(np.dot(metric, p * p))
        norm_weight = (metric * (1.0 - 2.0 * p)).astype("f")
        offset = np.empty((len(target), 2), "f")
        for start in range(0, len(target), 96):
            sl = slice(start, start + 96)
            size = support[target[sl], None]
            counts = stats[sl, 0].astype("d")
            delta = counts / size - p
            length = np.sqrt((delta**2 * metric).sum(1, keepdims=True)).clip(
                min=1.0e-10
            )
            weight = delta * metric / length
            offset[sl, 0] = -weight @ p
            stats[sl, 0] = weight
            cond = (counts + prior * p) / (size + prior)
            absent = np.log1p(-cond) - np.log1p(-p)
            stats[sl, 1] = (np.log(cond) - np.log(p) - absent) * scale
            offset[sl, 1] = absent @ scale
        return cls(target, support, stats, offset, norm_weight, norm_offset)

    def score(self, packed):
        """Return centred cosine and background-normalised log evidence per target."""
        packed = _packed(packed)
        n = len(packed)
        if 8 * np.prod(packed.shape[1:]) != self.weight.shape[2]:
            raise ValueError("Query width differs from fitted model.")
        bits = np.unpackbits(packed.reshape(n, -1), axis=1).astype("f")
        norm = np.sqrt(np.maximum(bits @ self.norm_weight + self.norm_offset, 1.0e-14))
        answer = (bits @ self.weight.reshape(-1, bits.shape[1]).T).reshape(n, -1, 2)
        answer += self.intercept[None, :, :]
        answer[:, :, 0] /= norm[:, None]
        if not np.isfinite(answer).all():
            raise ValueError("Nonfinite target scores.")
        return answer

    def extend(self, packed, local, *, per_head=32):
        """Preserve local nominees, then add distinct candidates from both scores.

        Returns (target IDs, evidence fields, global leaders). Evidence fields
        are the two scores, their within-query z values, score distances to the
        leader, and scores multiplied by square-root support reliability.
        Ties use ascending target ID.
        """
        local = np.asarray(local)
        if local.ndim != 2 or local.dtype.kind not in "iu" or len(packed) != len(local):
            raise ValueError("Expected one ordered list of integer IDs per query.")
        if np.any(np.diff(np.sort(local.astype("i8"), axis=1), axis=1) == 0):
            raise ValueError("Local nominees must be unique.")
        if per_head < 1 or local.shape[1] + 2 * per_head > len(self.target):
            raise ValueError("Too few supported targets for the requested width.")
        pos = np.searchsorted(self.target, local)
        if pos.max() >= len(self.target) or not np.array_equal(self.target[pos], local):
            raise ValueError("A local nominee lacks support.")
        score = self.score(packed)
        row = np.arange(len(local))[:, None]
        leaders = []
        for j in range(2):
            order = np.argsort(-score[:, :, j], axis=1, kind="stable")
            leaders.append(self.target[order[:, : local.shape[1]]])
            used = np.zeros_like(order, dtype=bool)
            used[row, pos] = True
            ranks = order[~used[row, order]].reshape(len(local), -1)
            pos = np.column_stack([pos, ranks[:, :per_head]])
        target = self.target[pos]
        values = score[row, pos]
        z = (values - score.mean(1, keepdims=True)) / score.std(1, keepdims=True).clip(
            min=1.0e-6
        )
        gap = values - score.max(1, keepdims=True)
        support = self.support[target].astype("f")
        shrink = np.sqrt(support / (support + 8.0))
        features = np.concatenate([values, z, gap, values * shrink[..., None]], axis=2)
        return target, features, np.stack(leaders, axis=2)
