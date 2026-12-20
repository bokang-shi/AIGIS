"""The two nearest-ligand searches. Neither key reads assay outcomes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .history import BITCOUNT, TARGETS, fp_counts


N_DONORS = 128


@dataclass
class Neighbors:
    ids: np.ndarray
    morgan: np.ndarray
    views: np.ndarray

    @property
    def value(self):
        return 0.68 * self.views + 0.32 * self.morgan

    def take(self, rows):
        return Neighbors(self.ids[rows], self.morgan[rows], self.views[rows])

    @classmethod
    def empty(cls, n):
        shape = (n, N_DONORS)
        return cls(
            np.empty(shape, np.int32),
            np.empty(shape, np.float32),
            np.empty(shape, np.float32),
        )


def profiles(broad, general, *, dense=False, collapsed=False):
    # Keep repeated target votes until after forming the Broad/General consensus.
    order = np.column_stack((broad[:, :8], general[:, :8])).astype(np.int32)
    w = np.arange(1.0, 9.0) ** (-0.69)
    coef = np.broadcast_to(np.r_[0.58 * w, 0.42 * w], order.shape).astype(np.float32)
    matrix = np.zeros((len(order), TARGETS), np.float32) if dense else None
    for i in range(0, len(order), 512):
        s = slice(i, i + 512)
        n = len(order[s])
        a = np.zeros((n, TARGETS), np.float32)
        np.add.at(a, (np.arange(n)[:, None], order[s]), coef[s])
        norm = np.sqrt((a * a).sum(1, keepdims=True))
        if collapsed:
            # Keep exactly one nonzero copy of each combined target for sparse lookup.
            ix = np.arange(n)[:, None]
            coef[s] = a[ix, order[s]] / norm
            coef[s, 8:] *= ~np.any(order[s, :8, None] == order[s, None, 8:], axis=1)
        else:
            coef[s] /= norm
        if dense:
            matrix[s] = a / norm
    return matrix if dense else (order, coef)


def similarities(fp, other, count, ref_count):
    """Per-fingerprint Tanimoto; reproduce the original double-intermediate Dice accumulator."""
    overlap = BITCOUNT[fp & other].sum(axis=-1, dtype=np.int32).astype(np.float32)
    ratios = overlap / np.maximum(1.0, count + ref_count - overlap)
    total = np.zeros(ratios.shape[:-1], np.float32)
    for j in range(5):
        ratio = ratios[..., j].astype(np.float64)
        total += 2.0 * ratio / (1.0 + ratio)
    return ratios, 0.2 * total


def _fma(x, y, z):
    # Historical donor selection uses one float32 rounding per multiply-add.
    return (np.asarray(x, np.float64) * np.asarray(y, np.float64) + z).astype(
        np.float32
    )


def _order(score, ids):
    # Earlier donor position wins ties, including ties across the last retained slot.
    return np.lexsort((ids, -score))[:N_DONORS]


def search(batch, history, *, accelerator=None):
    """Find 128 donors per bank with strict triplet exclusion and no cohort mixing.

    The optional accelerator is a callable compiled from research/witness/nearest.cpp.
    NumPy handles new inputs directly without compiling or loading native extensions.
    """
    pair = Neighbors.empty(len(batch)), Neighbors.empty(len(batch))
    order, coef = profiles(batch.broad, batch.general)
    counts = fp_counts(batch.fp)
    if accelerator is not None:
        accelerator(batch, history, counts, order, coef, pair)
        return pair

    # The dense 2,637 protein matrix is unnecessary for small external batches.
    reference, weight = profiles(history.broad, history.general, collapsed=True)
    for i, fp in enumerate(batch.fp):
        valid = (
            (history.bank == batch.bank[i])
            & (history.fold != batch.fold[i])
            & (history.group != batch.group[i])
        )
        idx = np.flatnonzero(valid).astype(np.int32)
        morgan = np.empty(len(idx), np.float32)
        views = np.empty_like(morgan)
        cosine = np.empty_like(morgan)
        for start in range(0, len(idx), 1024):
            s = slice(start, start + 1024)
            j = idx[s]
            ratios, mean = similarities(fp, history.fp[j], counts[i], history.counts[j])
            morgan[s] = ratios[:, 0]
            views[s] = mean
            similarities_to_query = np.zeros(len(j), np.float32)
            for t, c in zip(order[i], coef[i]):
                # A target can occur once per expert. Sum those contributions before scoring.
                m = np.where(reference[j] == t, weight[j], 0.0).sum(axis=1)
                similarities_to_query = _fma(c, m, similarities_to_query)
            cosine[s] = similarities_to_query

        keep = morgan <= 0.999999
        if keep.sum() < N_DONORS:
            raise ValueError(f"Query {i} has fewer than {N_DONORS} eligible donors")
        idx, morgan, views, cosine = [v[keep] for v in (idx, morgan, views, cosine)]
        chemical = _fma(np.float32(0.68), views, 0.32 * morgan)
        mixed = _fma(np.float32(0.66), chemical, 0.34 * cosine)
        for result, score, view in (
            (pair[0], chemical, views),
            (pair[1], mixed, (mixed - 0.32 * morgan) / 0.68),
        ):
            top = _order(score, idx)
            result.ids[i] = idx[top]
            result.morgan[i] = morgan[top]
            result.views[i] = view[top]
    return pair
