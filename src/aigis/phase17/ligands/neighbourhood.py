"""Target evidence from a supervised chemical neighbourhood.

The query descriptor can come from a trained molecular head or a raw structure
encoder. Distinct reference series prevent a single large assay campaign from
counting as many independent sources. Scores for labels outside the nominee
slate are also computed, without marking missing reference labels as inactive.
"""

from __future__ import annotations

import numpy as np

FIELDS = (
    "mass",
    "balanced",
    "peak",
    "purity",
    "log_count",
    "log_series",
    "surprise",
    "excess",
    "nearest",
    "log_rank",
    "max_similarity",
    "concentration",
    "log_profile",
)


def balanced(index, values, series):
    """Total per-series mass grows sublinearly with repeated neighbours."""
    a = series[index]
    n, k = index.shape
    order = np.argsort(a, kind="stable", axis=1)
    sort = np.take_along_axis(a, order, axis=1)
    starts = np.column_stack((np.ones(n, dtype=bool), np.diff(sort, axis=1) != 0))
    group = np.cumsum(starts.ravel()) - 1
    size = np.bincount(group)
    weights = np.empty_like(values, dtype="f")
    np.put_along_axis(
        weights, order, (1.0 / np.sqrt(size[group])).reshape(n, k), axis=1
    )
    rank = np.arange(k, dtype="f")[None, :]
    score = (values - values[:, [0]]).astype("f")
    scale = (-score[:, [min(k - 1, 15)]]).clip(min=0.025)
    logw = 1.4 * score / scale - 0.50 * np.log1p(rank)
    mass = np.exp(logw)
    return mass / mass.sum(1, keepdims=True), weights


def _rank(x):
    return np.argsort(
        np.argsort(-x, axis=1, kind="stable"), axis=1, kind="stable"
    ).astype("f")


def signals(y, index, similarity, series, candidates, *, batch=128, top=32):
    """Return [queries,nominees,fields] and nearest-profile proposals.

    The null uses only training support. Surprise compares the locally
    effective count with the amount expected under global prevalence.
    It is a descriptor, not an inferential p value.
    """
    if y.format != "csr" or not y.has_canonical_format or not np.all(y.data == 1):
        raise ValueError("A canonical binary reference CSR matrix is required")
    n, k = index.shape
    target_count = y.shape[1]
    if index.shape != similarity.shape or candidates.ndim != 2 or len(candidates) != n:
        raise ValueError("Inputs must agree on the query axis")
    if series.shape != (y.shape[0],) or not 1 <= top <= target_count:
        raise ValueError("Check training series and nomination count")
    if (
        index.min() < 0
        or index.max() >= len(series)
        or candidates.min() < 0
        or candidates.max() >= target_count
    ):
        raise IndexError("Unaligned IDs")
    if np.any(np.diff(np.sort(candidates, axis=1), axis=1) == 0):
        raise ValueError("Candidates must be unique")
    if not np.isfinite(similarity).all() or np.any(
        np.diff(similarity, axis=1) > 1.0e-5
    ):
        raise ValueError("Expected decreasing nearest-neighbour similarities")
    if np.any(np.diff(np.sort(index, axis=1), axis=1) == 0):
        raise ValueError("Reference ligand IDs cannot repeat within one neighbourhood")
    columns = np.empty((*candidates.shape, len(FIELDS)), dtype="f")
    top_ids = np.empty((n, top), "i4")
    top_score = np.empty((n, top), "f")
    degree = np.diff(y.indptr).astype("f")
    support = y.getnnz(axis=0)
    null = (support + 0.5) / (len(degree) + 1.0)
    for lo in range(0, n, batch):
        sl = slice(lo, lo + batch)
        ix = index[sl]
        sim = similarity[sl]
        ids = candidates[sl]
        b, h = ids.shape
        row = np.arange(b)[:, None]
        w, down = balanced(ix, sim, series)
        sizes = degree[ix]
        fair = w * down
        fair /= fair.sum(1, keepdims=True)
        votes = fair * (sizes + 0.5) ** (-0.42)
        votes /= votes.sum(1, keepdims=True)
        rec = y[ix.ravel()].tocoo()
        q, r = divmod(rec.row, k)
        coordinate = q * target_count + rec.col
        total = np.bincount(
            coordinate, weights=votes[q, r], minlength=b * target_count
        ).reshape(b, -1)
        # At the boundary the zero candidates are intentionally unranked.
        total -= np.minimum(0.99 * total, 0.015 * null[None, :])
        choices = np.argpartition(-total, top - 1, axis=1)[:, :top]
        choices.sort(axis=1)
        keep = choices[row, np.argsort(-total[row, choices], axis=1, kind="stable")]
        top_ids[sl] = keep
        top_score[sl] = total[row, keep]
        lookup = np.full((b, target_count), -1, "i4")
        lookup[row, ids] = np.arange(h)
        col = lookup[q, rec.col]
        has = col >= 0
        a, q, r = col[has], q[has], r[has]
        at = q * h + a

        def aggregate(v=None, *, at=at, b=b, h=h):
            return np.bincount(at, weights=v, minlength=b * h).reshape(b, h)

        count = aggregate()
        mass = aggregate(w[q, r])
        corrected = aggregate(fair[q, r])
        peak = np.zeros(b * h, "f")
        np.maximum.at(peak, at, fair[q, r])
        pos = np.full(b * h, k, "i4")
        np.minimum.at(pos, at, r)
        nseries = np.zeros(b * h, "i4")
        if len(at):
            pairs = np.column_stack((at, series[ix[q, r]]))
            distinct = np.unique(pairs, axis=0)
            nseries = np.bincount(distinct[:, 0], minlength=b * h)
        effective = 1.0 / np.sum(fair**2, axis=1, keepdims=True)
        prior = null[ids]
        surprise = np.log1p(effective * corrected / 0.025) - np.log1p(
            effective * prior / 0.025
        )
        fraction = np.where(count > 0, total[row, ids], 0.0)
        values = (
            mass,
            corrected,
            peak.reshape(b, h),
            fraction,
            np.log1p(count),
            np.log1p(nseries.reshape(b, h)),
            surprise,
            (corrected - prior) / np.sqrt(prior * (1 - prior) + 0.01),
            np.log1p(pos.reshape(b, h)),
            np.log1p(np.where(count > 0, _rank(fraction), h)),
            np.where(count > 0, sim[row, np.minimum(pos.reshape(b, h), k - 1)], -1.0),
            np.log1p(effective),
            np.log1p(np.sum(fair * sizes, axis=1, keepdims=True)),
        )
        for j, v in enumerate(values):
            columns[sl, :, j] = v
    return columns, top_ids, top_score
