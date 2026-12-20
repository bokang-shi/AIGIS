"""Compound-specific target links among retrieved ligands.

When considering a candidate, remove its contribution to each reference's
overlap with the predicted profile. Distinguish agreement across chemical
series from variation within a single series. Only earlier binary records
enter these calculations. A missing record is not a measured weak response.
"""

from __future__ import annotations

import numpy as np

from .neighbourhood import balanced

COLUMNS = (
    "mass",
    "cooccurrence",
    "expectation",
    "conditional",
    "covariance",
    "within",
    "between",
    "correlation",
    "overlap",
    "own_mean",
    "own_within",
    "overlap_effective",
    "log_evidence",
    "co_series",
)


def _segment(ids):
    b, k = ids.shape
    order = np.argsort(ids, axis=1, kind="stable")
    x = np.take_along_axis(ids, order, axis=1)
    unique = np.column_stack([np.ones(b, bool), x[:, 1:] != x[:, :-1]])
    out = np.empty_like(order)
    np.put_along_axis(out, order, np.cumsum(unique.ravel()).reshape(b, k) - 1, axis=1)
    return out


def _block(records, series, idx, mass, candidates, heads, priority, shrinkage):
    b, k = idx.shape
    h = candidates.shape[1]
    row = np.arange(b)[:, None]
    total = b * h
    links = records[idx.ravel()].tocoo()
    owner, rank = np.divmod(links.row, k)
    target = links.col
    lookup = np.zeros((b, records.shape[1]), dtype="f")
    lookup[row, heads] = priority
    own = lookup[row, candidates].astype("d")
    affinity = np.bincount(
        links.row, weights=lookup[owner, target], minlength=b * k
    ).reshape(b, k)
    del lookup
    positions = np.full((b, records.shape[1]), -1, "i4")
    positions[row, candidates] = np.arange(h)
    col = positions[owner, target]
    keep = col >= 0
    q, r = owner[keep], rank[keep]
    flat = q * h + col[keep]
    wt = mass[q, r]
    strength = affinity[q, r] - own.ravel()[flat]

    def tally(y):
        return np.bincount(flat, weights=y, minlength=total).reshape(b, h)

    p = tally(wt)
    pr = tally(wt * strength)
    other = (mass * affinity).sum(1, keepdims=True) - own * p
    joint0 = p * other
    # E[y * E[R | g]] minus the contribution induced by including the
    # candidate itself in the head. Each y=1 owns a single reference row.
    gs = _segment(series[idx])
    group = gs[q, r]
    denom = np.bincount(gs.ravel(), weights=mass.ravel())
    group_aff = np.bincount(gs.ravel(), weights=(mass * affinity).ravel()) / denom
    pair = group.astype("i8") * h + col[keep]
    _, back = np.unique(pair, return_inverse=True)
    by_group = np.bincount(back, weights=wt)[back] / denom[group]
    across = tally(wt * (group_aff[group] - own.ravel()[flat] * by_group))
    # E[Cov(y,R_{-t}|g)] and Cov(E[y|g],E[R_{-t}|g]).
    within = pr - across
    between = across - joint0
    # Weighted variances separate one over-represented series from replicated
    # evidence. The total variance uses the same excluded loading as above.
    pro_var = (
        (mass * affinity**2).sum(1, keepdims=True)
        - 2.0 * own * pr
        - own**2 * p
        - other**2
    )
    var = p * (1.0 - p)
    scale = np.sqrt(
        (np.maximum(var, 0) + shrinkage) * (np.maximum(pro_var, 0) + shrinkage)
    )
    cond = (pr + shrinkage * p) / (other + shrinkage)
    mean = pr / (p + shrinkage)
    within_y = tally(wt * (1.0 - by_group))
    eff = (other + shrinkage) ** 2 / (np.maximum(pro_var, 0) + other**2 + shrinkage)
    co_series = np.zeros(total, "i4")
    if len(flat):
        subset = strength > 1.0e-8
        _, first = np.unique(pair[subset], return_index=True)
        co_series = np.bincount(flat[subset][first], minlength=total)
    e = np.log1p(pr / shrinkage) - np.log1p(joint0 / shrinkage)
    return np.stack(
        (
            p,
            pr,
            joint0,
            cond,
            pr - joint0,
            within,
            between,
            (pr - joint0) / scale,
            other,
            mean,
            within_y,
            eff,
            e,
            np.log1p(co_series.reshape(b, h)),
        ),
        axis=-1,
    ).astype("f")


def profile_link(
    records,
    index,
    similarity,
    series,
    candidates,
    profile,
    *,
    importance=None,
    shrinkage=0.0125,
    batch=128,
):
    """Return target × statistic features without referencing query truth.

    Each profile row contains the IDs of some high-ranked targets. Candidate
    targets may be in that list. Each target's own loading is subtracted
    without rescaling the other loadings. IDs are local to the same catalogue.
    """
    if (
        records.format != "csr"
        or not records.has_canonical_format
        or not np.all(records.data == 1.0)
    ):
        raise ValueError("Use canonical binary reference labels")
    if (
        index.shape != similarity.shape
        or not np.isfinite(similarity).all()
        or series.shape != (records.shape[0],)
    ):
        raise ValueError("Check the reference data")
    if batch < 1 or not shrinkage > 0.0 or np.any(np.diff(similarity, axis=1) > 1.0e-5):
        raise ValueError("Positive block and shrinkage, sorted neighbours required")
    for arr, limit in (
        (index, records.shape[0]),
        (candidates, records.shape[1]),
        (profile, records.shape[1]),
    ):
        if (
            arr.ndim != 2
            or len(arr) != len(index)
            or arr.dtype.kind not in "iu"
            or not arr.size
        ):
            raise ValueError("Use nonempty integer rows on the same query axis")
        if (
            arr.min() < 0
            or arr.max() >= limit
            or np.any(np.diff(np.sort(arr, axis=1), axis=1) == 0)
        ):
            raise ValueError("Expected distinct valid neighbours and target IDs")
    if importance is None:
        importance = (np.arange(profile.shape[1]) + 1.0) ** (-0.5)
    pri = np.broadcast_to(importance, profile.shape).astype("d")
    if not np.isfinite(pri).all() or np.any(pri < 0.0) or np.any(pri.sum(1) <= 0.0):
        raise ValueError("Profile weights must be finite with positive total")
    pri = pri / pri.sum(1, keepdims=True)
    output = np.empty((*candidates.shape, len(COLUMNS)), dtype="f")
    for a in range(0, len(index), batch):
        part = slice(a, a + batch)
        idx = index[part]
        base, correction = balanced(idx, similarity[part], series)
        p = base.astype("d") * correction
        p = np.maximum(p, np.finfo("f").tiny)
        p /= p.sum(1, keepdims=True)
        output[part] = _block(
            records,
            series,
            idx,
            p,
            candidates[part],
            profile[part],
            pri[part],
            shrinkage,
        )
    if not np.isfinite(output).all():
        raise ArithmeticError("Invalid profile result")
    return output
