"""Allocate a fixed signed response signal according to co-measurement propensity.

The exposure target is defined by two nominated targets having at least
one shared study, endpoint and assay kind. Potencies and the orientation
of any comparison are excluded from the exposure fit. The approach only
models availability in a historical archive, not causal measurement rates.
"""

from __future__ import annotations

import numpy as np


def labels(parent, targets, events):
    """Training-only exposure outcomes for an already issued target list."""
    names = ("parent", "target", "doc", "kind", "endpoint")
    if len(parent) != len(targets) or targets.ndim != 2 or targets.shape[1] < 2:
        raise ValueError("Expected at least two targets per registered molecule")
    if not set(names).issubset(events.dtype.names):
        raise ValueError("Use target and study metadata, with assay kind and endpoint")
    used = parent >= 0
    if np.unique(parent[used]).size != used.sum():
        raise ValueError("One row per parent")
    if np.any(np.diff(np.sort(targets, axis=1), axis=1) == 0):
        raise ValueError("Distinct targets expected")
    y = np.zeros(len(parent), dtype="i1")
    order = np.argsort(parent)
    lookup = np.searchsorted(parent[order], events["parent"])
    q = order[np.minimum(lookup, len(parent) - 1)]
    take = (parent[q] == events["parent"]) & used[q]
    j = q[take]
    group = events[take]
    inside = (targets[j] == group["target"][:, None]).any(1)
    pair = np.column_stack(
        [
            j[inside],
            group["doc"][inside],
            group["kind"][inside],
            group["endpoint"][inside],
            group["target"][inside],
        ]
    )
    one = np.unique(pair, axis=0)
    repeated = np.all(one[1:, :-1] == one[:-1, :-1], axis=1)
    y[one[1:][repeated, 0]] = 1
    return y


def split(parent, scaffold, events, k=4):
    """Keep shared chemical series and indexed studies on the same side."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(parent)
    if k < 2 or n < k or scaffold.shape != (n,):
        raise ValueError("Check group count")
    ids = np.unique(scaffold, return_inverse=True)[1].ravel()
    order = np.argsort(parent)
    row_idx = np.searchsorted(parent[order], events["parent"])
    idx = order[np.minimum(row_idx, n - 1)]
    keep = (events["parent"] == parent[idx]) & (parent[idx] >= 0)
    row = idx[keep]
    doc = np.unique(events["doc"][keep], return_inverse=True)[1].ravel()
    ends = np.concatenate([ids, doc + int(ids.max()) + 1]) + n
    starts = np.concatenate([np.arange(n), row])
    graph = coo_matrix(
        (np.ones(len(starts), bool), (starts, ends)),
        shape=(ends.max() + 1, ends.max() + 1),
    ).tocsr()
    _, partition = connected_components(graph, directed=False)
    comp = partition[:n]
    count = np.bincount(comp)
    load = np.zeros(k, dtype="i4")
    assignment = np.zeros(len(count), dtype="i4")
    for group in np.argsort(-count, kind="stable"):
        j = np.argmin(load)
        assignment[group] = j
        load[j] += count[group]
    fold = assignment[comp]
    if not np.all(load):
        raise ValueError("Not enough independent groups")
    if not np.array_equal(fold[row], assignment[partition[ends[n:]]]):
        raise RuntimeError("A co-measured study spans calibration folds")
    return fold


def fit_model(design, exposure):
    import lightgbm as lgb

    if (
        design.ndim != 2
        or len(design) != len(exposure)
        or not np.isfinite(design).all()
    ):
        raise ValueError("Provide aligned numeric features")
    if set(np.unique(exposure)) != {0, 1}:
        raise ValueError("Need both exposure outcomes")
    data = lgb.Dataset(np.asarray(design, dtype="f"), label=exposure)
    return lgb.train(
        {
            "objective": "binary",
            "num_leaves": 11,
            "learning_rate": 0.075,
            "max_bin": 63,
            "min_data_in_leaf": 72,
            "lambda_l2": 2.0,
            "force_col_wise": True,
            "deterministic": True,
            "seed": 9013,
            "num_threads": 1,
            "metric": "None",
            "verbosity": -1,
        },
        data,
        num_boost_round=57,
    )


def multiplier(predicted, frequency, breadth, mean_breadth):
    if not 0.0 < frequency <= 1.0 or mean_breadth <= 0.0:
        raise ValueError("Invalid historical prevalence or profile size")
    if not np.isfinite(predicted).all() or np.any((predicted < 0) | (predicted > 1)):
        raise ValueError("Expected probabilities")
    amount = np.clip(predicted / frequency, 0.125, 4.0)
    return {
        "uniform": np.ones_like(amount),
        "inverse": amount ** (-0.5),
        "breadth": np.clip(breadth / mean_breadth, 0.125, 4.0),
        "root": np.sqrt(amount),
        "exposure": amount,
    }


def exposure_features(
    targets, reference, p, early, display, anchors, density, maximum, visible, distance
):
    """Build the sign-blind co-report features in prediction order.

    Provide one row of the same selected targets for every per-target field
    except p. There p is a tuple (selected_profile, full_profile), respectively
    the selected marginal probabilities and the full nomination probabilities.
    The training-only reference is a CSR of recorded associations. Maximum is
    the closest eligible assay similarity. Visible is the log of one plus
    local historical evidence mass, pooling strong and weak observations.
    """
    from scipy.sparse import diags

    from .dose_ranking import support

    selected, full = p
    if targets.ndim != 2 or targets.shape[1] < 2 or targets.dtype.kind not in "iu":
        raise ValueError("Use at least two integer targets per query")
    if (
        reference.format != "csr"
        or not reference.has_canonical_format
        or not np.all(reference.data == 1)
    ):
        raise ValueError("Use a canonical binary reference CSR matrix")
    if (
        targets.min() < 0
        or targets.max() >= reference.shape[1]
        or np.any(np.diff(np.sort(targets, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected distinct target indices on the reference axis")
    for matrix in (selected, early, display, anchors, density, maximum, visible):
        if matrix.shape != targets.shape or not np.isfinite(matrix).all():
            raise ValueError("Use aligned, finite exposure fields")
    if len(full) != len(targets) or full.ndim != 2 or distance.shape != (len(targets),):
        raise ValueError("Check the query axes")
    degree = np.diff(reference.indptr)
    count = reference.getnnz(axis=0)
    compact = reference.astype("f")
    gram = (
        compact.T @ (diags(1.0 / np.sqrt(np.maximum(1.0, degree))) @ compact)
    ).tocsr()
    diagonal = gram.diagonal()
    i, j = np.triu_indices(targets.shape[1], 1)
    u, v = targets[:, i], targets[:, j]
    raw = np.asarray(gram[u.ravel(), v.ravel()]).reshape(len(targets), -1)
    association = raw / np.sqrt((diagonal[u] + 0.05) * (diagonal[v] + 0.05))
    breadth = selected.sum(1)
    columns = [breadth, full.sum(1), distance, anchors.sum(1), np.sum(raw > 0, axis=1)]
    multi = np.asarray(compact.T @ (degree >= 5)).ravel() / np.maximum(count, 1)
    for x in (
        np.log1p(count[targets]),
        multi[targets],
        association,
        np.log1p(raw),
        selected,
        early,
        display,
        support(density),
        maximum,
        np.log1p(density),
        visible,
    ):
        columns.extend([x.mean(1), x.std(1), x.max(1), x.min(1), x[:, 0]])
    data = np.column_stack(columns).astype("f")
    if not np.isfinite(data).all():
        raise ArithmeticError("Invalid exposure features")
    return data, breadth


def allocated_order(targets, display, correction, coefficient, predicted, base_rate):
    """Rescale a fixed signed update. Preserve all members and stable ties."""
    from .dose_ranking import reordered

    if predicted.shape != (len(targets),) or not 0 < base_rate <= 1:
        raise ValueError(
            "Supply one exposure probability per query and a positive base rate"
        )
    if (
        np.any((predicted < 0.0) | (predicted > 1.0))
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("Invalid exposure probability")
    if not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Supply a nonnegative correction strength")
    scale = np.sqrt(np.clip(predicted / base_rate, 0.125, 4.0))
    return reordered(targets, display, correction * scale[:, None], coefficient)
