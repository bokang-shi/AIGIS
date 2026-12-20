"""Measure the training mass at several combinations of ligand and target ranks."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def _indices(pairs):
    x = np.asarray(pairs)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not len(x)
        or x.dtype.kind not in "iu"
        or x.min() < 0
    ):
        raise ValueError("Expected nonnegative integer pairs")
    return x.astype(np.intp, copy=False)


def assay_weights(pairs, outcomes, *, method="opportunity"):
    """Return mean-one mass per distinct measurement.

    The opportunity, balanced, repeated and uniform rules use only the measured
    target list of each training ligand. The reversal control also uses labels.
    """
    x = _indices(pairs)
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Collapse repeated ligand-target records before fitting")
    y = np.asarray(outcomes)
    if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary response per reference pair")
    a, b = [np.unique(column, return_inverse=True)[1].reshape(-1) for column in x.T]
    u, v = [np.bincount(axis)[axis].astype(float) for axis in (a, b)]
    base = (u * v) ** (-0.42)
    if method == "opportunity":
        mass = base / np.sqrt(1.0 + (u - 1.0) * (v - 1.0))
    elif method == "balanced":
        mass = base
    elif method == "uniform":
        mass = np.ones_like(base)
    elif method in ("repeated", "reversal"):

        def edges(weight):
            result = csr_matrix((weight, (a, b)))
            result.eliminate_zeros()
            return result

        def closed(left, right):
            return (left @ (right.T @ left))[a, b].A1

        active = edges(y.astype(float))
        weak = edges(1.0 - y.astype(float))
        observed = active + weak
        count = closed(observed, observed) - u - v + 1.0
        if method == "repeated":
            mass = base / np.sqrt(count + 1.0)
        else:
            swaps = np.where(y == 1, closed(weak, active), closed(active, weak))
            mass = base * np.sqrt((swaps + 0.5) / (count + 1.0))
    else:
        raise ValueError("Unknown assay weighting")
    return (mass / mass.mean()).astype(np.float32)


def _ranks(values, ends):
    # A tie spanning a threshold goes to the wider neighbourhood.
    v = np.asarray(values)
    if v.ndim != 3 or not min(v.shape) or not np.isfinite(v).all():
        raise ValueError("Provide finite query x view x reference similarities")
    cuts = [v.shape[-1] - end - 1 for end in ends if end < v.shape[-1]]
    codes = np.zeros(v.shape, dtype=np.uint8)
    if cuts:
        partition = np.partition(v, cuts, axis=-1)
        for at in cuts:
            codes += v <= partition[..., at : at + 1]
    return codes


def rank_cells(
    ligand_similarity,
    protein_similarity,
    query_pairs,
    pairs,
    outcomes,
    *,
    method="opportunity",
):
    """Count weighted actives and comparators in nested rectangles.

    The two similarity arrays are query entity x view x reference entity.
    The integer pairs refer to entity rows on the query and reference axes,
    respectively. A receptor view can use different units from a ligand view.
    """
    d = _ranks(ligand_similarity, (1, 4, 16, 64, 256))
    t = _ranks(protein_similarity, (1, 3, 9, 27, 81))
    q = _indices(query_pairs)
    g = _indices(pairs)
    for axis, matrix in enumerate((d, t)):
        if q[:, axis].max() >= len(matrix) or g[:, axis].max() >= matrix.shape[-1]:
            raise ValueError("Coordinates exceed similarity tensor")
        if len(np.unique(g[:, axis])) != matrix.shape[-1]:
            raise ValueError("Include only reference entities with measured pairs")
    w = assay_weights(g, outcomes, method=method)
    y = np.asarray(outcomes, dtype=np.float32)
    mass = np.column_stack((w * y, w * (1.0 - y)))
    values = np.zeros((len(q), d.shape[1], t.shape[1], 6, 6, 2), dtype=np.float32)
    for i, (drug, protein) in enumerate(q):
        for j in range(d.shape[1]):
            a = d[drug, j, g[:, 0]]
            for k in range(t.shape[1]):
                np.add.at(values[i, j, k], (a, t[protein, k, g[:, 1]]), mass)
    return values.cumsum(-3).cumsum(-2)
