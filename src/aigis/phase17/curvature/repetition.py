"""Increase regularisation on repeated comparisons in a measured response graph."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

from ..cycles.circulation import basis
from ..cycles.model import CycleModel, Support, _Axis, _kernel
from .routing import _axis, _product, _unrestricted, protein_support, route


def penalties(left, right):
    """Return one relative ridge multiplier per distinct retained pair.

    Count complete two-ligand, two-protein rectangles on the retained
    incidence graph. A rectangle contributes irrespective of its labels.
    """
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 1 or not a.size or a.shape != b.shape:
        raise ValueError("Use matched nonempty index vectors")
    if any(x.dtype.kind not in "iu" or x.min() < 0 for x in (a, b)):
        raise ValueError("Expected nonnegative integer indices")
    i, j = (np.unique(v, return_inverse=True)[1].reshape(-1) for v in (a, b))
    if i.max() < j.max():
        i, j = j, i
    edges = csr_matrix((np.ones(len(i)), (i, j)))
    if edges.nnz != len(i):
        raise ValueError("Use one row per measured pair")
    shared = edges.T @ edges
    # Count closed walks, then subtract those revisiting an endpoint.
    count = (edges @ shared)[i, j].A1 - np.bincount(i)[i] - np.bincount(j)[j] + 1.0
    raw = np.sqrt(1.0 + count)
    return np.clip(raw / np.exp(np.log(raw).mean()), 0.04, 25.0)


def fit_repeated(support, ligand_kernel, protein_kernel, *, ridge=0.5):
    """Fit a CycleModel with the repeated-comparison penalty.

    The support is prepared once from the reference measurements. Both
    kernels must use the same row IDs as in the original reference table.
    """
    if not len(support.rows):
        raise ValueError("No alternating cycles in the training graph")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Ridge must be positive and finite")
    d, ids_d, a = _kernel(ligand_kernel, support.left)
    t, ids_t, b = _kernel(protein_kernel, support.right)
    n = basis(a, b + len(ids_d)).astype(float)
    if not n.shape[1]:
        raise ValueError("No interaction subspace")
    gram = d[np.ix_(a, a)].astype(float)
    gram *= t[np.ix_(b, b)]
    gram.flat[:: len(a) + 1] += ridge * penalties(a, b)
    projected = n.T @ (n.T @ gram).T
    del gram
    factor = cho_factor((projected + projected.T) * 0.5, lower=True)
    weights = n @ cho_solve(factor, n.T @ support.y)
    return CycleModel(
        support,
        _Axis(ids_d, a, d.mean(0), len(ligand_kernel)),
        _Axis(ids_t, b, t.mean(0), len(protein_kernel)),
        n,
        factor,
        weights,
    )


def evaluate(
    ligand,
    protein,
    active,
    controls,
    *,
    ligand_kernel,
    local_kernel,
    receptor_kernel,
    ligand_query,
    local_query,
    receptor_query,
    batch=256,
):
    """Return routed scores and controls for the same ordered query pairs.

    Both input channels of route() use the repeated-comparison score here.
    One is scaled by query sensitivity and the other is also centred and
    scaled across the actual fit and margin-matched controls.
    """
    support = Support.prepare(ligand, protein, active)
    if not len(ligand_query) == len(local_query) == len(receptor_query):
        raise ValueError("Query row counts differ")
    y = np.asarray(controls)
    if y.ndim != 2 or not y.shape[1] or y.shape[0] != len(support.rows):
        raise ValueError("Supply controls for all retained rows")
    model = fit_repeated(support, ligand_kernel, local_kernel)
    estimate = model.evaluate(ligand_query, local_query, batch=batch, controls=y)
    del model
    comp = _axis(ligand_kernel, ligand_query, support.left)
    prot = _axis(receptor_kernel, receptor_query, support.right)
    gram, query = _product(comp, prot)
    free = _unrestricted(gram, query, np.column_stack([support.y, y]), 0.5)
    coverage = protein_support(ligand, protein, receptor_kernel, receptor_query)
    return route(coverage, comp[3], estimate.unit, estimate.unit, free)
