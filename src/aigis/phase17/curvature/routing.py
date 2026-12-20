"""Pair-local response scores with matched outcome controls.

Input kernels are supplied directly. The model never needs similarities
between different query pairs or counts computed over held examples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, softmax

from ..cycles.model import Support
from .fisher import Profiled


@dataclass(frozen=True)
class Scores:
    """Columns hold the true fit and each fixed-margin control in order."""

    routed: np.ndarray
    unconstrained: np.ndarray
    uniform: np.ndarray
    fisher: np.ndarray
    standardised: np.ndarray
    support: np.ndarray
    protein_gate: np.ndarray
    joint_gate: np.ndarray


def _reference(similarity, query, ids):
    ref = np.asarray(similarity)
    cross = np.asarray(query)
    if ref.ndim != 2 or ref.shape[0] != ref.shape[1] or ref.shape[0] <= int(ids.max()):
        raise ValueError("Reference similarities must cover the supplied entity IDs")
    if cross.ndim != 2 or cross.shape[1] != len(ref):
        raise ValueError("Use matching query and reference columns")
    k = np.asarray(ref[np.ix_(ids, ids)], dtype=float)
    q = np.asarray(cross[:, ids], dtype=float)
    if (
        not np.isfinite(k).all()
        or not np.isfinite(q).all()
        or not np.allclose(k, k.T, atol=1e-5)
    ):
        raise ValueError(
            "Use a finite symmetric reference and finite query similarities"
        )
    return k, q


def _axis(similarity, query, indices):
    unique, position = np.unique(indices, return_inverse=True)
    k, q = _reference(similarity, query, unique)
    cross = q - k.mean(0, keepdims=True)
    cross -= cross.mean(1, keepdims=True)
    return k, cross, position.reshape(-1), q.max(1)


def _product(drug, protein):
    a, q, i, _ = drug
    b, s, j, _ = protein
    g = a[np.ix_(i, i)]
    g *= b[np.ix_(j, j)]
    x = q[:, i]
    x *= s[:, j]
    return g, x


def _unrestricted(g, x, labels, penalty):
    """Regularised product kernel with a free constant intercept."""
    g.flat[:: len(g) + 1] += penalty
    factor = cho_factor(g.T, lower=True, overwrite_a=True)
    coef = cho_solve(factor, np.column_stack([labels, np.ones(len(g))]))
    weight = coef[:, :-1] - coef[:, [-1]] * (coef[:, :-1].sum(0) / coef[:, -1].sum())
    return x @ weight


def protein_support(ligand, protein, receptor_kernel, receptor_query):
    """Similarity-weighted log coverage against leave-self support.

    Count every unique reference pair, including edges with a fixed outcome.
    Use the full reference protein axis in both input similarity matrices.
    """
    pairs = np.unique(np.column_stack((ligand, protein)), axis=0)
    ids, count = np.unique(pairs[:, 1], return_counts=True)
    if len(ids) < 2:
        raise ValueError("At least two reference proteins are needed")
    base, query = _reference(receptor_kernel, receptor_query, ids)
    np.fill_diagonal(base, -np.inf)
    logcount = np.log1p(count)
    standard = softmax(5.0 * base, axis=1) @ logcount
    value = softmax(5.0 * query, axis=1) @ logcount
    return (value - standard.mean()) / max(standard.std(), 1.0e-5)


def route(support, nearest, uniform, fisher, unconstrained):
    """Return individual and routed scores with control columns preserved."""
    support = np.asarray(support, dtype=float)
    nearest = np.asarray(nearest, dtype=float)
    uniform, fisher, unconstrained = (
        np.asarray(x, dtype=float) for x in (uniform, fisher, unconstrained)
    )
    if (
        support.ndim != 1
        or nearest.shape != support.shape
        or uniform.ndim != 2
        or len(uniform) != len(support)
    ):
        raise ValueError("Use one score row per query")
    if (
        uniform.shape != fisher.shape
        or uniform.shape != unconstrained.shape
        or uniform.shape[1] < 2
    ):
        raise ValueError("Scores need the same positive number of controls")
    if not all(
        np.isfinite(x).all() for x in (support, nearest, uniform, fisher, unconstrained)
    ):
        raise ValueError("A score or support measure was nonfinite")
    protein = expit(3.0 * (support - 0.5))
    joint = expit(3.0 * (0.5 * (support + 9.0 * (nearest - 0.45)) - 0.5))
    centre = fisher.mean(1, keepdims=True)
    adjusted = (fisher - centre) / (fisher.std(1, keepdims=True) + 0.1)
    inner = (1.0 - joint[:, None]) * uniform + joint[:, None] * adjusted
    routed = (1.0 - protein[:, None]) * inner + 3.0 * protein[:, None] * unconstrained
    return Scores(
        routed, unconstrained, uniform, fisher, adjusted, support, protein, joint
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
    variance_floor=1.0e-5,
):
    """Fit a joint cold score using historical similarities and binary outcomes.

    Supply controls aligned to Support.prepare(...).rows. Kernel rows and columns
    use the supplied entity identifiers. Query matrices use these same columns
    and share the same order of new molecule-protein pairs. The local and
    receptor kernels correspond to two potentially distinct protein views.
    """
    support = Support.prepare(ligand, protein, active)
    if not len(support.rows):
        raise ValueError("No mutable responses")
    if not len(ligand_query) == len(local_query) == len(receptor_query):
        raise ValueError("Query row counts differ")
    a, b = support.left, support.right
    y = support.y
    v = np.asarray(controls)
    if v.ndim != 2 or len(v) != len(y) or v.shape[1] == 0:
        raise ValueError("Controls must cover all mutable responses")
    lig = _axis(ligand_kernel, ligand_query, a)
    local = _axis(local_kernel, local_query, b)
    hybrid = _axis(receptor_kernel, receptor_query, b)
    x = lig[2]
    left, right = x, local[2] + len(lig[0])
    model = Profiled(left, right, y, batch=batch, floor=variance_floor)
    labels = model.validate(np.column_stack((y, v)))
    g, q = _product(lig, local)
    normal = model.normal(g)
    del g
    uniform = model.run(normal, q, labels, strength=0.0, ridge=0.125)["unit"]
    fisher = model.run(normal, q, labels, strength=1.0, ridge=0.125)["unit"]
    del normal, q
    g, q = _product(lig, hybrid)
    free = _unrestricted(g, q, labels, 0.5)
    z = protein_support(ligand, protein, receptor_kernel, receptor_query)
    return route(z, lig[3], uniform, fisher, free)
