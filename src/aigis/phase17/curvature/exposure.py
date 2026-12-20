"""Reference-only comparisons of measured pair availability and residue similarity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


def aligned_identity(columns):
    """Cosine of matching non-gap residues at the same alignment position."""
    a = np.asarray(columns)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "US":
        raise ValueError("Supply a nonempty receptor-by-position character matrix")
    aa = a.astype("U")
    if np.any(np.char.str_len(aa) > 1):
        raise ValueError("Use one residue per aligned position")
    i, j = np.where((aa != "-") & (aa != "") & (aa != "."))
    alphabet, token = np.unique(aa[i, j], return_inverse=True)
    size = np.bincount(i, minlength=len(a))
    if not np.all(size):
        raise ValueError("A sequence contains no aligned residues")
    columns = j * len(alphabet) + token.reshape(-1)
    design = csr_matrix(
        (1.0 / np.sqrt(size[i]), (i, columns)),
        shape=(len(a), a.shape[1] * len(alphabet)),
    )
    return (design @ design.T).toarray()


@dataclass(frozen=True)
class Coverage:
    """Each field is a vector, one value per query."""

    conditional: np.ndarray
    marginal: np.ndarray

    @property
    def enrichment(self):
        """Log ratio of ligand-conditioned support to reference support."""
        return self.conditional - self.marginal


def sequence_coverage(
    ligand,
    protein,
    ligand_query,
    protein_query,
    *,
    degree=0.42,
    temperature=12.0,
    power=4.0,
    nearest=384,
    batch=128,
):
    """Estimate label-blind support for individual candidate pairs.

    The first two arrays give measured reference pairs. Similarity matrices
    have one row per query, and columns indexed by ligand and protein IDs.
    Ties use the first matching reference row. Set nearest to None to use
    every pair. Marginal support always uses the full reference.
    """
    d, t = np.asarray(ligand), np.asarray(protein)
    if d.ndim != 1 or d.shape != t.shape or not len(d):
        raise ValueError("Use one ligand ID and one protein ID per reference pair")
    if any(v.dtype.kind not in "iu" or v.min() < 0 for v in (d, t)):
        raise ValueError("Use nonnegative integer IDs")
    c, p = np.asarray(ligand_query), np.asarray(protein_query)
    if c.ndim != 2 or p.ndim != 2 or len(c) != len(p):
        raise ValueError("Use aligned two-dimensional query arrays")
    if c.shape[1] <= d.max() or p.shape[1] <= t.max():
        raise ValueError("Query columns do not cover the reference pairs")
    if (
        any(not np.isfinite(v) or v < 0 for v in (degree, temperature, power))
        or power == 0
    ):
        raise ValueError("Use finite nonnegative weighting and a positive power")
    if nearest is not None and (
        not isinstance(nearest, (int, np.integer)) or nearest < 1
    ):
        raise ValueError("Use a positive integer or None for nearest")
    if not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError("Use a positive batch size")
    _, first = np.unique(np.column_stack((d, t)), axis=0, return_index=True)
    first.sort()
    d, t = d[first], t[first]
    a, b = (np.unique(z, return_inverse=True)[1].reshape(-1) for z in (d, t))
    density = np.bincount(a)[a] * np.bincount(b)[b]
    mass = density.astype(float) ** -degree
    conditional = np.empty(len(c), float)
    marginal = np.empty(len(c), float)
    for first_row in range(0, len(c), batch):
        sl = slice(first_row, first_row + batch)
        chem = np.asarray(c[sl][:, d], float)
        seq = np.asarray(p[sl][:, t], float)
        if not np.isfinite(chem).all() or not np.isfinite(seq).all():
            raise ValueError("Nonfinite reference similarities")
        seq = np.maximum(seq, 0.0) ** power
        marginal[sl] = np.log(np.maximum(seq @ mass / mass.sum(), 1.0e-11))
        z = mass
        if nearest is not None and nearest < len(d):
            k = np.argsort(-chem, axis=1, kind="stable")[:, :nearest]
            chem = np.take_along_axis(chem, k, axis=1)
            seq = np.take_along_axis(seq, k, axis=1)
            z = mass[k]
        w = np.exp(temperature * (chem - chem.max(axis=1, keepdims=True))) * z
        estimate = (w * seq).sum(axis=1) / w.sum(axis=1)
        conditional[sl] = np.log(
            np.maximum(estimate, 1.0e-11) if nearest is None else estimate + 1.0e-12
        )
    return Coverage(conditional, marginal)
