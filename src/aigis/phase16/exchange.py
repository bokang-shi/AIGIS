"""Contrast the same two receptors across opposite-preference donor compounds."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Exchange:
    """Sparse receptor contrasts for a disjoint training collection.

    Molecule and receptor indices refer to rows and columns supplied by the
    caller, not to coordinates in the query set. Programme is an integer
    chosen to distinguish source and measurement type during construction.
    """

    molecule: np.ndarray
    protein_a: np.ndarray
    protein_b: np.ndarray
    programme: np.ndarray
    orientation: np.ndarray
    family: np.ndarray
    degree: np.ndarray

    @classmethod
    def build(cls, molecule, protein, label, programme):
        """Ignore ambiguous labels within one molecule, receptor and endpoint."""
        d, t, y, g = [np.asarray(v) for v in (molecule, protein, label, programme)]
        if (
            d.ndim != 1
            or t.shape != d.shape
            or g.shape != d.shape
            or y.shape != d.shape
            or not np.isin(y, [0, 1]).all()
            or len(d) == 0
            or min(d.min(), t.min()) < 0
        ):
            raise ValueError(
                "Expected aligned binary observations and nonnegative indices"
            )
        idx = np.lexsort((d, g))
        split = (
            np.flatnonzero((g[idx[1:]] != g[idx[:-1]]) | (d[idx[1:]] != d[idx[:-1]]))
            + 1
        )
        out = []
        for rows in np.split(idx, split):
            if len(rows) < 2:
                continue
            positive = set(t[rows[y[rows] == 1]])
            weak = set(t[rows[y[rows] == 0]])
            valid_pos = sorted(positive - weak)
            valid_neg = sorted(weak - positive)
            mass = len(valid_pos) * len(valid_neg)
            for a in valid_pos:
                for b in valid_neg:
                    out.append(
                        (
                            d[rows[0]],
                            min(a, b),
                            max(a, b),
                            g[rows[0]],
                            1 if a < b else -1,
                            mass,
                        )
                    )
        if not out:
            raise ValueError(
                "No resolvable active and weak observations within an endpoint"
            )
        drug, left, right, group, sign, count = np.asarray(out, dtype=np.int64).T
        family = np.unique(
            np.stack([group, left, right], 1), axis=0, return_inverse=True
        )[1]
        return cls(drug, left, right, group, sign, family, count)

    def contrast(self, variant="opposed", balance=1.0, orientation=None):
        """Return one coefficient for each observed contrast.

        opposed assigns each receptor pair equal weight and each possible
        direction half the mass. With only one observed preference direction
        there is no within-pair contrast. The total signed mass then vanishes.
        """
        sign = self.orientation if orientation is None else np.asarray(orientation)
        if sign.shape != self.molecule.shape or not np.isin(sign, [-1, 1]).all():
            raise ValueError("Supply one direction per donor record")
        g = self.family

        def total(values):
            return np.bincount(g, weights=values)[g]

        freq = total(np.ones(len(g)))
        if variant == "opposed":
            n = total(sign > 0)
            m = freq - n
            valid = (n > 0) & (m > 0)
            w = np.where(sign > 0, 0.5 / np.maximum(n, 1), -0.5 / np.maximum(m, 1))
            w *= valid
        elif variant == "raw":
            w = sign / freq
        elif variant == "prior":
            w = total(sign) / freq**2
        elif variant == "residual":
            w = (sign - total(sign) / freq) / freq
        elif variant == "molecule":
            return sign / self.degree
        elif variant == "size":
            return sign / np.sqrt(self.degree * freq)
        else:
            raise KeyError(variant)
        if balance == 0:
            return w
        # Rescale whole groups. This keeps their signed sum unchanged at
        # zero whenever a conditional contrast or residual is used.
        support = total(1.0 / self.degree) / freq
        return w * support**balance

    def project(self, weights, n_drugs=None, n_targets=None):
        """Project receptor differences to a compact ligand-by-protein map."""
        if n_drugs is None:
            n_drugs = int(self.molecule.max() + 1)
        if n_targets is None:
            n_targets = int(self.protein_b.max() + 1)
        mat = np.zeros((n_drugs, n_targets), np.float64)
        np.add.at(mat, (self.molecule, self.protein_a), weights)
        np.add.at(mat, (self.molecule, self.protein_b), -weights)
        return mat


def score(molecular, receptor, matrix, drug, protein, *, batch=384):
    """Apply the signed response map to specified query pairs only."""
    a, p = np.asarray(drug), np.asarray(protein)
    if (
        a.ndim != 1
        or a.shape != p.shape
        or batch < 1
        or matrix.shape != (molecular.shape[1], receptor.shape[1])
    ):
        raise ValueError("Check receptor and molecular dimensions")
    projection = receptor @ matrix.T
    out = np.empty(len(a), dtype=np.result_type(molecular, projection))
    for start in range(0, len(a), batch):
        sl = slice(start, start + batch)
        out[sl] = np.einsum("ij,ij->i", molecular[a[sl]], projection[p[sl]])
    return out
