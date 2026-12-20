"""Nearest-evidence scoring with one historical inventory, no fitted protein IDs.

Use this class on small batches. Columns of the supplied observations index a
historical receptor donor roster. Construct a new library for a new training
mask. Removing a record from the active matrix alone would leak exposure.
"""

from __future__ import annotations

import numpy as np

from .rank_reference import NearestReference
from .support_pool import support_pool


def panel_strata(n_ligands, n_donors, i, t, source):
    """Source times number of distinct assayed proteins in the fitted catalogue.

    Counts of 1, 2–4 and 5+ are separate groups. No unavailable target sets,
    receptor labels or future observations enter the calculation.
    """
    source = np.asarray(source)
    i, t = np.asarray(i), np.asarray(t)
    if (
        i.ndim != 1
        or not len(i)
        or i.shape != t.shape
        or n_ligands < 1
        or n_donors < 1
        or not np.issubdtype(i.dtype, np.integer)
        or not np.issubdtype(t.dtype, np.integer)
        or source.shape != (n_ligands,)
        or np.any((i < 0) | (i >= n_ligands))
        or np.any((t < 0) | (t >= n_donors))
    ):
        raise ValueError("Use contiguous, valid training ligand and donor indices")
    rows = np.unique(i.astype("i8") * n_donors + t) // n_donors
    count = np.bincount(rows, minlength=n_ligands)
    if count.min() < 1:
        raise ValueError(
            "Restrict the library to compounds with eligible training records"
        )
    code = np.unique(source, return_inverse=True)[1].ravel()
    return 3 * code + (count > 1).astype(int) + (count > 4).astype(int)


def similarities(raw, weights, library, n_ligands):
    """Compute two continuous scores per reference from supplied projected features.

    Query and reference chunks must be 384-dimensional vectors in the
    original projected graph and molecular-language order. Use float32 CPU
    arithmetic. Quantized ties in an archived historical search can differ.
    """
    from .external_candidates import views

    codes = views(raw, weights)
    targets = np.empty((2, len(raw), n_ligands), dtype=np.float32)
    start = 0
    for block in library:
        n = len(block)
        if n == 0:
            continue
        stop = start + n
        if stop > n_ligands:
            raise ValueError("Excess library rows")
        hist = views(block, weights)
        chem = codes["chemical"] @ hist["chemical"].T
        profile = codes["profile"] @ hist["profile"].T
        response = codes["response"] @ hist["response"].T
        targets[0, :, start:stop] = chem
        targets[1, :, start:stop] = 0.45 * chem + 0.40 * profile + 0.15 * response
        start = stop
    if start != n_ligands:
        raise ValueError("Incomplete library")
    return targets


class DonorSurprise:
    def __init__(self, n_ligands, n_donors, ligand, donor, active, source=None):
        strata = (
            None
            if source is None
            else panel_strata(n_ligands, n_donors, ligand, donor, source)
        )
        self.index = NearestReference(
            n_ligands, n_donors, ligand, donor, active, strata
        )

    def excess(self, similarity, level=0.05):
        """Average positive excess log evidence over the two chemistry views.

        Returns [query, 3, donor] in observed, active, weak order. A single
        feature bank can be passed by adding a leading axis of length one.
        """
        if not 0.0 < level < 1.0:
            raise ValueError("Invalid evidence threshold")
        s = np.asarray(similarity)
        if s.ndim != 3 or not len(s) or not s.shape[1] or s.shape[2] != self.index.size:
            raise ValueError("Expected a [view,query,ligand] similarity array")
        return np.mean(
            [np.maximum(0.0, self.index.score(x) + np.log(level)) for x in s],
            axis=0,
            dtype=np.float32,
        )

    def evidence(
        self, raw, weights, library, projection, *, temperature=0.0, level=0.05
    ):
        similarities_q = similarities(raw, weights, library, self.index.size)
        values = self.excess(similarities_q, level)
        return support_pool(
            0.5 * (values[:, 0] + values[:, 1]), projection, temperature
        )
