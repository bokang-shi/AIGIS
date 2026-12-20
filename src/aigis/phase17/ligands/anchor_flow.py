"""Condition a molecule's reference ensemble on earlier target suggestions.

Infer mixture weights over the retrieved historical ligands. The first few
predicted targets supply a soft label distribution to explain. Do not use
query observations. Anchors and possible replacements must be disjoint.
"""

from __future__ import annotations

import numpy as np

from .neighbourhood import balanced


def posterior(weights, evidence, profile, background, *, strength=0.4, iterations=8):
    """EM updates for a regularised mixture of historical target profiles.

    evidence[q,d,a] gives donor d's conditional label probability on anchor
    a. A fixed background component can explain an incompatible anchor.
    profile is a soft forecast on the anchors, normalised here per query.
    strength weights KL(prior || fitted) in the maximised objective.
    """
    if (
        weights.ndim != 2
        or evidence.ndim != 3
        or evidence.shape[:2] != weights.shape
        or not weights.size
    ):
        raise ValueError("Aligned query and reference matrices required")
    if profile.shape != background.shape or profile.shape != (
        len(weights),
        evidence.shape[2],
    ):
        raise ValueError("Check anchor and background distributions")
    if not strength > 0.0 or not np.isfinite(strength) or iterations < 0:
        raise ValueError("Use positive regularisation and nonnegative iteration count")
    if any(
        not np.isfinite(x).all() or np.any(x < 0.0)
        for x in (weights, evidence, profile, background)
    ):
        raise ValueError("Check finite, nonnegative inputs")
    if (
        np.any(profile.sum(1) <= 0.0)
        or np.any(weights.sum(1) <= 0.0)
        or np.any(background <= 0.0)
    ):
        raise ValueError(
            "A nonzero forecast, prior mass and strictly positive background are required"
        )
    prior = weights / weights.sum(1, keepdims=True)
    importance = profile / profile.sum(1, keepdims=True)
    w = prior
    for _ in range(iterations):
        probability = background + np.einsum("qk,qkh->qh", w, evidence)
        allocation = w * np.einsum("qh,qkh->qk", importance / probability, evidence)
        w = prior * strength + allocation
        w = w / w.sum(1, keepdims=True)
    return w


def flow(
    records,
    series,
    index,
    similarity,
    anchors,
    profile,
    *,
    strength=0.4,
    iterations=8,
    noise=0.25,
    counts=None,
):
    """Produce prior/conditioned donor weights and a sparse donor label map.

    Use with small query batches. Returned coordinates are query, donor
    (column of index) and target. Summing the returned weights at those
    coordinates yields expected inclusion without query labels.
    """
    if records.format != "csr" or not records.has_canonical_format:
        raise ValueError("Supply canonical binary reference labels")
    if anchors.shape != profile.shape or anchors.ndim != 2 or not anchors.size:
        raise ValueError("Provide some anchor predictions for every molecule")
    if (
        not 0.0 < noise < 1.0
        or index.shape != similarity.shape
        or index.ndim != 2
        or len(anchors) != len(index)
    ):
        raise ValueError("Check the mixture and alignment")
    if (
        series.shape != (records.shape[0],)
        or not np.isfinite(similarity).all()
        or np.any(np.diff(similarity, 1) > 1.0e-5)
    ):
        raise ValueError("Supply series groups and descending reference similarities")
    b, k = index.shape
    for arr, limit in ((index, records.shape[0]), (anchors, records.shape[1])):
        if (
            arr.dtype.kind not in "iu"
            or not arr.size
            or arr.min() < 0
            or arr.max() >= limit
        ):
            raise ValueError("Check reference and target keys")
        if np.any(np.diff(np.sort(arr, axis=1), axis=1) == 0):
            raise ValueError("Use distinct references and anchors")
    score, penalty = balanced(index, similarity, series)
    mass = score * penalty
    rows = records[index.ravel()].tocoo()
    if not np.all(rows.data == 1):
        raise ValueError("Donor records must be binary")
    q, d = np.divmod(rows.row, k)
    targets = rows.col
    coordinates = np.full((b, records.shape[1]), -1, "i4")
    coordinates[np.arange(b)[:, None], anchors] = np.arange(anchors.shape[1])
    at = coordinates[q, targets]
    a = at >= 0
    size = np.bincount(rows.row, minlength=b * k).reshape(b, k)
    donor = np.zeros((b, k, anchors.shape[1]), "d")
    donor[q[a], d[a], at[a]] = 1.0 / size[q[a], d[a]]
    flat = (
        np.bincount(records.indices, minlength=records.shape[1])
        if counts is None
        else counts
    )
    if (
        flat.shape != (records.shape[1],)
        or flat.sum() != records.nnz
        or np.any(flat < 0)
    ):
        raise ValueError("Use the complete reference target counts")
    prevalence = (flat[anchors] + 0.5) / (records.nnz + 0.5 * len(flat))
    baseline = prevalence * noise / (1.0 - noise)
    prior = mass / mass.sum(1, keepdims=True)
    fitted = posterior(
        prior.astype("d"),
        donor,
        profile,
        baseline,
        strength=strength,
        iterations=iterations,
    )
    return prior, fitted, (q, d, targets)
