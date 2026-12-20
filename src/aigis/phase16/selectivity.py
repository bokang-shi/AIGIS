"""Single-compound receptor contrasts and relative selectivity.

Every difference is in the direction "left receptor minus right receptor".
Use the same ordered pair and endpoint for both ligands when comparing a
chemical series. The returned margins are signed ranking scores. They are
not probabilities, pX estimates or receptor discovery scores.
"""

from __future__ import annotations

import numpy as np


def _vector(a, n, key):
    a = np.asarray(a, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{key} must be a finite vector of length {n}")
    return a


def _similarities(fp, sizes, index):
    # Memory is linear in the number of reference rows. Each column is
    # the Jaccard overlap for a different binary fingerprint.
    both = np.unpackbits(np.bitwise_and(fp, fp[index]), axis=2).sum(2)
    union = sizes + sizes[index] - both
    return (both / np.maximum(1, union)).astype(np.float32)


def _views(sim):
    first = sim[:, 0]
    mean = np.zeros(len(first), dtype=np.float32)
    for column in sim.T:
        mean += np.float32(0.2) * column
    return first, mean


def study_response(query, reference, potency_difference, study, width, *, cap=128):
    """Return the chemistry-predictable component of relative potency.

    query is an unsigned byte array shaped (5, bytes_per_fingerprint).
    reference has one row per eligible historical ligand-study contrast,
    with the same five views and the circular fingerprint first. All rows
    must refer to the same two proteins and assay endpoint as the query.
    Assign reference eligibility before calling this routine. In particular,
    do not pass measurements from a held-out paper or held-out compound.

    potency_difference contains pX(left) - pX(right). study contains the
    corresponding publication identifiers. width counts the proteins assayed
    for the corresponding compound in that panel. Empty reference sets and
    panels containing only one example of the receptor pair contribute zero.
    """
    query, reference = np.asarray(query), np.asarray(reference)
    if query.ndim != 2 or query.shape[0] != 5 or not query.shape[1]:
        raise ValueError("expected five packed fingerprint views")
    if reference.ndim != 3 or reference.shape[1:] != query.shape:
        raise ValueError("mismatched reference fingerprint dimensions")
    if query.dtype != np.uint8 or reference.dtype != np.uint8:
        raise TypeError("fingerprints must be packed uint8 arrays")
    if not isinstance(cap, (int, np.integer)) or cap < 1:
        raise ValueError("cap must be a positive integer")
    n = len(reference)
    response = _vector(potency_difference, n, "potency_difference")
    width = _vector(width, n, "width")
    study = np.asarray(study)
    if study.shape != (n,) or np.any(width < 2):
        raise ValueError(
            "each contrast needs a study and a panel of at least two proteins"
        )
    if not n:
        return 0.0

    fp = np.concatenate((reference, query[None]), axis=0)
    sizes = np.unpackbits(fp, axis=2).sum(2)
    first, mean = _views(_similarities(fp, sizes, n)[:-1])
    if n > cap:
        score = 0.47 * first + 0.53 * mean
        keep = np.argpartition(-score, cap - 1)[:cap]
        keep.sort()
        response, width, study = response[keep], width[keep], study[keep]
        first, mean = first[keep], mean[keep]
        fp, sizes = fp[keep], sizes[keep]
        n = cap
    else:
        fp, sizes = fp[:-1], sizes[:-1]
    order = np.unique(study, return_inverse=True)[1].ravel()
    dose = response.clip(-3.0, 3.0)
    average = np.bincount(order, dose) / np.bincount(order)
    residual = dose - average[order]
    if not residual.any():
        return 0.0

    # Chemistry and a random paper intercept form the training covariance.
    # For a new compound from another paper, only chemistry is transferable.
    gram = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        a, b = _views(_similarities(fp, sizes, i))
        gram[i] = 0.22 * a + 0.78 * b + 0.3
    gram += 60.0 * (order[:, None] == order[None, :])
    gram[np.diag_indices(n)] += 0.85 * (width - 1.0) ** 0.20
    coeff = np.linalg.solve(gram, residual)
    return float((0.22 * first + 0.78 * mean + 0.3) @ coeff)


def contrast(endpoint, *, panel, local, site, functional, log_active_ratio):
    """Combine trained left-minus-right readouts for a series comparison.

    endpoint is a scalar or vector containing Ki, Kd or IC50. panel is the
    mixed protein-prior neural panel head. local is study_response(). site
    and functional are the circular-fingerprint plus graph contrast heads
    with binding-site and broader biological priors respectively.
    log_active_ratio is log(P_active(left)) - log(P_active(right))
    from the molecular inhibition head, clipping probabilities at 1e-12.
    Inputs may be broadcast to a common shape.
    """
    endpoint = np.asarray(endpoint)
    if not np.isin(endpoint, ["Ki", "Kd", "IC50"]).all():
        raise ValueError("endpoint must be Ki, Kd or IC50")
    a, b, c, d, e = [
        np.asarray(x) for x in (panel, local, site, functional, log_active_ratio)
    ]
    result = np.where(endpoint == "IC50", 0.5 * (c + d) + 0.25 * e, a + 7.0 * b)
    if not np.isfinite(result).all():
        raise ValueError("contrast contains nonfinite values")
    return result


def relative_selectivity(first, second):
    """Positive means the first molecule favours the left receptor more."""
    return np.asarray(first) - np.asarray(second)
