"""Candidate-specific evidence weighting and conditional response correction."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, log_expit, log_softmax


def score(features, columns, predictions, coefficients):
    """Score each nomination using molecular evidence, reference coverage and measured activity.

    All input arrays have a molecule and a candidate dimension. No measured panel,
    query target or study identifier is available at prediction time.
    """

    def field(name):
        return features[:, :, columns.index(name)]

    def relative(values):
        return values - values.max(axis=1, keepdims=True)

    available = field("available") > 0.5
    support = np.log1p(field("support"))
    # The reliability of broad evidence varies with the query and candidate.
    closest = np.maximum.reduce([field(name) for name in ("B_distance", "C_distance", "P23_distance")])
    extra = closest - field("W_distance")
    near = np.maximum(field("P23_distance") - field("W_distance"), extra - 0.07)
    contrast = np.clip(field("wide_contrast") - field("profile"), -0.6, 0.6)
    weight = available * expit(
        0.55 + 0.65 * (support - 4.6).clip(-4.0, 2.0) - 4.0 * near + 1.5 * contrast
    )

    # Each arm has its own score scale. Convert both to a distribution over the
    # same shortlist before mixing them in log space.
    broad = relative(
        0.5 * predictions["time_rank"] + 0.5 * predictions["time_response"]
        + np.where(available, 0.0, -18.0).astype(np.float32)
    )
    general = relative(predictions["teacher_general"])
    specialist = relative(0.56 * predictions["weak"] + 0.44 * predictions["lambda"])
    combined = np.logaddexp(
        log_softmax(broad, axis=1) + np.log(weight.clip(1e-8)),
        log_softmax(specialist, axis=1) + np.log((1.0 - weight).clip(1e-8)),
    )

    # Strong retrieval evidence limits the conditional penalty. A separate
    # contribution rewards General support for poorly covered proteins.
    protected = expit(0.83 * (np.maximum(general, broad) + 1.5))
    conditional = log_expit(predictions["condition"]) * (1.0 - protected)
    preference = log_expit(0.7 * predictions["condition"] + 0.6 * predictions["within"])
    scarce = expit((3.34 - support) * 1.25) * expit(0.7 * (general + 3.5))
    terms = dict(
        general=general,
        specialist=specialist,
        domain=combined,
        adjustment=conditional,
        pair=preference,
        rescue=scarce,
        evidence=contrast,
    )
    if set(terms) != set(coefficients):
        raise ValueError("Unexpected Fusion score configuration.")
    result = np.zeros_like(general)
    for name, value in terms.items():
        result += np.float32(coefficients[name]) * value
    if not np.isfinite(result).all():
        raise ValueError("Non-finite Fusion score.")
    return result, weight
