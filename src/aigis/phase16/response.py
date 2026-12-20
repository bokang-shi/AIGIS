"""Preference residuals for measured activity and fixed shortlists.

A margin is positive when its left-hand protein is preferred. The supplied
weights are learned on development data. No fit is performed at scoring time.
"""

from __future__ import annotations

import numpy as np

SCOPE_TERMS = (
    "graph",
    "relative",
    "both",
    "historical",
    "self",
    "kinase",
    "baseline",
    "direction",
    "sparse",
    "direct",
)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def scope_features(
    *,
    family,
    embedding,
    sequence,
    nearest,
    matched,
    inhibition,
    primary,
    general,
    kinase,
    kinase_self,
    multimodal,
    alternative,
    opponent,
    local_margin,
    propagated_margin,
):
    """Build ten signed terms from the underlying contrast predictions.

    family, embedding and sequence are pairwise protein similarities in [0,1].
    nearest is the highest five-view chemical similarity to a matched donor.
    matched is the number of historical contrasts on these two proteins.
    inhibition is 1 for IC50 and 0 for Ki/Kd. The remaining inputs must be
    oriented consistently. multimodal is the graph, text and fingerprint
    panel head. alternative is the mean of four direct response heads.
    opponent is the training head that samples opposite preferences.
    local_margin and propagated_margin come from centred panel observations
    before and after propagation across co-assayed proteins.
    """
    values = np.broadcast_arrays(
        *[
            np.asarray(x, np.float32)
            for x in (
                family,
                embedding,
                sequence,
                nearest,
                matched,
                inhibition,
                primary,
                general,
                kinase,
                kinase_self,
                multimodal,
                alternative,
                opponent,
                local_margin,
                propagated_margin,
            )
        ]
    )
    if not all(np.isfinite(x).all() for x in values):
        raise ValueError("nonfinite response inputs")
    (
        family,
        embedding,
        sequence,
        nearest,
        matched,
        inhibition,
        primary,
        general,
        kinase,
        kinase_self,
        multimodal,
        alternative,
        opponent,
        local_margin,
        propagated_margin,
    ) = values
    if any(
        np.any((x < 0.0) | (x > 1.0)) for x in (family, embedding, sequence, nearest)
    ):
        raise ValueError("similarities must be between zero and one")
    if np.any(matched < 0.0) or not np.isin(inhibition, [0, 1]).all():
        raise ValueError("invalid donor counts or endpoint flags")
    rho = 0.46 * family + 0.32 * embedding + 0.22 * (1.0 - np.exp(-3.0 * sequence))
    related = _sigmoid(12.0 * (rho - 0.54))
    close = _sigmoid(25.0 * (nearest - 0.2))
    sparse = 1.0 - _sigmoid(1.4 * (np.log1p(matched) - 1.6))
    return np.stack(
        (
            multimodal * (related * close),
            alternative * (1.0 - related),
            opponent * ((1.0 - close) * sparse),
            4.0 * local_margin * sparse,
            kinase_self - primary,
            kinase - primary,
            (general - primary) * sparse,
            multimodal,
            multimodal * (1.0 - related) * sparse,
            4.0 * propagated_margin * inhibition,
        ),
        axis=-1,
    ).astype(np.float32)


def adjust_preference(primary, features, weights):
    """Add a fitted residual in SCOPE_TERMS order to the primary margin."""
    x = np.asarray(features, np.float32)
    beta = np.asarray(weights, np.float32)
    score = np.asarray(primary, np.float32)
    if x.shape != score.shape + (len(SCOPE_TERMS),) or beta.shape != (
        len(SCOPE_TERMS),
    ):
        raise ValueError("response feature or coefficient shape mismatch")
    result = score + x @ beta
    if not np.isfinite(result).all():
        raise ValueError("nonfinite response score")
    return result


def preserve_order(shortlist, left, right, fallback):
    """Retain the ranked nominees and use the margin only when both are absent.

    This rule returns a signed comparison. Its magnitude must not be used as
    an absolute score across the whole protein catalogue.
    """
    order = np.asarray(shortlist)
    if order.ndim != 2 or not order.shape[1] or order.dtype.kind not in "iu":
        raise ValueError("expected a rectangular table of integer targets")
    a, b = np.asarray(left), np.asarray(right)
    value = np.asarray(fallback)
    if a.shape != (len(order),) or a.shape != b.shape or a.shape != value.shape:
        raise ValueError("expected one pair and margin per row")
    if np.any(a == b) or not np.isfinite(value).all():
        raise ValueError("a pair requires distinct targets and a finite margin")
    if (np.diff(np.sort(order, axis=1), axis=1) == 0).any():
        raise ValueError("the ranked list contains duplicate targets")

    def position(t):
        present = order == t[:, None]
        return np.where(present.any(1), order.shape[1] - present.argmax(1), 0)

    difference = position(a) - position(b)
    return np.where(difference != 0, difference, value)
