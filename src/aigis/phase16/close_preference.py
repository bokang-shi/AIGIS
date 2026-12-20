"""Pairwise preference and a separate deterministic ordering of supplied candidates."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class PreferenceOrder:
    order: np.ndarray
    wins: np.ndarray
    decision: np.ndarray
    ordinary: np.ndarray


def fixed_rule(rule, train_scores, train_features, *, response_fraction=1.0):
    """Return a constant-role control on the fitted gate's evidence scale.

    Supply the same reference scores and covariates used by fit_odds.
    The endpoints are clipped by 1e-9 to avoid infinite log odds.
    """
    if not 0.0 <= response_fraction <= 1.0 or not len(train_scores):
        raise ValueError("Expected a fraction in [0, 1] and reference rows.")
    other = replace(
        rule,
        prior=float(np.clip(response_fraction, 1.0e-9, 1.0 - 1.0e-9)),
        sensitivity=0.0,
        offset=0.0,
        spread=1.0,
    )
    y, _ = other.delta(train_scores, train_features)
    other.offset = float(y.mean())
    other.spread = max(0.12, float(y.std()))
    return other


def compare(anchor_difference, correction_difference, *, margin=0.10, strength=0.12):
    """Return +1, 0 or -1. Positive means the first candidate is preferred.

    Both differences refer to two proposed proteins for the same molecule.
    The anchor and correction use their separately frozen scales. This is a
    comparative score. It is not an interaction probability.
    """
    if margin < 0 or strength < 0 or not np.isfinite([margin, strength]).all():
        raise ValueError("Expected finite nonnegative parameters.")
    a = np.asarray(anchor_difference, float)
    d = np.asarray(correction_difference, float)
    if a.shape != d.shape or not np.isfinite(a).all() or not np.isfinite(d).all():
        raise ValueError("Expected paired finite differences.")
    ordinary = a + strength * d
    return np.sign(np.where((np.abs(a) < margin) & (d != 0), d, ordinary))


def rank_candidates(anchor, correction, *, margin=0.10, strength=0.12):
    """Use wins, then the ordinary score, then stable input order.

    This function ranks the list passed by the caller. The list is part of
    the prediction protocol. It does not estimate an independent pair score
    and does not obtain candidate identities from an experimental panel.
    """
    a = np.asarray(anchor, float)
    d = np.asarray(correction, float)
    if a.ndim != 1 or a.shape != d.shape or not len(a):
        raise ValueError("Supply a one-dimensional vector for each score.")
    sign = compare(
        a[:, None] - a[None, :],
        d[:, None] - d[None, :],
        margin=margin,
        strength=strength,
    )
    wins = 0.5 * (sign.sum(axis=1) + len(a) - 1)
    ordinary = a + strength * d
    order = np.lexsort((np.arange(len(a)), -ordinary, -wins))
    return PreferenceOrder(order, wins, sign, ordinary)
