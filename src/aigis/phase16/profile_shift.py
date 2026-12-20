"""Correct an inferred profile for a known change in the rate of large lists.

The event is that at least h of the k candidate targets are labelled.
Reweight the entire state mixture by r on that event and by one elsewhere.
No query memberships are supplied at prediction time.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit, softmax

from .mixed_catalogue import normalize_expert
from .profile_route import route


def rate_ratio(fit_broad, destination_broad):
    """Prior odds ratio from reference registries, never the hidden queries."""
    p = np.asarray(fit_broad, dtype="d")
    q = np.asarray(destination_broad, dtype="d")
    if not np.all((p > 0) & (p < 1) & (q > 0) & (q < 1)):
        raise ValueError("Base rates must lie strictly between 0 and 1")
    return q * (1 - p) / (p * (1 - q))


def broad_tilt(mass, event, conditional, ratio):
    """Return corrected marginal, event probability and conditional gate."""
    p = np.asarray(mass, dtype="d")
    b = np.asarray(event, dtype="d")
    r = np.broadcast_to(np.asarray(ratio, dtype="d"), b.shape)
    g = np.asarray(conditional, dtype="d")
    if not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Expected a finite positive odds ratio")
    if p.ndim != 2 or b.shape != p.shape[:1] or g.shape != p.shape:
        raise ValueError("Expected query probabilities and candidate marginals")
    den = 1.0 - b + r * b
    numer = 1.0 - g + r[:, None] * g
    m = p * numer / den[:, None]
    if np.any(m > 1.0 + 1.0e-7) or np.any(m < 0):
        raise ValueError("Incoherent event and marginal probabilities")
    return np.minimum(m, 1.0), r * b / den, r[:, None] * g / numer


def direct_offers(slate, prior, counts, vote, gate):
    """Use the same protected positions and residual scale as rank_profiles."""
    ids = slate.ids
    mix = 0.25 * (1.0 + gate)
    admission = (1.0 - mix) * slate.admission + mix * vote
    show = (1.0 - mix) * slate.display + mix * vote
    scarcity = np.sqrt(np.minimum(1.0, counts[ids].astype("f") / 70.0))
    admission = np.where(
        admission < slate.admission,
        slate.admission + scarcity * (admission - slate.admission),
        admission,
    )
    mandatory = (ids[:, :, None] == prior[:, None, :]).any(-1) & (counts[ids] <= 70)
    ix = np.argsort(np.where(mandatory, -np.inf, -admission), 1, kind="stable")[:, :10]
    row = np.arange(len(ids))[:, None]
    return ids[row, ix[row, np.argsort(-show[row, ix], 1, kind="stable")]]


def score_options(slate, prior, counts, states, logw, aux, ratio):
    """Cross-catalogue correction of a conditional and an independent receiver.

    aux is the auxiliary network's unshifted marginal probability.
    Only the fitted joint network identifies conditional profile sizes.
    Keep the other network fixed, then compare against shifting both using
    the joint network's exact posterior log-odds change for each candidate.
    """
    b, t, p = route(expit(states.astype("d")), softmax(logw.astype("d"), axis=1), 5)
    m, _, gate = broad_tilt(p, b, t, ratio)
    logits = lambda v: logit(np.clip(v, 1.0e-7, 1.0 - 1.0e-7))
    x = logits(p)
    y = logits(m)
    a = logits(aux)

    def score(z):
        return normalize_expert(z)

    primary = 0.5 * (score(x) + score(a))
    shifted = 0.5 * (score(y) + score(a))
    both = 0.5 * (score(y) + score(a + y - x))

    def run(vote, alpha):
        return direct_offers(slate, prior, counts, vote, alpha)

    return {
        "raw": run(primary, t),
        "gate": run(primary, gate),
        "shift": run(shifted, gate),
        "both": run(both, gate),
    }, (b, t, p, m, gate)
