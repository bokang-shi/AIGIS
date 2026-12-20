"""Fuse full historical witness decisions with the cross-fitted molecular readout.

Supply out-of-fold witness values during model development. At prediction time
the history can use its complete training set, on the exact same 46 nominees.
"""

import numpy as np
from scipy.special import expit, log_expit

from .calibration import blend, recipe
from .studies import advance


def anchor_votes(slate, article, model, donor, study, witness):
    """Accept ligand evidence separately for admission and priority.

    The gate is larger with direct support near the query or with a
    concentrated recognition profile. A new molecular nomination can
    enter without a score from the historical model.
    """
    ids = slate.ids
    n, width = ids.shape
    article = np.asarray(article)
    if (
        width < 46
        or witness.shape != (n, 46, 2)
        or article.shape != (n,)
        or not np.isfinite(witness).all()
        or not np.isfinite(article).all()
        or np.any((article < 0) | (article > 1))
    ):
        raise ValueError(
            "Expected 46 historical pairs of scores and one source estimate"
        )
    if (
        len(donor) != 2
        or len(study) != 2
        or any(
            z.shape != ids.shape or not np.isfinite(z).all() for z in [*donor, *study]
        )
    ):
        raise ValueError("Align donor and study evidence with the current nominees")
    valid = slate.valid
    ok = valid & (np.arange(width) < 46)
    if np.any(ok.sum(axis=1) < 10):
        raise ValueError("Too few original nominees")
    e0, p0 = np.pad(
        witness, ((0, 0), (0, width - 46), (0, 0)), constant_values=-1.0e4
    ).transpose(2, 0, 1)

    def centre(x):
        offset = np.sort(-np.where(valid, x, -1.0e6), axis=1)[:, 9:10]
        return (x + offset).clip(-9.0, 12.0)

    f = slate.field
    sim = np.maximum(f("simG"), f("simW"))
    proximity = expit(31.0 * (f("nearest") - 0.51))
    seen = expit(16.0 * (sim - 0.455))
    condensed = expit(9.0 * (f("mol_condensed") - 0.13))
    yes = 1.0 - np.exp(-f("distant_pos"))
    no = 1.0 - np.exp(-f("distant_neg"))
    local = proximity * (0.5 + 0.5 * (1.0 - (1.0 - yes) * (1.0 - no)))
    gate = 0.74 * local + 0.26 * seen * (0.48 + 0.52 * condensed)
    a, b = blend(slate, model, *recipe("independent"))
    art = article[:, None]
    x, y = donor
    count = np.log1p(2.0 * np.maximum(0.0, f("count_pos")))
    weak = np.log1p(1.7 * np.maximum(0.0, f("distant_neg")))
    add = 0.34 * (x - 0.23 * y) + 0.075 * count + 0.06 * art * count
    boost = (
        0.29 * x
        + 0.1 * y
        - 0.073 * weak
        - 0.065 * count
        + art * (0.11 * weak - 0.08 * count)
    )
    risk = 0.025 * gate * (log_expit(model["conditional"].clip(-5.0, 6.0)) + 0.31326)
    entry, order = centre(e0), centre(p0)
    first = entry + 0.5 * gate * (centre(a) - entry).clip(-2.3, 3.0) + risk + 0.68 * add
    second = (
        order
        + 0.16 * gate * (centre(b) - order).clip(-2.3, 3.0)
        + 0.24 * risk
        + 0.68 * boost
    )
    first = np.where(ok, first, centre(a) - 2.05)
    second = np.where(ok, second, centre(b) - 1.8)
    second += advance(*study, sim[:, 0], e0, p0, ok, weight=0.68)
    return first, second


def live_witness(batch, slate, model):
    """Supply the old fitted scorer with explicit pre-pair nominees for a new ligand."""
    from aigis.phase16.historical import witness_block

    if np.any(batch.fold >= 0):
        raise ValueError("Supply cross-fitted scores for a historical evaluation")
    ids, scores, _ = witness_block(batch, model, forced_ids=slate.ids[:, :46])
    if not np.array_equal(ids, slate.ids[:, :46]):
        raise ValueError("Wrong target order for historical scores")
    return scores
