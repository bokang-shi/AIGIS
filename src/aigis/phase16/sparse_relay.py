"""Sparse, mixed-catalogue nomination and support-aware ligand transfer.

These development functions operate on caller-supplied scores. They do not
contain trained weights or a catalogue, and they never use a query label.
"""

import numpy as np

from .mixed_catalogue import choose, combine, normalize_expert


def nominate(early, targets, scores, width=64):
    """Preserve the first 16 entries and rank the non-overlapping remainder.

    Supply one list per query. Each target ID in the remainder must occur
    exactly once, sorted by increasing target index. This is the tie rule used
    when constructing the union of molecular and sparse nominations.
    """
    early = np.asarray(early)
    if early.ndim != 2 or early.shape[1] != 16 or width < 16:
        raise ValueError("Supply a 16-target prefix and a sufficient target budget")
    if len(targets) != len(early) or len(scores) != len(early):
        raise ValueError("Missing nomination row")
    out = np.empty((len(early), width), dtype=early.dtype)
    out[:, :16] = early
    for j, (ids, score) in enumerate(zip(targets, scores)):
        ids, score = np.asarray(ids), np.asarray(score)
        if ids.ndim != 1 or score.shape != ids.shape or len(ids) < width - 16:
            raise ValueError("Missing candidate scores")
        if np.any(ids[1:] <= ids[:-1]) or np.any(np.isin(early[j], ids)):
            raise ValueError(
                "Use distinct targets sorted by identifier after the prefix"
            )
        if len(np.unique(early[j])) < 16 or not np.isfinite(score).all():
            raise ValueError("Invalid prefix or non-finite model score")
        positions = np.argsort(-score, kind="stable")[: width - 16]
        out[j, 16:] = ids[positions]
    return out


def protected_shift(change, ligand_count):
    """Discount negative shifts on poorly documented targets only."""
    value = np.asarray(change)
    n = np.asarray(ligand_count, dtype=np.float32)
    if n.shape != value.shape or not np.all(np.isfinite(n)) or np.any(n <= 0):
        raise ValueError(
            "Provide positive training ligand counts aligned to the shifts"
        )
    return value * np.where(value < 0.0, np.sqrt(np.minimum(1.0, n / 70.0)), 1.0)


def order(
    ids,
    count,
    utility,
    ranking,
    specific,
    shared,
    ligand_count,
    *,
    static=None,
    breadth=None,
):
    """Use the learned donor heads to rank and admit at the fixed 25% weight.

    Inputs are raw head scores before any within-query normalisation. Supplying
    the optional static attention receiver and a probability of a broad query
    interpolates those admission scores. Ranking always uses learned attention.
    """
    heads = [count, utility, ranking]
    admission = combine(heads, (0.50, 0.20, 0.30))
    presentation = combine(heads, (0.20, 0.50, 0.30))
    learnt = 0.5 * (normalize_expert(specific) + normalize_expert(shared))
    proposed = learnt
    if static is not None or breadth is not None:
        if static is None or breadth is None:
            raise ValueError("Supply both static scores and predicted query breadth")
        p = np.asarray(breadth, dtype=np.float32)
        if p.shape != (len(ids),) or not np.all((p >= 0.0) & (p <= 1.0)):
            raise ValueError("Provide one predicted probability per molecule")
        proposed = (1.0 - p[:, None]) * normalize_expert(static) + p[:, None] * learnt
    shift = protected_shift(proposed - admission, ligand_count)
    return choose(ids, admission + 0.25 * shift, 0.75 * presentation + 0.25 * learnt)
