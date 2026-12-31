"""One-hop, user-disclosed panel corrections for an existing AIGIS score matrix.

Requires NumPy. No files, fitted assets, labels,
callbacks, online services or other project-specific modules are loaded.

All IDs must be canonical identities in a shared namespace. Caller supplies
nonoverlapping compounds, current relationship weights, an eligible target axis,
and a frozen ranking matrix on the log-score scale used by fused / fused_issued.
A score is never a measured concentration or clinical recommendation.
"""

from __future__ import annotations
import numpy as np

_ALLOWED = ("balanced", "sensitive", "moderate", "assayed", "positive", "weak", "independent")


def _id(key, axis):
    if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
        return int(key)
    if isinstance(key, (str, np.str_)) and key and str(key) == str(key).strip():
        return str(key)
    raise ValueError(f"{axis} IDs must be nonempty canonical strings or integers")


def _axis(names, axis):
    if isinstance(names, (str, bytes)):
        raise ValueError(f"{axis} must be a sequence of IDs")
    values = [_id(v, axis) for v in names]
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {axis} ID")
    if len({type(v) for v in values}) > 1:
        raise ValueError(f"mixed types on {axis} axis")
    return {v: j for j, v in enumerate(values)}


def _matrix(a, name):
    x = np.asarray(a)
    if x.dtype.kind not in ("f", "i", "u") or x.ndim != 2:
        raise ValueError(f"{name} must be a real matrix")
    return x.astype(float, copy=False)


def _safe(x):
    if np.isnan(x).any() or np.isposinf(x).any():
        raise ValueError("scores must be finite or minus infinity")


def apply_disclosures(
    base, target_ids, receiver_ids, sender_ids, measured, dice, *, blocked=None, strategy="balanced"
):
    """Return a new float64 array of corrected log scores, preserving every veto.

    base           shape [receivers, targets]. Minus infinity excludes a slot.
    target_ids     unique IDs in score-column order, e.g. UniProt accessions.
    receiver_ids   unique compound parent IDs in score-row order.
    sender_ids     unique disjoint measured compound IDs, in dice-column order.
    measured       iterable of (sender ID, target ID, 'active' or 'weak').
                   Omit unassayed and inconclusive observations. Repeated equal
                   signs count once, contradictory signs cancel that pair.
    dice           shape [receivers, senders] with values in [0,1]. Use the
                   original mean five-fingerprint Dice for linked members and
                   zero for disallowed links. A receiver with no informative
                   edges keeps its independent order.
    blocked        optional Boolean prior-pair exclusion mask, same shape as base.
    strategy       'balanced' = +7/-4, 'sensitive' = +7/-2, 'moderate' = +5/-1.2,
                   'assayed' = +5 coverage only, 'positive' = +5 active only,
                   'weak' = -1.2 weak only, or 'independent' for the baseline.

    The caller is responsible for canonical parent resolution, exposure policy,
    temporal eligibility, assay comparability and honest signed thresholds.
    This does not calculate chemical structures or infer undocumented signs.
    """
    if strategy not in _ALLOWED:
        raise ValueError("unknown strategy")
    target = _axis(target_ids, "target")
    recv = _axis(receiver_ids, "recipient")
    donor = _axis(sender_ids, "sender")
    if set(recv) & set(donor):
        raise ValueError("a compound cannot be both sender and recipient")
    if recv and donor and type(next(iter(recv))) != type(next(iter(donor))):
        raise ValueError("use a single compound ID namespace")
    scores = _matrix(base, "base").copy()
    if not target or scores.shape != (len(recv), len(target)):
        raise ValueError("score axis mismatch")
    _safe(scores)
    if blocked is not None:
        b = np.asarray(blocked)
        if b.dtype.kind != "b" or b.shape != scores.shape:
            raise ValueError("blocked requires a matching Boolean matrix")
        scores[b] = -np.inf
    weight = _matrix(dice, "dice")
    if weight.shape != (len(recv), len(donor)):
        raise ValueError("similarity axis mismatch")
    if not np.isfinite(weight).all() or np.any((weight < 0.0) | (weight > 1.0)):
        raise ValueError("Dice must be in [0,1]")
    flags = {}
    for record in measured:
        if isinstance(record, (str, bytes)):
            raise ValueError("measurements must be triples")
        try:
            key, t, sign = record
        except (ValueError, TypeError) as exc:
            raise ValueError("measurements must be triples") from exc
        key = _id(key, "sender")
        t = _id(t, "target")
        if key not in donor or t not in target:
            raise ValueError("measurement outside supplied axes")
        if not isinstance(sign, str) or sign not in ("active", "weak"):
            raise ValueError("use active or weak, omit unassayed")
        pair = (donor[key], target[t])
        state = 1 if sign == "active" else 2
        flags[pair] = flags.get(pair, 0) | state
    if not flags or strategy == "independent" or not recv:
        return scores
    # Sparse edge votes. Memory is O(R*T + R*S), with no R*S*T broadcast.
    weight = np.clip((weight - 0.30) / 0.55, 0.0, 1.0) ** 3.0
    plus = np.zeros_like(scores)
    minus = np.zeros_like(scores)
    for (src, col), state in sorted(flags.items()):
        if state == 1:
            plus[:, col] += weight[:, src]
        elif state == 2:
            minus[:, col] += weight[:, src]
    if strategy == "assayed":
        scores += 5.0 * np.log1p(6.0 * (plus + minus))
    else:
        a, w = {
            "balanced": (7.0, 4.0),
            "sensitive": (7.0, 2.0),
            "moderate": (5.0, 1.2),
            "positive": (5.0, 0.0),
            "weak": (0.0, 1.2),
        }[strategy]
        scores += a * np.log1p(6.0 * plus) - w * np.log1p(6.0 * minus)
    _safe(scores)
    return scores


def rank_targets(scores, k=10, support=None):
    """Return eligible column positions sorted by score, support then axis order.

    A missing eligible target is represented by -1. Filter negative positions
    before indexing the axis. Support must use only historical active counts.
    """
    a = _matrix(scores, "scores")
    _safe(a)
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
        raise ValueError("k must be a positive integer")
    if support is None:
        support = np.zeros(a.shape[1], float)
    p = np.asarray(support)
    if (
        p.shape != (a.shape[1],)
        or p.dtype.kind not in ("i", "u", "f")
        or not np.isfinite(p).all()
        or np.any(p < 0)
    ):
        raise ValueError("support must align to the target axis and contain finite nonnegative numbers")
    order = np.argsort(-p.astype(float), kind="stable")
    positions = np.full((len(a), k), -1, "i4")
    if order.size:
        ranks = order[np.argsort(-a[:, order], axis=1, kind="stable")[:, :k]]
        valid = np.isfinite(np.take_along_axis(a, ranks, axis=1))
        positions[:, : ranks.shape[1]] = np.where(valid, ranks, -1)
    return positions
