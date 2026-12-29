"""Final held-role community-posterior decision for Joint Prediction.

This module expects an upstream posterior and nominee panel. It cannot
recreate those inputs or a benchmark score from raw molecules by itself.
The caller must provide a single target axis with eligible target IDs,
and exclude each ligand and its aliases from its peer votes.
"""
import numpy as np


def _positions(panel, order):
    seen = order[:, :, None] == panel[:, None, :]
    slot = seen.argmax(2)
    return slot, seen.any(2), ~seen.any(1)


def _check_order(array, n, width, eligible):
    if array.shape != (n, width) or array.dtype.kind not in "iu":
        raise ValueError("invalid target table")
    if not np.isin(array, eligible).all():
        raise ValueError("ineligible target")
    if (np.diff(np.sort(array, axis=1), axis=1) == 0).any():
        raise ValueError("repeated target")


def issue(order, panel, *, active, mass, report, weak, eligible, enabled=None,
          policy="primary_secondary"):
    """Return protected-prefix Joint orders without mutating the inputs.

    order is [queries, 10]. panel is [queries, 28] in original proposal
    order. All four evidence matrices use the same shape and order as
    panel. active is P(recorded active), mass is estimated expected active
    credit divided by the true positive count, report is P(measured),
    weak is P(recorded weak). These probabilities are separate predictions.
    The caller supplies the sorted valid target identifiers as eligible.
    An optional boolean enabled mask excludes complete rows.

    primary_coverage makes up to four proposals against positions 4–10.
    primary_secondary adds a weak-sensitive proposal on positions 6–10.
    The two passes cannot edit the same slot or reincorporate a target
    displaced in the first pass. The enabled status of every sender must
    also have been enforced by the upstream panel builder.
    """
    if policy not in ("primary_coverage", "primary_secondary"):
        raise ValueError("unknown community policy")
    order, panel, eligible = map(np.asarray, (order, panel, eligible))
    if eligible.ndim != 1 or eligible.dtype.kind not in "iu" or len(eligible) < 28:
        raise ValueError("invalid target axis")
    if (eligible < 0).any() or (eligible[1:] <= eligible[:-1]).any():
        raise ValueError("expected unique, ascending target identifiers")
    if order.ndim != 2:
        raise ValueError("expected two-dimensional order")
    n = len(order)
    _check_order(order, n, 10, eligible)
    _check_order(panel, n, 28, eligible)
    if len(panel) and panel.max() > np.iinfo(order.dtype).max:
        raise ValueError("target IDs exceed order dtype")
    if enabled is None:
        enabled = np.ones(n, dtype=bool)
    enabled = np.asarray(enabled)
    if enabled.shape != (n,) or enabled.dtype != bool:
        raise ValueError("invalid recipient mask")
    a, m, r, w = [np.asarray(x, dtype=np.float32) for x in (active, mass, report, weak)]
    for x in (a, m, r, w):
        if x.shape != panel.shape or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError("invalid posterior")

    geometric = np.sqrt((a * m).clip(0.))
    forecast = geometric * .80 + np.clip(r - w, 0., 1.) * .20
    score = forecast + .12 * a - .04 * w
    fraction = a / (a + w).clip(1.e-5)
    polarity = fraction.clip(.005, .995)
    out = order.copy()
    owner = np.arange(n)
    ranks = np.arange(10)[None, :]
    address, known, free = _positions(panel, order)
    may_replace = enabled[:, None] & known & (ranks >= 3)
    prices = np.take_along_axis(score, address, axis=1)
    for _ in range(4):
        bid = np.where(free, score, -np.inf).argmax(1)
        slot = np.where(may_replace, prices, np.inf).argmin(1)
        old = address[owner, slot]
        live = free[owner, bid] & may_replace[owner, slot]
        accept = live & (polarity[owner, bid] > polarity[owner, old])
        accept &= score[owner, bid] - score[owner, old] > .040
        accept &= forecast[owner, bid] - forecast[owner, old] > -.008
        out[owner[accept], slot[accept]] = panel[owner[accept], bid[accept]]
        free[owner, bid] = False
        may_replace[owner[accept], slot[accept]] = False

    if policy == "primary_secondary":
        quality = geometric - .15 * w
        positive = fraction.clip(.02, .98)
        address, known, free = _positions(panel, out)
        may_replace = enabled[:, None] & known & (ranks >= 5)
        prices = np.take_along_axis(quality, address, axis=1)
        bid = np.where(free, quality, -np.inf).argmax(1)
        slot = np.where(may_replace, prices, np.inf).argmin(1)
        old = address[owner, slot]
        # argmin gives 0 even for an entirely ineligible row. It is
        # essential to validate the new target AND the displaced slot.
        accept = free[owner, bid] & may_replace[owner, slot]
        accept &= (order != panel[owner, bid, None]).all(1)
        accept &= out[owner, slot] == order[owner, slot]
        accept &= quality[owner, bid] - quality[owner, old] > .040
        accept &= positive[owner, bid] > positive[owner, old]
        accept &= w[owner, bid] < w[owner, old]
        out[owner[accept], slot[accept]] = panel[owner[accept], bid[accept]]

    if (out[:, :3] != order[:, :3]).any() or (out[~enabled] != order[~enabled]).any():
        raise RuntimeError("protected position changed")
    _check_order(out, n, 10, eligible)
    return out
