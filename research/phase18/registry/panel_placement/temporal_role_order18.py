"""Optional historical interleaving of ten nominated human receptors, NumPy only.

apply(raw_forecast, orders, known, compatible, rule="pair") needs only the
existing per-query service output and incoming orders. It never changes
membership or either within-role sequence. The caller enforces historical
identity, source and molecular eligibility and supplies aligned rows.
"""
import numpy as np

RULES = ("pair", "initial", "strict", "full", "committee", "shape", "challenge", "evidence", "disagreement")
SIMPLE = ("pair", "initial", "strict")


def _check(value, message):
    if not value:
        raise ValueError("Temporal role ordering " + message)


def _list(x, n):
    x = np.asarray(x)
    _check(x.shape == (n, 10) and x.dtype.kind in "iu" and x.min() >= 0 and x.max() < 20429,
           "requires n by ten expanded-axis integer addresses")
    _check(np.all(np.diff(np.sort(x.astype(np.int32), axis=1), axis=1) > 0), "duplicate identity")
    return x


def _move(order, role, action):
    favored = np.where(action[:, None] > 0, role, ~role)
    chosen = favored & (favored.cumsum(1) <= np.abs(action[:, None]))
    return np.take_along_axis(order, np.argsort(~chosen, axis=1, kind="stable"), axis=1)


def apply(forecast, orders, known, compatible, refine=None, *, rule="pair", reference=None, eligible=None):
    """Return a new dictionary of [n,10] orders. No model, file or cohort inputs.

    The first supported identity is read from each incoming order. For lists
    changed by other interventions, optionally pass refine [n,10] to retain
    the original direct lead. Rules beyond pair, initial and strict require
    reference=(original_protected, original_early) in that order. eligible
    may restrict rows further and never overrides temporal identity checks.
    """
    known, compatible = np.asarray(known), np.asarray(compatible)
    _check(known.dtype == compatible.dtype == bool and known.shape == compatible.shape == (20429,),
           "invalid role arrays")
    _check(known.sum() == 1593 and compatible.sum() == 1353 and not np.any(compatible & ~known),
           "incompatible historical axis")
    _check(hasattr(orders, "items") and len(orders) and rule in RULES, "unknown rule or missing orders")
    safe, matches = np.asarray(forecast["safe"]), np.asarray(forecast["matches"])
    n = len(safe)
    _check(n > 0 and safe.shape == (n,) and matches.shape == (n, 3) and safe.dtype == matches.dtype == bool
           and np.array_equal(safe, ~matches.any(1)), "invalid temporal chemistry guard")
    if eligible is not None:
        extra = np.asarray(eligible)
        _check(extra.shape == (n,) and extra.dtype == bool, "expected boolean eligibility")
        safe = safe & extra
    side = np.asarray(forecast["supplement"])
    _check(side.shape == (n, 10) and side.dtype.kind == "i" and side.min() >= -1 and side.max() < 20429,
           "invalid projected nominations")
    _check(compatible[side[side >= 0]].all(), "unsupported historical nomination")
    p = np.asarray(forecast["priority"], dtype=np.float64)
    y = np.asarray(forecast["response"], dtype=np.float64)
    _check(p.shape == y.shape == (n, 10) and np.isfinite(p).all() and np.isfinite(y).all()
           and np.all(np.diff(p, axis=1) <= 0), "invalid or unsorted scores")
    response, gap, strength = y[:, 0], p[:, 0] - p[:, 1], p[:, 0]
    if refine is not None:
        refine = _list(refine, n)
        _check(known[refine].all(), "expected the original supported body")
    if rule not in SIMPLE:
        _check(reference is not None and len(reference) == 2, "expected original protected and early orders")
        a, b = (known[_list(v, n)] for v in reference)
        complete = a.all(1)
        few = np.maximum(a.sum(1), b.sum(1)) <= 4
        agree = a[:, 0] & b[:, 0]
        split = a[:, 0] != b[:, 0]
    output = {}
    for name, value in orders.items():
        x = _list(value, n)
        role = known[x]
        lead = x[np.arange(n), role.argmax(1)] if refine is None else refine[:, 0]
        use = safe & compatible[lead] & role.any(1) & ~role.all(1)
        hit = side == lead[:, None]
        exact = hit[:, 0]
        yes = exact & (gap >= np.log(2)) & (response >= 0)
        no = ((~hit[:, :3].any(1)) & (strength < -np.log(100))) | ((response < 0) & (strength < -np.log(20)))
        strong = exact & (gap >= np.log(3)) & (strength >= -np.log(20)) & (response >= np.log(2))
        weak = (response <= 0) | (~exact & (strength < -np.log(20)))
        if rule in ("pair", "initial"):
            positive, negative = yes, no
        elif rule == "strict":
            positive, negative = strong, weak
        elif rule == "full":
            positive, negative = (complete & yes) | strong, few & weak
        elif rule in ("committee", "shape"):
            positive, negative = strong | (agree & yes), few & weak
        elif rule == "challenge":
            positive, negative = strong | yes, few & weak
        elif rule == "evidence":
            positive = strong & (strength >= -np.log(10)) & (gap >= np.log(10))
            negative = few & weak
        else:
            positive, negative = split & yes, split & weak
        up = 2 if rule in ("pair", "full") else 1
        down = -2 if rule in ("pair", "full", "shape") else -1
        action = np.where(use, np.where(positive, up, np.where(negative, down, 0)), 0)
        output[name] = _move(x, role, action)
    return output

