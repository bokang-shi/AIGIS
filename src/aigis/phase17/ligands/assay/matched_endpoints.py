"""Build direct within-study comparisons without using query scores.

Input parent, target and study identifiers are integers. The endpoint and
assay-kind columns distinguish affinity from inhibition and other outcomes.
Relations occupy the order "=", "<", "<=", ">", ">=". Units are nM.
"""

from __future__ import annotations

import numpy as np


def classes(nm, relation):
    values = np.asarray(nm)
    sign = np.asarray(relation)
    if values.shape != sign.shape or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Use finite positive concentrations and matching bounds")
    if np.any((sign < 0) | (sign > 4)) or sign.dtype.kind not in "iu":
        raise ValueError("Invalid relation code")
    active = (values <= 1000) & (sign <= 2)
    weak = (values >= 10000) & ((sign == 0) | (sign >= 3))
    return active.astype("i1") - weak.astype("i1")


def measured(events, *, same_document=True):
    """Collapse repeats only if every concentration supports the same class."""
    keys = ("parent", "kind", "endpoint") + (("doc",) if same_document else ()) + ("target",)
    values = classes(events["nM"], events["relation"])
    order = np.lexsort(tuple(events[k] for k in keys[::-1]))
    if not len(order):
        return events[:0].copy(), values.copy()
    changes = np.zeros(len(order), bool)
    changes[0] = True
    for k in keys:
        changes[1:] |= np.diff(events[k][order]) != 0
    begin = np.flatnonzero(changes)
    lower = np.minimum.reduceat(values[order], begin)
    upper = np.maximum.reduceat(values[order], begin)
    keep = (lower == upper) & (lower != 0)
    return events[order[begin[keep]]], lower[keep]


def pairs(events, *, same_document=True):
    """Return records whose active and weak members share the same context."""
    x, grade = measured(events, same_document=same_document)
    keys = ("parent", "kind", "endpoint") + (("doc",) if same_document else ())
    dtype = [(k, "i4") for k in (*keys, "active", "weak")]
    if not len(x):
        return np.zeros(0, dtype=dtype)
    boundaries = np.zeros(len(x), bool)
    boundaries[0] = True
    for k in keys:
        boundaries[1:] |= np.diff(x[k]) != 0
    start = np.flatnonzero(boundaries)
    keep = (np.minimum.reduceat(grade, start) == -1) & (np.maximum.reduceat(grade, start) == 1)
    left = []
    right = []
    for a, b in zip(start[keep], np.r_[start[1:], len(x)][keep], strict=True):
        i, j = np.flatnonzero(grade[a:b] == 1) + a, np.flatnonzero(grade[a:b] == -1) + a
        left.append(np.repeat(i, len(j)))
        right.append(np.tile(j, len(i)))
    if not left:
        return np.empty(0, dtype=dtype)
    i = np.concatenate(left)
    j = np.concatenate(right)
    out = np.empty(len(i), dtype=dtype)
    for k in keys:
        if not np.array_equal(x[k][i], x[k][j]):
            raise ArithmeticError("Mismatched comparisons")
        out[k] = x[k][i]
    out["active"] = x["target"][i]
    out["weak"] = x["target"][j]
    return out


def matches(queries, targets, record):
    """Map eligible comparisons. Drop a pair if either target is unavailable."""

    def locate(axis, key):
        order = np.argsort(axis, kind="stable")
        j = np.searchsorted(axis[order], key)
        found = order[j.clip(max=len(axis) - 1)]
        return np.where(axis[found] == key, found, -1)

    kept = queries[queries >= 0]
    if len(np.unique(kept)) != len(kept):
        raise ValueError("Duplicate query parents")
    if len(targets) != len(np.unique(targets)):
        raise ValueError("Duplicate targets")
    a = locate(np.asarray(targets), record["active"])
    w = locate(np.asarray(targets), record["weak"])
    row = locate(np.asarray(queries), record["parent"])
    eligible = (row >= 0) & (a >= 0) & (w >= 0)
    return row[eligible], a[eligible], w[eligible], record[eligible]


def outcomes(top, row, active, weak):
    """Concordance under a fixed budget. Both absent is a tie."""
    k = top.shape[1]
    if len(row) != len(active) or len(active) != len(weak):
        raise ValueError("Mismatched comparisons")
    order = top[row]

    def rank(target):
        hit = order == target[:, None]
        return np.where(hit.any(1), hit.argmax(1), k)

    ia = rank(active)
    iw = rank(weak)
    return np.stack(
        [
            (ia < iw) + 0.5 * (ia == iw),
            ia < k,
            iw < k,
            (ia < k) & (iw < k),
            (ia < k) | (iw < k),
        ],
        1,
    )
