"""Conditional dose transfer from measured reference ligands.

The reference likelihood is decomposed into an exposure indicator, signed
treatment of five concentration thresholds, and direction within a panel.
An unmeasured or weakly bounded threshold contributes to neither side of
the corresponding conditional model.
"""

from __future__ import annotations

import numpy as np

from .dose_profile import collapse
from .whole_dose import AllDoses, packed


def donor_tags(events, donors):
    rows, values = collapse(events)
    roles = ("donor", "doc", "kind", "endpoint", "target")
    same = np.ones(len(events["doc"]), dtype=bool)
    same[0] = False
    for k in roles:
        same[1:] &= events[k][1:] == events[k][:-1]
    heads = np.flatnonzero(~same)
    lo = np.minimum.reduceat(events["activity"], heads)
    hi = np.maximum.reduceat(events["activity"], heads)
    ok = np.logical_and.reduceat(events["bound"] == 0, heads) & (
        hi - lo <= np.log10(2.0) + 1e-12
    )
    mean = np.add.reduceat(events["activity"], heads) / np.diff(np.r_[heads, len(same)])
    joint = np.ones(len(rows["donor"]), bool)
    joint[0] = False
    for k in roles[:-1]:
        joint[1:] &= rows[k][1:] == rows[k][:-1]
    start = np.flatnonzero(~joint)
    group = np.cumsum(~joint) - 1
    best = np.minimum.reduceat(np.where(ok, mean, np.inf), start)[group]
    worst = np.maximum.reduceat(np.where(ok, mean, -np.inf), start)[group]
    won = ok & (worst - mean >= 1.0 - 1.0e-12)
    lost = ok & (mean - best >= 1.0 - 1.0e-12)
    signed = np.column_stack([values[:, 5:], won & ~lost, lost & ~won])
    ix = np.argsort(donors)
    donor = ix[np.searchsorted(donors[ix], rows["donor"])]
    if not np.array_equal(donors[donor], rows["donor"]):
        raise ValueError("Reference identity mismatch")
    target = rows["target"]
    order = np.lexsort((donor, target))
    key = target[order].astype("i8") * len(donors) + donor[order]
    changes = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    first = order[changes]
    obs = np.maximum.reduceat(signed[order], changes, axis=0).reshape(-1, 6, 2).astype("u2")
    obs[obs.sum(axis=2) > 1] = 0
    keep = np.column_stack([np.ones(len(obs), "u2"), obs.reshape(len(obs), -1)])
    return target[first], donor[first], keep


class DoseLaw(AllDoses):
    def __init__(self, path, events, n_targets, reference, donors):
        super().__init__(path, events, n_targets, reference, donors)
        targets, sources, keep = donor_tags(events, donors)
        if not np.array_equal(sources, self.donors) or not np.array_equal(
            targets, np.repeat(np.arange(n_targets), np.diff(self.offset))
        ):
            raise ArithmeticError("Inconsistent donor keys")
        self.n_components = keep.shape[1]
        self.tags = (keep << np.arange(self.n_components, dtype="u2")).sum(axis=1, dtype="u2")
        self.totals = np.stack(
            [np.bincount(targets, x, minlength=n_targets) for x in keep.T], axis=1
        )

    def __call__(self, query, rows, targets, *, threads=1):
        x = packed(query)
        if not (rows.ndim == 1 and rows.shape == targets.shape and len(rows)):
            raise ValueError("Expected non-empty coordinate arrays")
        if rows.dtype.kind not in "iu" or targets.dtype.kind not in "iu":
            raise ValueError("Integer indices required")
        if (
            rows.min() < 0
            or rows.max() >= len(x)
            or targets.min() < 0
            or targets.max() >= self.n_targets
        ):
            raise ValueError("Invalid coordinate")
        sort = np.argsort(targets, kind="stable")
        src = np.ascontiguousarray(rows[sort], dtype="i4")
        dest = np.ascontiguousarray(targets[sort], dtype="i4")
        result = np.empty((len(src), 6, self.n_components, 3), "f")
        code = self.call(
            len(src),
            self.n_components,
            threads,
            *(
                x.ctypes.data
                for x in (
                    self.reference,
                    self.length,
                    self.offset,
                    self.donors,
                    self.tags,
                    x,
                    src,
                    dest,
                    result,
                )
            ),
        )
        if code != 0 or not np.isfinite(result).all():
            raise ArithmeticError("Invalid dose profile")
        return result[np.argsort(sort)]


def terms(profiles, totals, targets):
    """Return target priors, exposure, calibrated odds, confidence and raw masses."""
    if profiles.shape != (len(targets), 6, 13, 3) or totals.shape[1] != 13:
        raise ValueError("Expected 13 channels")
    count = totals[:, 1:].reshape(len(totals), 6, 2)
    overall = (count.sum(0) + 1.0) / (count.sum((0, 2))[:, None] + 2.0)
    priors = (count + 8.0 * overall[None]) / (count.sum(-1, keepdims=True) + 8.0)
    logit = np.log(priors[targets, :, :, None])
    base = logit[:, :, 0, 0] - logit[:, :, 1, 0]
    prob = priors[targets, None, :, :, None]
    scale = np.array([0.60**8, 0.60**24])
    occ = profiles[:, :, 0].astype("d")
    occ[:, :, 1:] = np.log1p(occ[:, :, 1:] / scale)
    evidence = profiles[:, :, 1:].reshape(len(targets), 6, 6, 2, 3).astype("d")
    mass = evidence[:, :, :, :, 1:]
    # An individual analogue at Dice .6 has one unit of prior weight.
    posterior = np.log(mass + prob * scale)
    increment = posterior[:, :, :, 0, :] - posterior[:, :, :, 1, :] - base[:, None, :, None]
    peak = evidence[:, :, :, 0, 0] - evidence[:, :, :, 1, 0]
    depth = np.log1p(mass / scale)
    direction = depth[:, :, :, 0] - depth[:, :, :, 1]
    eligibility = np.log1p(mass.sum(axis=3) / scale)
    return {
        "base": base,
        "exposure": occ,
        "peak": peak,
        "increment": increment,
        "direction": direction,
        "eligibility": eligibility,
        "raw": evidence,
    }


def dose_features(profiles, totals, targets):
    v = terms(profiles, totals, targets)
    n = len(targets)
    result = {}
    for style, channels in [("mean", slice(-1, None)), ("views", slice(None))]:
        for key, slots in [
            ("surface", slice(0, 5)),
            ("within", slice(5, 6)),
            ("joint", slice(0, 6)),
        ]:
            blocks = [v["base"][:, slots]]
            for k in ("peak", "increment"):
                blocks.append(v[k][:, channels, slots].reshape(n, -1))
            z = np.column_stack(blocks)
            result[style + "_" + key] = z
            if key == "within":
                continue
            result[style + "_" + key + "_volume"] = np.column_stack(
                [
                    z,
                    v["exposure"][:, channels].reshape(n, -1),
                    v["direction"][:, channels, slots].reshape(n, -1),
                ]
            )
    return result
