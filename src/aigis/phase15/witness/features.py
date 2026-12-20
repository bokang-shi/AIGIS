"""Construct the 32 core and up to 14 extra candidates and their evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from .history import TARGETS, rank_evidence


@dataclass
class Panel:
    ids: np.ndarray
    fields: dict
    base_names: tuple
    query_known: csr_matrix
    neighbors: tuple
    allowed: tuple

    @property
    def valid(self):
        return self.ids >= 0

    def matrix(self, names):
        return np.stack(
            [self.fields[k].astype(np.float32, copy=False) for k in names], axis=-1
        )


def window(bank, valid, n, values):
    a = csr_matrix(
        (
            (values * valid).astype(np.float32).ravel(),
            bank.ids.ravel(),
            np.arange(len(values) + 1) * bank.ids.shape[1],
        ),
        shape=(len(values), n),
    )
    a.eliminate_zeros()
    return a


def extract(matrix, ids):
    q = np.repeat(np.arange(len(ids)), ids.shape[1])
    return matrix[q, ids.ravel()].A1.reshape(ids.shape)


def top14(mass):
    """Resolve equal-mass extra nominations using the training NumPy build."""
    top = np.argpartition(-mass, 14, axis=1)[:, :14]
    order = np.argsort(-np.take_along_axis(mass, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1).astype(np.int32)


def _supply(batch, history, soft, supply=None):
    candidate = batch.core
    mass = (soft @ history.pos).toarray()
    mass[np.arange(len(batch))[:, None], candidate] = 0.0
    mass[:, ~history.eligible] = 0.0
    top = np.asarray((top14 if supply is None else supply)(mass))
    if (
        top.shape != (len(batch), 14)
        or top.dtype.kind not in "iu"
        or np.any((top < 0) | (top >= TARGETS))
        or np.any(np.diff(np.sort(top, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected fourteen unique donor-mass indices for each query")
    votes = np.take_along_axis(mass, top, axis=1)
    if supply is not None and not np.array_equal(
        votes, -np.sort(np.partition(-mass, 14, axis=1)[:, :14], axis=1)
    ):
        raise ValueError("Extra nominations disagree with the top positive masses")
    extra = np.where(votes > 0.0, top, -1)
    return np.column_stack((candidate, extra)).astype(np.int16)


def _evidence(history, target, frequencies):
    fields = {}
    for key, matrix in frequencies.items():
        for label in ("pos", "neg", "surprise", "error", "bc", "gc", "known"):
            if key == "count" and label in {"error", "bc", "gc"}:
                continue
            if key == "morgan" and label not in {"pos", "neg", "surprise"}:
                continue
            values = matrix @ getattr(history, label)
            fields[key + "_" + label] = np.log1p(extract(values, target))
        fields[key + "_margin"] = fields[key + "_pos"] - fields[key + "_neg"]
        fields[key + "_total"] = np.broadcast_to(
            np.log1p(matrix.sum(1).A1[:, None]), target.shape
        )
    for k in ("distant", "local"):
        fields[k + "_unusual"] = fields[k + "_pos"] - fields[k + "_known"]
        fields[k + "_unexpected"] = fields[k + "_surprise"] - fields[k + "_error"]
        fields[k + "_overdue"] = (
            fields[k + "_pos"] - 0.65 * fields[k + "_bc"] - 0.35 * fields[k + "_gc"]
        )
        fields[k + "_share"] = fields[k + "_pos"] - fields[k + "_total"]
    return fields


def candidates(
    batch,
    history,
    neighbors,
    *,
    excluded_fold=-1,
    forced_ids=None,
    supply=None,
    extra=None,
):
    """A training fold also excludes its held-out donor rows from every training feature."""
    allowed = tuple(history.fold[b.ids] != excluded_fold for b in neighbors)
    bank = neighbors[0]
    x = np.where(allowed[0], bank.value, -1.0)
    weights = dict(
        count=allowed[0].astype(np.float32),
        distant=np.exp((x - 0.50) * 12),
        local=np.exp((x - 0.50) * 29),
        morgan=np.exp((bank.morgan - 0.42) * 17),
    )
    freq = {k: window(bank, allowed[0], len(history), v) for k, v in weights.items()}
    target = (
        _supply(batch, history, freq["distant"], supply)
        if forced_ids is None
        else forced_ids
    )
    if target.shape != (len(batch), 46) or not np.array_equal(
        target[:, :32], batch.core
    ):
        raise ValueError("Invalid nominee coordinates")
    if extra is not None:
        # Expand before computing any candidate-dependent evidence. The original
        # witness policy continues to receive 46 columns when extra is absent.
        extra = np.asarray(extra)
        if (
            extra.ndim != 2
            or len(extra) != len(target)
            or extra.dtype.kind not in "iu"
            or np.any(extra < -1)
            or np.any(extra >= TARGETS)
        ):
            raise ValueError("Invalid supplementary candidates")
        if not history.eligible[extra[extra >= 0]].all():
            raise ValueError("Extra proteins must be eligible")
        target = np.column_stack((target, extra.astype(np.int16)))
        sorted_ids = np.sort(target, axis=1)
        if ((np.diff(sorted_ids, axis=1) == 0) & (sorted_ids[:, 1:] >= 0)).any():
            raise ValueError("Duplicate supplementary candidate")
    loc = np.full((len(batch), TARGETS), -1, np.int32)
    loc[batch.q, batch.t] = np.arange(len(batch.t), dtype=np.int32)
    loc = np.take_along_axis(loc, target, axis=1)
    genuine = (loc >= 0) & (target >= 0)
    f = _evidence(history, target, freq)
    broad = rank_evidence(batch.broad)
    general = rank_evidence(batch.general)
    f["supported"] = f["count_pos"] > 0.0
    f["nearest"] = np.broadcast_to(x.max(1)[:, None], target.shape)
    f["simW"] = np.broadcast_to(batch.distance["distW"][:, None], target.shape)
    sim = np.maximum.reduce([batch.distance["dist" + k] for k in ("C", "P23", "B")])
    f["simG"] = np.broadcast_to(sim[:, None], target.shape)
    f["broad"] = extract(broad, target)
    f["general"] = extract(general, target)
    f["weak_control"] = f["distant_neg"] ** 0.50
    f["new"] = ~genuine
    f["support"] = np.log1p(history.support[target])
    f["extra"] = np.broadcast_to(np.arange(target.shape[1]) >= 32, target.shape)
    for k, u in batch.raw.items():
        fill = np.median(u[batch.chosen], 1)[:, None] - 2.0
        if k in ("leaderpos", "priorpos"):
            fill = 82.0
        if k in ("bio", "guard", "source"):
            fill = 0.0
        f[k] = np.where(genuine, u[loc], fill)
    for key in ("leader", "front", "prior", "initial", "first", "sort"):
        f[key + "_gap"] = f[key] - np.sort(f[key][:, :32], 1)[:, -10, None]
        f[key + "_strong"] = f[key] - np.max(f[key][:, :32], 1, keepdims=True)
    f["anchor"] = np.where(
        genuine, 0.71 * f["leader"] + 0.29 * f["prior"], f["leader"] - 1.0
    )
    f["order"] = np.where(
        genuine, 0.71 * f["front"] + 0.29 * f["initial"], f["front"] - 1.0
    )
    f["surprising"] = (
        f["distant_pos"]
        - 0.5 * f["distant_known"]
        + 0.20 * f["local_surprise"]
        - 0.21 * f["distant_neg"]
    )
    f["plain"] = f["distant_pos"]
    f["account"] = (
        f["distant_margin"] + 0.35 * f["local_margin"] - 0.40 * f["distant_known"]
    )
    known = ((broad + general) > 0).astype(np.float32)
    return Panel(target, f, tuple(f), known, neighbors, allowed)


def _multiplicity(group):
    """Count members of each publication or scaffold among the original neighbours."""
    order = group.argsort(1, kind="stable")
    by_group = np.take_along_axis(group, order, axis=1)
    start = np.ones_like(group, np.int32)
    start[:, 1:] = by_group[:, 1:] != by_group[:, :-1]
    ids = start.ravel().cumsum() - 1
    counts = np.bincount(ids)[ids].reshape(group.shape).astype(np.float32)
    out = np.empty_like(counts)
    np.put_along_axis(out, order, counts, axis=1)
    return out


def families(panel, history):
    """Extend the margin fields with profile, receptor family and contrast features."""
    f = panel.fields
    target = panel.ids.clip(0)
    sparse_gate = expit(f["support"] - 4.0)

    def receive(v):
        return extract(v, target).astype(np.float32)

    def add(key, v):
        f[key] = np.broadcast_to(v, target.shape).astype(np.float32, copy=False)

    def pulse(g, name):
        wt = g.sum(1).A1
        study, against, base = g @ history.pos, g @ history.neg, g @ history.known
        a, b, k = map(receive, (study, against, base))
        add(name + "prop", a / (0.22 + wt[:, None]))
        add(name + "margin", np.log(a + 0.2) - np.log(b + 0.2))
        add(name + "log", np.log1p(a))
        add(name + "oppose", np.log1p(b))
        add(name + "want", np.log1p(a) - np.log1p(k))
        add(name + "total", np.log1p(wt)[:, None])
        add(name + "gain", np.log((a + 0.35) / (k + 0.35)) * (1.0 - sparse_gate))
        return study, against

    for i, label in enumerate(("self", "profile")):
        bank = panel.neighbors[i]
        sim = bank.value
        mult = _multiplicity(history.group[bank.ids])
        high = window(bank, panel.allowed[i], len(history), np.exp(24.0 * (sim - 0.5)))
        pulse(high, label + "_high")
        scale = window(
            bank,
            panel.allowed[i],
            len(history),
            np.exp(13.0 * (sim - 0.49)) * mult ** (-0.88),
        )
        a, b = pulse(scale, label + "_unique")
        if label != "self":
            continue
        # No outcome from the query is used, including in this own-profile term.
        for name, graph in history.graphs.items():
            z = "bio_" + name
            for tag, vec in (
                ("active", a),
                ("weak", b),
                ("expected", scale @ history.known),
            ):
                add(z + "_" + tag, np.log1p(receive(vec @ graph)))
            add(z + "_correction", f[z + "_active"] - f[z + "_expected"])
            add(z + "_difference", f[z + "_active"] - f[z + "_weak"])
            add(z + "_excess", f[z + "_active"] * sparse_gate)
            add(z + "_rare", f[z + "_difference"] * (1.0 - sparse_gate))
            add(z + "_gap", f["self_uniqueprop"] * f[z + "_difference"])
            add(z + "_own", np.log1p(receive(panel.query_known @ graph)))
        best = panel.ids[:, 0]
        coo = scale.tocoo()
        for name, gold in (("plus", history.pos), ("minus", history.neg)):
            matched = gold[coo.col, best[coo.row]].A1
            selected = csr_matrix(
                (coo.data * matched, (coo.row, coo.col)), shape=scale.shape
            )
            selected.eliminate_zeros()
            add("contrast_" + name + "_co", np.log1p(receive(selected @ history.pos)))
            add(
                "contrast_" + name + "_oppose",
                np.log1p(receive(selected @ history.neg)),
            )
            add("contrast_" + name + "_any", np.log1p(selected.sum(1).A1)[:, None])
        add("contrast_swing", f["contrast_minus_co"] - f["contrast_plus_oppose"])

    add("cap", np.minimum(f["self_highlog"], f["profile_highlog"]))
    add("agree", np.minimum(f["self_uniqueprop"], f["profile_uniqueprop"]))
    add("conflict", np.abs(f["self_highprop"] - f["profile_highprop"]))
    add("contact", np.log1p(f["cap"]) * expit(f["leader"] + 2.0))
    add("established", np.maximum(f["leader"], f["prior"]))
    add("distance", np.maximum(f["simW"], f["simG"]) - f["nearest"])
    for k in ("self_unique", "profile_unique"):
        add(k + "eff", np.log1p(f[k + "prop"] * 100.0) * (1.0 - sparse_gate))
        add(k + "trust", f[k + "prop"] * expit(f["distance"] * -9.0))
        add(k + "relative", f[k + "prop"] - f[k + "prop"].max(1, keepdims=True))
        add(k + "reform", f[k + "log"] - 0.6 * f[k + "oppose"] - f["distant_known"])
    return panel
