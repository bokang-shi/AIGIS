"""Dual selector, bounded donor corrections and the specific-witness acceptance rule."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, log_expit

from .features import extract, window


def development_policy(directory, fold=None):
    """Recover the actual saved pure selector, averaging the two global seeds in float32."""
    path = Path(directory) / "council/bounded"
    names = ("4_72271", "4_4829") if fold is None else (f"{fold}_8463",)
    items = [
        json.loads((path / (key + ".json")).read_text(encoding="utf-8"))["pure"]
        for key in names
    ]
    out = []
    for heads in zip(*items):
        keys = dict.fromkeys(k for head in heads for k in head)
        out.append(
            {
                k: float(np.mean([np.float32(h.get(k, 0.0)) for h in heads]))
                for k in keys
            }
        )
    return out


def _adjust(score, reference, mask, multiplier):
    return mask * multiplier * np.clip(score - reference, -3.6, 4.6)


def correction_terms(batch, history, panel, tree, net):
    """Only the features used by the four held-fold and full-development pure selectors."""
    f = panel.fields
    bank = panel.neighbors[0]
    q, i = np.where(panel.valid)
    similarity = bank.value

    def transfer(scale, labels):
        weight = np.exp(scale * (similarity - 0.50))
        matrix = window(bank, panel.allowed[0], len(history), weight)
        return extract(matrix @ labels, panel.ids)[q, i]

    fp = transfer(24, history.pos)
    fw = transfer(24, history.neg)
    wp = transfer(44, history.pos)
    mask = similarity[q, 0] >= 0.477
    activity, weak = np.log1p(fp), np.log1p(fw)
    local = 1.275 * activity
    a = f["prior"][q, i] + local * mask
    b = f["initial"][q, i] + local * mask
    new, fail = 1.0 - np.exp(-fp), 1.0 - np.exp(-fw)
    novel = expit(21.0 * (bank.morgan.max(1)[q] - batch.reference_peak[q]))
    exposed = f["support"][q, i]
    thin = expit(4.3 - exposed)
    confident = expit(2.0 * (f["initial"][q, i] + 1.65))
    residual = log_expit(tree["margin_response"])
    conditional = log_expit(tree["family_response"])

    terms = {}

    def put(k, first, second=None):
        terms[k + ".entry"] = np.asarray(first, np.float32)
        terms[k + ".rank"] = (
            terms[k + ".entry"] if second is None else np.asarray(second, np.float32)
        )

    def expert(name, entry, rank, kind="support"):
        def use(score, ref):
            if kind == "support":
                gain = np.where(score >= ref, 0.21 + 0.79 * new, 0.15 + 0.85 * fail)
            elif kind == "gain":
                gain = np.where(score >= ref, new, fail)
            elif kind == "context":
                gain = 0.48 + 0.52 * novel
            else:
                gain = 1.0
            return _adjust(score, ref, mask, gain)

        put(name, use(entry, a), use(rank, b))

    put("reference", a, b)
    active, family = tree["margin_active"], tree["family_with_bio"]
    expert("tree", active, active)
    expert("contrast", family, tree["order"])
    expert("witness", tree["admission"], tree["order"], "gain")
    factor = tree["family_record"] + conditional
    expert("factor", factor, factor, "context")
    expert(
        "combined",
        0.4 * tree["margin_plain"] + 0.35 * family + 0.25 * active,
        0.25 * tree["margin_late"] + 0.28 * tree["order"] + 0.47 * active,
        "full",
    )
    for arm in ("donor", "rank"):
        if arm in net:
            scores = net[arm][q, i]
            # A different tied 14th historical nominee may lack an expert output.
            use = np.isfinite(scores[:, 0])
            expert(arm, np.where(use, scores[:, 0], a), np.where(use, scores[:, 1], b))

    mass = np.clip(activity, 0.0, 4.0)
    signals = dict(
        change=0.96136 * np.log1p(wp) - local,
        thin=thin * mass,
        new=(i >= 32) * new,
        penalty=-weak.clip(max=4.0),
        risk=fail * residual,
        repeat=-fail * confident,
        conditional=residual,
        internal=conditional,
    )
    if "selective" in net:
        signed = net["selective"][q, i, 3]
        signals["net"] = np.where(np.isfinite(signed), log_expit(signed), 0.0)
    signals.update(chase=f["distant_unusual"][q, i] * new, wide=mass * (1.0 - new))
    for k, v in signals.items():
        put("mod_" + k, mask * v.clip(-3.0, 3.0))
    remote = (~mask) * expit((similarity[q, 0] - 0.44) * 39.0)
    put("mod_rescue", remote * mass)
    put("mod_extra", remote * new * novel)
    put("mod_safety", remote * fail * residual)
    return terms


def accept(batch, panel, terms, policy):
    """Trust is a function of predicted source, local novelty and direct donor evidence."""
    f, bank = panel.fields, panel.neighbors[0]
    inc = np.full((*panel.ids.shape, 2), -1.0e4, np.float32)
    for col, weights in enumerate(policy):
        missing = set(weights).difference(terms)
        if missing:
            raise KeyError(f"Missing fitted corrections: {sorted(missing)}")
        # Use the original feature order also when replaying the average of two searches.
        score = sum(
            np.float32(weights[k]) * x for k, x in terms.items() if k in weights
        )
        inc[:, :, col][panel.valid] = score

    high = expit(23.0 * (bank.value[:, 0] - 0.61))
    new = expit(19.0 * (bank.morgan.max(1) - batch.reference_peak - 0.07))
    trust = (1.0 - batch.article * (1.0 - new * high))[:, None]
    positive = 1.0 - np.exp(-f["count_pos"].clip(0.0, 6.0))
    weak = 1.0 - np.exp(-f["distant_neg"].clip(0.0, 6.0))
    witness = (0.26 * positive + 0.72 * weak) * high[:, None]
    h = trust + (1.0 - trust) * witness
    gate = np.stack((np.maximum(0.56, h), h), axis=-1)
    base = np.stack((f["prior"], f["initial"]), axis=-1).astype(np.float32)
    moved = base + gate * (inc - base)
    moved[~panel.valid] = -np.inf
    return moved[:, :, 0], moved[:, :, 1], h


def nominate(ids, entry, front):
    """Admit by membership, then order only the admitted targets by early ranking."""
    keep = np.argsort(-entry, axis=1, kind="stable")[:, :10]
    values = np.take_along_axis(front, keep, axis=1)
    ranking = np.argsort(-values, axis=1, kind="stable")
    selected = np.take_along_axis(keep, ranking, axis=1)
    return np.take_along_axis(ids, selected, axis=1), np.take_along_axis(
        values, ranking, axis=1
    )
