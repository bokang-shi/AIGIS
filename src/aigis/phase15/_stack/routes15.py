"""Context-dependent admission and early ordering. No label, true document or source flag is used as a gate."""

from .adaptive15 import ROOT
from .combine15 import blend
from scipy.special import expit
import json
import numpy as np


def spec(name):
    return json.loads((ROOT / (name + "_spec.json")).read_text())


def policy(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def scores(info, old, branch):
    x = policy(old)[branch]
    return tuple(blend(info, x[k]) for k in ("member", "order"))


def projections(data, info, key):
    v, ix, X, H, D, M, p, B, m, net, raw, pilot, arch, db, const = data
    q, t = v["q"], v["t"]
    # Level-1 calibrated source likelihoods come exclusively from per-query features.
    pat, article, public = p.T
    a, b = scores(info, key, "primary")
    ap, bp = scores(info, key, "external")
    a0, b0 = const["leader"]
    ab, bb = scores(info, key, "balanced")
    aa, ba = scores(info, "ascent", "primary")
    ar, br = scores(info, key, "distant")
    ah, bh = scores(info, key, "measured")
    ax0, bx = scores(info, key, "sparse")
    xc = np.maximum.reduce([m["dist" + s] for s in ["C", "B", "P23"]])
    w = m["distW"]
    near = expit(13.0 * (np.maximum(xc, w) - 0.445))
    greater = expit(15.0 * (w - xc - 0.065))
    long = expit(9.0 * (0.41 - xc))
    # Query-wise fallback confidence and disagreement are evaluated before looking at any activity.
    delta = lambda a: np.sort(a[ix], 1)[:, -1] - np.sort(a[ix], 1)[:, -2]
    mi = delta(b)
    mj = delta(bp)
    cc = expit(1.7 * (mj - mi))
    same = (np.argmax(b[ix], 1) == np.argmax(bp[ix], 1)).astype("f")
    conflict = expit(1.8 * (np.max(np.abs((b[ix] - bp[ix])[:, :6]), 1) - 0.85))
    weight = expit(10.0 * (public - 0.4))
    default = expit(10.0 * (public - 0.45) - 2.0 * long + 1.2 * (greater - 0.50))
    mix = expit(6.0 * (public - 0.41) + 0.92 * near - 0.9 * long - 1.36 + 1.3 * cc)
    gap = public + 0.48 * article
    prior = expit(7.5 * (gap - 0.36) - 1.4 * long)
    hybrid = expit(12.0 * (0.37 - pat))
    weak = expit(-D["measured"] + 0.25)
    risk = expit(-H["selectivity"])
    response = expit(H["observation"])
    strong = expit(b - b[ix].max(1)[q] + 1.5)
    lead = expit(b - b[ix].max(1)[q] + 2.6)
    natural = expit(a - a[ix][:, 9][q])

    def pad(x):
        y = np.zeros_like(a)
        y[ix] = x
        return y

    # Sparse is a continuous history weight, averaged with biological support.
    sparse = pad(expit(4.05 - X["support"]))
    dense = 1.0 - sparse
    absent = expit(2.8 * (0.38 - B[:, 2]))
    out = dict(admission=a, priority=b)

    def pair(name, x, y, scale=1.0):
        out[name + "_K"] = ((x - a) * scale).astype("f")
        out[name + "_1"] = ((y - b) * scale).astype("f")

    pair("public", ap, bp)
    for name, gate in [
        ("calibrated", public),
        ("strict", weight),
        ("routed", mix),
        ("probe", default),
        ("near", near),
        ("paper", gap),
        ("study", prior),
        ("confidence", cc),
        ("distinct", greater),
        ("nonpatent", hybrid),
        ("ordinary", 1.0 - pat),
        ("overlap", 1.0 - conflict),
    ]:
        pair(name, ap, bp, gate[q])
    for name, gate in [
        ("backed", dense),
        ("isolated", sparse),
        ("biological", absent),
        ("certainty", lead),
        ("credible", dense * weight[q]),
        ("reasonable", weight[q] * absent),
        ("surface", near[q] * dense),
    ]:
        pair(name, ap, bp, gate)
    pair("universal", a0, b0)
    pair("initial", aa, ba)
    pair("shortage", ax0, bx)
    pair("distance", ar, br)
    pair("far", ar, br, long[q])
    pair("active", ab, bb)
    pair("assay", ah, bh)
    pair("matched", ab, bb, article[q])
    pair("focus", ab, bb, weak)
    pair("conditional", ab, bb, risk)
    pair("visible", ab, bb, response)
    pair("care", ab, bb, np.minimum(1.0, weak + risk) * np.minimum(1.0, 1.3 * response))
    pair("local", ab, bb, natural)
    pair("prefer", ab, bb, 1.0 - natural)
    pair("close", a0, b0, near[q])
    pair("sceptic", a0, b0, article[q])
    pair("gentle", a0, b0, absent)
    pair("smooth", a0, b0, dense)
    pair("keep", a0, b0, np.maximum(1.0 - absent, sparse))
    pair("appeal", a0, b0, conflict[q])
    pair("tail", ax0, bx, sparse)
    # Individual residuals give a small degree of freedom around the conditional mixture.
    for name in [
        "weak_focus",
        "safe",
        "response",
        "confidence",
        "authority",
        "high",
        "up",
        "orphan",
        "control",
        "match",
        "lift",
        "active",
        "vote",
        "recover",
        "coupled_rare",
        "coupled_far",
        "remote_general",
        "leg",
        "suppositive",
        "remote_prior",
        "novel",
        "open",
        "detail",
        "resolve",
        "contradiction",
        "disagree",
        "recovery",
        "study",
        "caution",
        "ranker",
        "nomination",
        "strong",
        "conditional",
        "rescue",
        "mix_cold_front",
        "mix_threshold_long",
        "mix_precision_front",
        "mix_wide_front",
        "mix_conditional_measured",
        "mix_conditional_expected",
    ]:
        if name in info:
            out["term_" + name] = info[name]
    out["terms_penalty"] = -weak * response
    out["terms_joint"] = -risk * strong
    out["terms_defer"] = -risk * (1.0 - strong)
    out["terms_neutral"] = -weak * absent
    out["terms_uncertain"] = -risk * response
    out["terms_question"] = -risk * sparse
    out["terms_donor"] = B[:, 2] * (1.0 - weak) * long[q]
    out["terms_select"] = B[:, 2] * greater[q]
    out["terms_unknown"] = B[:, 2] * sparse
    out["terms_general"] = B[:, 0] * long[q]
    out["terms_contact"] = B[:, 0] * lead
    out["terms_evidence"] = B[:, 0] * (1.0 - weak)
    out["terms_scope"] = B[:, 1] * sparse
    return out
