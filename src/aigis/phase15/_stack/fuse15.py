"""Combine full experts, conditional adjustment, source compatibility and comparative ligand mass."""

from .base15 import K
from .bridge14 import layout
from .hybrid15 import XROOT
from .radial import radial
from .space14 import read
from scipy.special import expit
from scipy.special import log_expit
from scipy.special import softmax
import numpy as np

CUES = "hA hD gD gS gR gX gQ gF gV gA hS wA wD cA cD wS cS wQ hQ hF A D S".split()

ARMS = "dense_pooled dense_broad dense_lead dense_article dense_mixed dense_interest dense_rival dense_coverage dense_penalty dense_conditional graph_article graph_broad graph_coverage graph_interest graph_lead".split()

HEADS = ["attend", "linear"]


def transformed(q, bs, pr, rad):
    p = pr[q, 0]
    s = pr[q, 1]
    z = pr[q, 2]
    a = bs["dense_mixed"]
    c = bs["dense_broad"]
    e = bs["dense_pooled"]
    j = bs["graph_article"]
    lead = bs["dense_lead"]
    o = layout(q)[0]
    gate = p + 0.68 * s
    y = {}
    y.update(bs)
    # Relevance learning and conditional pharmacology have different supervision.
    y["route"] = p * a + s * j + z * c
    y["route_soft"] = (p + 0.27) * a + (s + 0.27) * j + (z + 0.27) * c
    y["route_soft"] /= 1.81
    y["bridge_W"] = gate * lead + (1 - gate) * c
    y["bridge_all"] = gate * e + (1 - gate) * bs["attend_observation"]
    y["bridge_neural"] = (
        p * bs["dense_penalty"]
        + s * bs["graph_coverage"]
        + z * bs["linear_conditional"]
    )
    y["stable"] = 0.19 * a + 0.31 * c + 0.30 * e + 0.20 * bs["attend_score"]
    y["response"] = log_expit(bs["dense_conditional"])
    y["response_all"] = log_expit(bs["linear_response"])
    y["rank_response"] = log_expit(bs["attend_response"])
    y["role"] = (
        p * bs["dense_penalty"] + s * bs["graph_interest"] + z * bs["dense_broad"]
    )
    y["response_mix"] = y["role"] + 0.7 * y["response"]
    y["robust"] = 0.5 * (np.minimum(a, c) + np.minimum(e, j))
    y["all_mixture"] = np.logaddexp(
        np.logaddexp(a + np.log(0.12 + 0.5 * p), c + np.log(0.08 + 0.5 * z)),
        j + np.log(0.10 + 0.5 * s),
    )
    y["odds"] = log_expit(y["attend_response"]) - 0.65 * log_expit(
        -bs["dense_conditional"]
    )
    for k, v in rad.items():
        y["radial_" + k] = v
    for k in ("hD", "hA", "gA"):
        y["focus_" + k] = y["stable"] + 0.26 * rad[k]
    y["support"] = 0.38 * e + 0.32 * y["all_mixture"] + 0.30 * bs["graph_coverage"]

    # A high-rank conflict can be deferred to a chemically disjoint expert.
    def confidence(x):
        rel = x - np.maximum.reduceat(x, o)[q]
        return np.exp(rel) / np.add.reduceat(np.exp(rel), o)[q]

    ca, cb = confidence(a), confidence(c)
    ga = expit(2.2 * (ca - cb) + 1.85 * (p - z))
    y["max_a"] = ga * a + (1.0 - ga) * c
    y["skeptic"] = y["stable"] + 0.6 * np.abs(ca - cb)
    y["consensus"] = y["stable"] - 0.85 * np.abs(ca - cb)
    y["mean_odds"] = np.logaddexp(log_expit(e), log_expit(c)) - np.logaddexp(
        log_expit(-e), log_expit(-c)
    )
    return y


def paths(k):
    j, h = k.split("_", 1)
    if j in ARMS or j in ["dense", "graph", "raw"]:
        return K / "open" / j / f"{h}.npz", "score"
    return K / "setnet" / j / "out.npz", h


def devmat(tags):
    b = read(K / "pool.npz", ["q", "t", "head"])
    q, t = b["q"], b["t"]
    src = softmax(read(K / "heads/source.npz")["score"], 1)
    cp = read(XROOT / "dev_graph.npz", ["x", "count"])
    w = read(XROOT / "dev_w_graph.npz", ["x", "count"])
    rad = radial(
        cp["x"], w["x"], cp["count"], w["count"], q, t, src, CUES, begin_w_early=18324
    )
    del cp, w
    px = {}
    for k in ARMS:
        f, h = paths(k)
        px[k] = read(f, [h])[h]
    for k in HEADS + tags:
        for j, r in read(paths(k + "_score")[0]).items():
            if j not in ["weight"]:
                px[k + "_" + j] = r
    return b, transformed(q, px, src, rad)
