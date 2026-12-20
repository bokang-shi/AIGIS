"""Counterfactual admission and ordering of candidate-set extensions."""

from . import search15 as study
from .base15 import K
from .boost15 import BOT
from .bridge14 import layout
from .extension15 import layout_extend
from .fuse15 import devmat
from .heads15 import SE
from .hybrid15 import XROOT
from .hybrid15 import mrg
from .radial import radial
from .space14 import read
from scipy.special import log_expit
from scipy.special import softmax
import json
import numpy as np


def sourcep():
    return softmax(read(SE / "source.npz")["score"], axis=1)


def blend(d, w):
    y = None
    for k, r in w.items():
        if not r:
            continue
        if y is None:
            y = np.zeros_like(d[k], dtype="f")
        y += np.float32(r) * d[k]
    assert y is not None
    return y


def anchor(q, x, k=10):
    off, l = layout(q)
    n = len(off)
    m = np.full((n, l.max() + 1), -np.inf, "f")
    m[q, l] = x
    cut = -np.partition(-m, k - 1, axis=1)[:, k - 1]
    return cut


def projected(q, idx, v, extra, scale=1.0, cost=0.0):
    # Put the old signal on the same per-query scale as the extended candidate set.
    q0 = q[idx]
    a = anchor(q0, v)
    b = anchor(q0, extra[idx])
    s = extra.copy() - np.float32(cost)
    s[idx] = (v - a[q0]) * np.float32(scale) + b[q0]
    return s


def previous(s):
    p = json.loads((study.ST / "kernel.json").read_text())
    return {
        k: blend(s, p[name][key])
        for k, name, key in [
            ("front", "coverage__entry", "rank"),
            ("member", "coverage__entry", "select"),
            ("protect", "joint__entry", "select"),
            ("calm", "broad__joint", "rank"),
        ]
    }


def oldview():
    lab, x = devmat(["generalise", "joint", "pharm", "focused"])
    a = previous(x)
    for name in [
        "generalise_score",
        "generalise_direct",
        "generalise_observation",
        "generalise_response",
        "joint_score",
        "pharm_response",
        "focused_score",
        "linear_response",
        "attend_response",
        "attend_score",
        "stable",
        "dense_lead",
    ]:
        a["ol_" + name] = x[name]
    return a


def oldwide():
    a = K / "old_experts"
    s = None
    names = "prediction observed avg preference corrected response logmean uncertainty excess anchor floor ratio".split()
    keep = ["net_" + k for k in names]
    for key in ["all", "early"]:
        h = read(a / f"{key}.npz")
        v = h["x"][:, [h["names"].tolist().index(k) for k in keep]]
        s = v if s is None else np.concatenate((s, v))
        del h
    return s, keep


def radials(q, t, h, pr):
    af = h <= 5
    c = read(XROOT / "dev_graph.npz", ["x", "count"])
    w = read(XROOT / "dev_w_graph.npz", ["x", "count"])
    cp = mrg(c["x"], np.load(XROOT / "dev_extra_graph.npy"), af)
    del c["x"]
    nw = mrg(w["x"], np.load(XROOT / "dev_extra_w_graph.npy"), af)
    del w["x"]
    names = [
        "hA",
        "wQ",
        "gF",
        "gR",
        "hD",
        "gD",
        "gQ",
        "gS",
        "hF",
        "D",
        "S",
        "cD",
        "wD",
        "A",
        "wS",
        "gX",
    ]
    return radial(cp, nw, c["count"], w["count"], q, t, pr, names, begin_w_early=18324)


def new_base(h, pr, q, extra):
    p, s, z = pr[q].T
    a = h["adaptive"]
    b = h["broad"]
    r = h["head"]
    active = 0.36 * a + 0.19 * r + 0.15 * h["mixed"] + 0.30 * b
    g = p + 0.68 * s
    route = p * h["patent"] + s * h["paper"] + z * h["broad"]
    upper = g * r + (1.0 - g) * b
    soft = (
        (0.15 + 0.7 * p) * h["patent"]
        + (0.1 + 0.7 * s) * h["paper"]
        + (0.05 + 0.7 * z) * b
    )
    if "coverage" in h:
        cover = 0.48 * h["coverage"] + 0.25 * a + 0.27 * route
    else:
        cover = 0.58 * a + 0.42 * route
    core = 0.41 * active + 0.27 * route + 0.32 * cover
    return dict(
        hybrid=core, active=active, selected=cover, bend=upper, soft=soft, route=route
    )


def compose(tags, q, t, head, prob, H, old, rad, wide, extra=None):
    p, l, s = prob[q].T
    out = new_base(H, prob, q, extra)
    core = out["hybrid"]
    mask = head <= 5
    # Explicit additional proposals are governed by the expansive full-capacity model.
    for k in ("member", "front", "protect", "calm"):
        out["old_" + k] = projected(q, mask, old[k], core)
    for k in [
        "ol_generalise_score",
        "ol_generalise_direct",
        "ol_generalise_observation",
        "ol_attend_score",
        "ol_joint_score",
        "ol_focused_score",
        "ol_stable",
        "ol_dense_lead",
    ]:
        out[k] = projected(q, mask, old[k], core)
    for k in [
        "ol_generalise_response",
        "ol_linear_response",
        "ol_pharm_response",
        "ol_attend_response",
    ]:
        y = H["selectivity"].copy()
        y[mask] = old[k]
        out[k] = log_expit(y)
    out.update({"H_" + k: v for k, v in H.items()})
    out["nomore"] = -(~mask).astype("f") * 2.0
    out["neural"] = -(head == 6).astype("f") * 2.0
    out["sparse"] = -(head == 7).astype("f") * 2.0
    out["response"] = log_expit(H["selectivity"])
    out["weaken"] = np.minimum(0.0, out["response"] + 0.69)
    out["opportunity"] = H["adaptive"] + 0.6 * (
        log_expit(H["selectivity"]) + np.log(2.0)
    ).clip(-1.5, 0)
    # Inconclusive measurements get no positive evidence from the response route.
    g = p + 0.68 * l
    out["qual"] = np.minimum(rad["gF"] + np.log(2.0) * g, 0.0)
    for k, v in rad.items():
        out["k_" + k] = v
    W = wide
    out["W"] = W["net_avg"]
    out["W_rel"] = W["net_avg"] - W["net_observed"]
    out["W_measure"] = W["net_observed"]
    out["W_response"] = W["net_response"]
    out["W_strict"] = W["net_corrected"]
    out["W_steered"] = s * W["net_logmean"]
    out["W_clinic"] = g * W["net_response"]
    out["W_uncertainty"] = -W["net_uncertainty"]
    out["W_hetero"] = W["net_ratio"]
    # One head is resilient to high-variance neural extrapolation.
    out["joint_head"] = (
        0.34 * out["old_front"]
        + 0.21 * out["ol_generalise_direct"]
        + 0.24 * core
        + 0.21 * out["bend"]
    )
    out["joint_list"] = (
        0.48 * out["old_member"] + 0.24 * out["H_adaptive"] + 0.28 * out["selected"]
    )
    out["efficient"] = 0.45 * out["old_front"] + 0.55 * core
    out["choice"] = 0.42 * out["old_member"] + 0.58 * core + 0.15 * rad["hD"]
    out["safe_choice"] = 0.53 * out["old_protect"] + 0.47 * core + 0.12 * rad["hA"]
    return {k: v.astype("f", copy=False) for k, v in out.items()}


def inputs15(tags):
    lab = layout_extend()
    q, t, h = [lab[k] for k in ["q", "t", "head"]]
    pr = sourcep()
    a = oldview()
    print("old ready")
    H = {k: read(BOT / k / "pred.npz")["score"] for k in tags}
    rad = radials(q, t, h, pr)
    w, n = oldwide()
    W = dict(zip(n, w.T))
    z = compose(tags, q, t, h, pr, H, a, rad, W)
    return lab, z
