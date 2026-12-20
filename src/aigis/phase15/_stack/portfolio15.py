"""Post-fit, input-conditional portfolios of two cross-fitted discovery and transfer models."""

from .base15 import K
from .routes15 import projections
from .routes15 import scores
from .routes15 import spec as spec
from .space14 import read
from collections import OrderedDict
from scipy.special import expit
from scipy.special import log_expit
import numpy as np


def branches(packet, features):
    # Fit the two families separately, retaining component scores for ablation.
    result = {}
    for key, title in [("ascent", "crossing"), ("summit", "relay")]:
        for sub in ("primary", "external"):
            result[key + "_" + sub] = scores(features, key, sub)
        src = projections(packet, features, key)
        for arm in [
            "primary",
            "overall",
            "balanced",
            "measured",
            "distant",
            "external",
            "early",
            "recall",
        ]:
            result[title + "_" + arm] = scores(src, title, arm)
        del src
    return result


def hard_scores():
    phases = [
        read(K / f"adapt/hard/{era}/prediction.npz", ["names", "score"])
        for era in ["all", "early"]
    ]
    return dict(zip(phases[0]["names"], np.concatenate([f["score"] for f in phases]).T))


def factors(packet, bank, hard):
    v, ix, X, H, D, M, p, B, m, net, raw, pilot, arch, db, const = packet
    q, t = v["q"], v["t"]
    a, b = bank["relay_primary"]
    w = m["distW"]
    source = p[:, 2]
    article = p[:, 1]
    patent = p[:, 0]
    alt = np.maximum.reduce([m["dist" + k] for k in ("C", "B", "P23")])
    hi = np.maximum(w, alt)
    long = expit(19.0 * (0.43 - hi))
    familiar = 1.0 - long
    diffuse = expit(14.0 * (0.37 - alt))
    trusted = expit(
        10.0 * (source - 0.41) + 1.1 * np.tanh(9.0 * (w - alt)) - 0.92 * long
    )
    first = expit((b - b[ix].max(1)[q] + 1.20) * 1.9)
    response = expit(-H["selectivity"] - 0.7)
    rare = expit(3.70 - X["support"])
    support = expit(X["support"] - 4.5)

    def pad(x):
        u = np.zeros_like(a)
        u[ix] = x
        return u

    isolated = pad(rare)
    z = OrderedDict(admission=a, priority=b)

    def add(k, u):
        z[k] = pad(u) if u.ndim == 2 else u.astype("f", copy=False)

    def gate(name, pair, r=1.0):
        x, u = pair
        add(name + "_K", r * (x - a))
        add(name + "_1", r * (u - b))

    for name in [
        "relay_overall",
        "relay_balanced",
        "relay_recall",
        "relay_distant",
        "relay_external",
        "relay_early",
        "crossing_primary",
        "crossing_overall",
        "crossing_balanced",
        "crossing_external",
        "crossing_distant",
        "summit_primary",
        "summit_external",
    ]:
        gate(name, bank[name])
    for k, v0 in [
        ("out", source),
        ("certain", trusted),
        ("ordinary", familiar),
        ("patent", 1.0 - patent),
        ("visible", 1.0 - diffuse),
        ("safety", np.minimum(1.0, article * 2.0)),
    ]:
        gate(k, bank["relay_external"], v0[q])
    gate("reweight", bank["relay_balanced"], article[q])
    gate("repress", bank["relay_measured"], response)
    gate("appeal", bank["relay_external"], trusted[q] * (1.0 - isolated))
    gate("narrow", bank["relay_external"], (1.0 - isolated) * first)
    gate("connect", const["leader"], first)
    gate("other", bank["crossing_primary"], 1.0 - first)
    gate("away", bank["relay_distant"], long[q])
    gate("public", bank["summit_external"], trusted[q])
    gate("pure", bank["summit_primary"], long[q])
    gate("lost", bank["ascent_primary"], long[q])
    valid = pilot["original"][ix] > -100.0
    qp = (pilot["adapt"][ix] - pilot["original"][ix]).clip(-2.5, 2.5) * valid
    if hard is None:
        hard = pilot
    shift = (hard["adapt"][ix] - hard["original"][ix]).clip(-2.5, 2.5) * valid
    graph0 = (hard["graph"][ix] - hard["original"][ix]).clip(-2.5, 2.5) * valid
    contradiction = shift - qp
    for name, g in [
        ("small", rare),
        ("supported", support),
        ("unseen", long[:, None]),
        ("veto", response[ix]),
        ("strong", first[ix]),
        ("challenge", source[:, None]),
        ("ranked", trusted[:, None]),
    ]:
        add("new_" + name, shift * g)
        add("revised_" + name, contradiction * g)
    add("new_proxy", graph0 * rare)
    add("new_rare_far", shift * rare * long[:, None])
    add("new_rare_public", shift * rare * trusted[:, None])
    add("new_hard", shift * expit(hard["response"][ix]))
    add("new_readout", log_expit(hard["response"][ix]).clip(-2.5, 0.0) * valid)
    add(
        "new_preference", (hard["response"][ix] - pilot["response"][ix]).clip(-1.5, 1.5)
    )
    add("new_mixture", shift * expit(hard["scale"][ix]))
    add("new_complement", qp * rare * (1.0 - trusted[:, None]))
    # Query-conditioned biological offsets can change membership and rank independently.
    for name, r in [
        ("context", long[q]),
        ("pat", patent[q]),
        ("prior", 1.0 - trusted[q]),
        ("sparse", isolated),
        ("specific", 1.0 - response),
        ("potential", first),
        ("popular", 1.0 - isolated),
    ]:
        add("donor_" + name, B[:, 2] * r)
        add("credit_" + name, B[:, 0] * r)
    add("disclose", B[:, 3] * trusted[q])
    add("adverse", -B[:, 3] * response)
    add("joint", B[:, 1] * (1.0 - response))
    add("newligand", M["debate"] * rare)
    add("newseries", M["budget"] * long[:, None])
    add("leading", M["front"] * first[ix])
    add("gate_local", M["last"] * diffuse[:, None])
    add("low", isolated)
    add("rarecon", X["gap_experts"] * rare)
    add("strength", B[:, 2] * first * long[q])
    add("agree", response * first)
    add("guard", log_expit(D["measured"]).clip(-2.0, 0.0) * article[q])
    return z
