"""Heterogeneous proposals, dynamic disagreement correction and query/source-conditioned routing."""

from . import context15 as ctx
from .base15 import K
from .combine import BO
from .combine import GO
from .combine15 import blend
from .context15 import BHEADS
from .decision15 import history_rows
from .ladder15 import arb
from .ladder15 import load_dev
from .search15 import ST
from .space14 import read
from collections import OrderedDict
from scipy.special import expit
from scipy.special import log_expit
import gc
import json
import numpy as np

PREF = "complete first respond entry budget".split()

ROOT = K / "adaptive"


def recipe(tag):
    return json.loads((ST / (tag + ".json")).read_text())


def fixed(b):
    a = recipe("roof")
    return {
        name: (blend(b, a[k]["member"]), blend(b, a[k]["order"]))
        for name, k in [
            ("leader", "overall__primary"),
            ("guard", "pharm__joint"),
            ("public", "challenge__challenge"),
            ("distance", "overall__tail"),
        ]
    }


def benchdev(tags, adapt, duels):
    v, ix, H, D, M, p, B, m, y = load_dev()
    co = history_rows(v["t"][ix], v["q"][ix])
    X = ctx.bottom(v, ix, m, p, co, {k: H[k] for k in BHEADS}, D)
    net = {k: read(K / "message" / k / "pred.npz", ["score"])["score"] for k in PREF}

    def readtop(files):
        raw = [read(K / path, ["score", "names"]) for path in files]
        assert np.array_equal(raw[0]["names"], raw[1]["names"])
        return dict(zip(raw[0]["names"], np.concatenate([u["score"] for u in raw]).T))

    raw = readtop(["joint/shared/" + era + "/pred1.npz" for era in ("all", "early")])
    pilot = (
        readtop(
            [
                "adapt/" + adapt + "/" + era + "/prediction.npz"
                for era in ("all", "early")
            ]
        )
        if adapt
        else None
    )
    arch = {k: read(K / "switch" / k / "pred.npz", ["score"])["score"] for k in tags}
    db = {k: read(K / "duels" / k / "pred.npz", ["delta"])["delta"] for k in duels}
    b = arb(v, ix, H, D, M, p, B, m, net, raw)
    constant = fixed(b)
    del b
    gc.collect()
    return (v, ix, X, H, D, M, p, B, m, net, raw, pilot, arch, db, constant), y


def signals(v, ix, X, H, D, M, p, B, m, net, raw, pilot, arch, db, constant):
    q, t = v["q"], v["t"]
    x, y = constant["leader"]
    xp, yp = constant["public"]
    xg, yg = constant["guard"]
    xd, yd = constant["distance"]
    norm = np.maximum
    pr, art, pub = p.T
    ph = expit(8.0 * (pub - 0.46))
    chem = norm.reduce([m["dist" + k] for k in ("W", "P23", "C", "B")])
    prox = expit(15.0 * (chem - 0.53))
    blind = expit(16.0 * (0.43 - chem))
    far = expit(11.0 * (0.48 - m["distW"]))
    # Candidate features use fixed shortlist support. Only offsets computed on all proposals reach outside it.
    crowd = expit(1.9 * (np.sort(y[ix], axis=1)[:, -2] - np.max(y[ix], axis=1) + 0.85))
    close = expit(1.25 * (x[ix[:, 10]] - x[ix[:, 9]] + 0.48))

    def pad(a):
        f = np.zeros(len(q), "f")
        f[ix] = a
        return f

    r0 = v["order"]
    m0 = v["member"]

    def centre(a):
        return (a - np.mean(a, 1, keepdims=True)).clip(-4.0, 4.0)

    def rel(a, b):
        return centre(a - b[ix])

    # The global panel contains both candidate-specific and query-level scores.
    base = OrderedDict()
    base["admission"] = x
    base["priority"] = y

    def add(key, val):
        if val.ndim > 1:
            val = pad(val)
        base[key] = val.astype("f", copy=False)

    add("public_long", (xp - x).clip(-3.0, 3.0))
    add("public_first", (yp - y).clip(-3.0, 3.0))
    add("guard_budget", (xg - x).clip(-2.5, 2.5))
    add("guard_rank", (yg - y).clip(-2.5, 2.5))
    add("remote", (yd - y).clip(-2.5, 2.5))
    for tag, r in [
        ("source", pub),
        ("switch", ph),
        ("near", prox),
        ("uncertain", crowd),
        ("patent", pr),
    ]:
        add(tag + "_budget", r[q] * base["public_long"])
        add(tag + "_rank", r[q] * base["public_first"])
    add("rescue", far[q] * base["remote"])
    add("distant", blind[q] * base["remote"])
    add("stability", (x - v["member"]).clip(-2.5, 2.5))
    add("sensitivity", (y - v["order"]).clip(-2.5, 2.5))
    add("caution", (1.0 - prox)[q] * base["guard_budget"])
    add("measured", art[q] * base["guard_rank"])
    add("knee", close[q] * base["guard_budget"])
    add("conditional", log_expit(D["measured"]).clip(-3.0, 0.0))
    add("response", log_expit(H["selectivity"]).clip(-3.0, 0.0))
    add("hard_negative", np.minimum(0.0, D["measured"] + 0.85).clip(-2.0, 0.0))
    add("active", (D["select"] - D["weak"]).clip(-2.0, 2.0))
    add("details", D["first"] - D["front"])
    add("four", D["paper"] - D["best"])
    add("recovery", D["focus"] - D["first"])
    add("confidence", B[:, 0])
    add("authority", B[:, 1])
    add("suppositive", B[:, 2])
    add("weak", -B[:, 3])
    add("lift", B[:, 0] * (1.0 - ph[q]))
    add("unknown", B[:, 2] * blind[q])
    add("mutual", B[:, 0] * expit(H["selectivity"]))
    add("reject", B[:, 3] * expit(-H["selectivity"]))
    broad = X["position_" + BO]
    general = X["position_" + GO]
    rb = 1.0 / np.sqrt(broad)
    rg = 1.0 / np.sqrt(general)
    agreement = np.minimum(rb, rg)
    dis = expit(np.abs(X["gap_experts"]) - 1.8)
    rare = expit(3.7 - X["support"])
    win = expit(1.65 * (y[ix] - np.max(y[ix], 1, keepdims=True) + 1.45))
    margin = expit(1.4 * (x[ix] - x[ix[:, 9:10]]))
    a = X["H_broad"] - X["H_adaptive"]
    r = net["respond"][:, :, 2]
    r1 = net["first"][:, :, 2]
    strength = expit(r)
    e = expit(X["D_recorded"])
    core = X["D_first"] - X["D_best"]
    u = H["complement"][ix] - X["H_adaptive"]
    nextx = rel(X["expected"], y)
    q1 = pub[:, None]
    q2 = pr[:, None]
    q3 = far[:, None]
    q4 = art[:, None]
    for k, val in dict(
        agreement=agreement,
        gap=rb - rg,
        near_broad=rb * prox[:, None],
        reliable=rb * q1,
        remote_general=rg * q3,
        weak_agree=agreement * strength,
        control=dis * (rb - rg),
        novel=dis * nextx,
        prioritise=core * win,
        broad_side=(a * rb).clip(-2.0, 2.0),
        local=u.clip(-2.5, 2.5) * prox[:, None],
        remote_prior=u.clip(-2.5, 2.5) * q3,
        strong=nextx * strength,
        safe=log_expit(r) * win,
        certain=log_expit(r1) * e,
        weak_focus=log_expit(r) * (1.0 - strength),
        belief=(r1 - r).clip(-2.0, 2.0),
        match=log_expit(r) * margin,
        hedge=log_expit(r) * (1.0 - margin),
        saturation=nextx * win,
        orphan=rare,
        rare_evidence=rare * dis * strength,
        rare_broad=rare * rb,
        rare_general=rare * rg,
        rare_balance=rare * nextx,
        recover=rare * B[ix, 0],
        up=rare * net["entry"][:, :, 0].clip(-3.0, 1.0),
        vote=M["budget"] * rare,
        resolve=M["panel"] * dis,
        confirm=M["last"] * q2,
        favour=M["front"] * (1.0 - q1),
        open=M["debate"] * win,
        study=M["screen"] * q4,
        prior=net["budget"][:, :, 0] - m0[ix],
        ranker=net["first"][:, :, 1] - r0[ix],
        nomination=net["entry"][:, :, 0] - m0[ix],
        ambiguity=net["complete"][:, :, 1] - r0[ix],
    ).items():
        add(k, val)
    add("molecular", centre(raw["select"][ix]))
    add("query_graph", centre(raw["focus"][ix] - raw["broad"][ix]))
    add("molecular_distant", q3 * centre(raw["focus"][ix]))
    add("molecular_response", log_expit(raw["response"][ix]).clip(-3.0, 0.0))
    if pilot:
        valid = pilot["original"][ix] > -100.0
        shift = (pilot["adapt"][ix] - pilot["original"][ix]).clip(-2.4, 2.4) * valid
        contrast = (pilot["graph"][ix] - pilot["original"][ix]).clip(-2.4, 2.4) * valid
        add("coupled", shift)
        add("coupled_far", shift * q3)
        add("coupled_rare", shift * rare)
        add("complement", contrast * dis)
        add("residue", contrast * prox[:, None])
        add("probability", log_expit(pilot["response"][ix]).clip(-3.0, 0.0) * valid)
        add("assay", shift * expit(pilot["response"][ix]))
        add("head_switch", shift * (0.28 + 0.72 * win))
    for tag, z in arch.items():
        a, b, r, c = z.transpose(2, 0, 1)
        key = "mix_" + tag + "_"
        for nm, val in [
            ("admit", a - m0[ix]),
            ("front", b - r0[ix]),
            ("measured", log_expit(r)),
            ("expected", rel(c + log_expit(r), y)),
            ("disagree", dis * (b - r0[ix])),
            ("familiar", q1 * (b - r0[ix])),
            ("long", rare * (a - m0[ix])),
        ]:
            add(key + nm, val.clip(-3.0, 3.0))
    for tag, w in db.items():
        add("duel_" + tag, w.clip(-4.0, 4.0))
    return base
