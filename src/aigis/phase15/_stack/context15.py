"""Competitive attention to other plausible targets for this molecule."""

from . import graph15 as graph
from .base15 import K
from .base15 import targets
from .boost15 import BOT
from .bridge14 import layout
from .combine import BO
from .combine import GO
from .combine15 import sourcep
from .coords15 import persist
from .decision15 import DEC
from .decision15 import history_rows
from .heads15 import params
from .space14 import read
from functools import lru_cache
from scipy.special import log_expit
from scipy.special import softmax
import gc
import json
import lightgbm as lgb
import numpy as np
import os

CON = K / "compete"

BHEADS = "adaptive patent paper head broad mixed selectivity coverage horizon observation priority support rank protect".split()

DHEADS = "best first weak paper front select ramp focus recorded measured full".split()


def baseline(v, rows=32):
    q = v["q"]
    a = v["member"]
    b = v["order"]
    off, idx = layout(q)
    # A candidate may earn access either by selection score or by early-rank support.
    s = a - 0.0
    d = np.full((len(off), idx.max() + 1), -np.inf, "f")
    d[q, idx] = s
    h = np.argsort(-d, axis=1, kind="stable")[:, :rows]
    assert np.diff(np.r_[off, len(q)]).min() >= rows
    return off[:, None] + h


def bottom(v, ix, m, pr, co, H, D):
    t = v["t"][ix]
    n, len0 = t.shape
    q = ix * 0 + np.arange(n)[:, None]
    a = v["member"][ix]
    b = v["order"][ix]
    P = pr[q]
    p, l, c = [P[:, :, i] for i in range(3)]
    X = dict(
        budget=a,
        front=b,
        budget_gap=a - a[:, 9, None],
        front_gap=b - b.max(1)[:, None],
        difference=b - a,
        rank=np.broadcast_to(np.arange(len0), a.shape),
        support=np.log1p(co),
        patent=p,
        literature=l,
        public=c,
        gap1=np.broadcast_to((a[:, 0] - a[:, 1])[:, None], a.shape),
        gap10=np.broadcast_to((a[:, 0] - a[:, 9])[:, None], a.shape),
        method=v["head"][ix],
    )
    for k in ("W", "C", "B", "P23"):
        X["closest" + k] = m["dist" + k][q]
    for k in (BO, GO, "wide_deep", "expand_local"):
        hits = t[:, :, None] == m[k][:, None, :]
        X["position_" + k] = np.where(hits.any(2), hits.argmax(2) + 1, 54)
    X["gap_experts"] = np.log(X["position_" + BO] / X["position_" + GO])
    X["discordance"] = np.abs(X["gap_experts"])
    X["low"] = np.maximum(X["position_" + BO], X["position_" + GO])
    X["high"] = np.minimum(X["position_" + BO], X["position_" + GO])
    for title, bank in [("H", H), ("D", D)]:
        for key, val in bank.items():
            y = val[ix] if val.ndim == 1 else val
            X[title + "_" + key] = y
            X[title + "_gap_" + key] = y - y.max(1)[:, None]
            if key in (
                "broad",
                "patent",
                "paper",
                "adaptive",
                "support",
                "best",
                "first",
                "head",
                "recorded",
                "measured",
            ):
                X[title + "_dev_" + key] = y - b
    X["activity_mass"] = X["H_selectivity"] + X["H_observation"]
    X["expected"] = log_expit(X["D_measured"]) + X["D_recorded"]
    X["mix"] = 0.50 * X["H_broad"] + 0.35 * X["H_adaptive"] + 0.15 * X["H_paper"]
    X["local"] = (p + 0.65 * l) * X["H_selectivity"]
    X["joint"] = X["H_observation"] - X["D_recorded"]
    X["divergence"] = X["mix"] - X["expected"]
    return X


@lru_cache(maxsize=1)
def shared():
    return graph.structural(), graph.empirical()


@lru_cache(maxsize=2)
def relations(era):
    older, cmp = shared()
    wide = graph.historical(era)
    m = {k: v for k, v in older.items()}
    for key in ("activity", "seen", "success", "sign"):
        a = cmp[key]
        b = wide[key]
        if key in ("activity", "seen"):
            m[key] = np.maximum(a, b)
        else:
            m[key] = 0.5 * (a + b)
    m["family"] = 0.55 * m["fold"] + 0.30 * m["homo"] + 0.15 * m["function"]
    m["excess"] = m["activity"] - 0.62 * m["seen"]
    m["credible"] = np.minimum(1.0, 2.1 * m["seen"]) * (
        0.63 * m["success"] + 0.37 * m["sign"]
    )
    return m


def attention(X, t, era, shuffle=False):
    # Edge direction is donor -> prospective recipient. Withhold each candidate's own vote.
    R = relations(era)
    U = graph.global_to_shared[t]
    assert U.min() >= 0
    if shuffle:
        rng = np.random.default_rng(303591)
        U = rng.permutation(graph.T)[U]
    streams = {
        "above": softmax(X["front"] * 1.06, axis=1),
        "within": softmax(X["budget"] * 0.55, axis=1),
        "choice": softmax(
            X["H_observation"] * 0.78 + log_expit(X["D_measured"]) * 1.30, axis=1
        ),
        "weak": softmax(X["D_recorded"] * 0.68 + log_expit(-X["D_measured"]), axis=1),
        "network": softmax(X["H_broad"] * 0.83, axis=1),
        "general": softmax(X["H_patent"] * 0.83, axis=1),
    }
    streams = {k: a.astype("f") for k, a in streams.items()}
    x = {}
    for i in range(0, len(t), 512):
        sl = slice(i, min(i + 512, len(t)))
        T = U[sl]
        n = T.shape[1]
        h = np.arange(n)
        for k in R:
            a = R[k][T[:, None, :], T[:, :, None]].copy()
            a[:, h, h] = 0.0

            def put(key, z):
                name = "edge_" + k + "_" + key
                if name not in x:
                    x[name] = np.zeros(t.shape, "f")
                x[name][sl] = z

            put("peak", a.max(2))
            for key, v in streams.items():
                if key in ("network", "general") and k not in (
                    "family",
                    "activity",
                    "seen",
                    "credible",
                ):
                    continue
                w = v[sl]
                z = np.einsum("ijt,it->ij", a, w)
                put(key, z)
                if key == "above":
                    put("leave", z / (1.0 - w).clip(0.012))
                    put(
                        "single",
                        a[np.arange(len(T))[:, None], h[None, :], w.argmax(1)[:, None]],
                    )
    x["edge_advantage"] = x["edge_activity_above"] - x["edge_seen_above"]
    x["edge_conflict"] = x["edge_family_above"] * x["edge_credible_above"]
    x["edge_depart"] = x["edge_activity_network"] - x["edge_activity_general"]
    x["edge_weakness"] = x["edge_credible_choice"] - x["edge_credible_weak"]
    return x


def dev(v, ix, m):
    co = history_rows(v["t"][ix], v["q"][ix])

    def get(path):
        return read(path / "pred.npz")["score"][ix]

    H = {k: get(BOT / k) for k in BHEADS}
    D = {k: get(DEC / "stacked" / k) for k in DHEADS}
    return bottom(v, ix, m, sourcep(), co, H, D)


def appear(X, t, shuffled=False):
    y = {}
    for i, j, era in [(0, 18324, "all"), (18324, len(t), "early")]:
        a = attention({k: v[i:j] for k, v in X.items()}, t[i:j], era, shuffled)
        for k, b in a.items():
            if k not in y:
                y[k] = np.empty(t.shape, "f")
            y[k][i:j] = b
    return y


def matrix(x, which):
    out = np.empty((next(iter(x.values())).size, len(which)), "f")
    for j, k in enumerate(which):
        out[:, j] = x[k].ravel()
    assert np.isfinite(out).all()
    return out


def mfilter(N, tag):
    if "empty" in tag:
        return [k for k in N if not k.startswith("edge_")]
    if "obs" in tag:
        return [k for k in N if not k.startswith("edge_") or k.startswith("edge_seen")]
    if "structure" in tag:
        return [
            k
            for k in N
            if not k.startswith("edge_")
            or k.split("_")[1] in ("family", "homo", "fold", "function", "pathway")
        ]
    return N


def train(v, y, t, ix, X, tag, fold, classq, out):
    name = out / tag
    cfg = params(831551)
    cfg.update(
        learning_rate=0.055,
        feature_fraction=0.38,
        max_depth=4,
        min_data_in_leaf=71,
        num_leaves=9,
        max_bin=48,
        lambda_l1=0.12,
        lambda_l2=7.0,
        num_threads=int(os.getenv("NT15", 2)),
        objective="binary",
        min_gain_to_split=0.23,
    )
    a = X["budget"]
    b = X["front"]
    q = v["q"][ix]
    truth, w, n, rare, nlow = targets(v["q"], v["t"], t)
    truth = truth[ix]
    w = w[ix]
    rare = rare[ix]
    src = classq[q]
    order = tag.startswith("front") or tag.startswith("debate")
    init = b if order else a
    g = False
    it = 90
    weights = (
        np.where(src == 2, 2.7, np.where(src == 0, 1.0, 3.4)) / n[q].clip(1) ** 0.65
    )
    target = truth
    keep = n[q] > 0
    if tag.startswith("front"):
        keep &= X["rank"] < 10
        weights *= np.where(w > 0, 1.8, 1.0)
    elif tag.startswith("debate"):
        it = 120
        g = True
        init = None
        keep &= X["rank"] < 15
        cfg.update(objective="lambdarank", lambdarank_truncation_level=3)
    elif tag.startswith("screen"):
        keep = (truth + w) > 0
        init = X["H_selectivity"]
        it = 77
        cfg.update(num_leaves=7, min_data_in_leaf=23)
    elif tag.startswith("panel"):
        keep = src != 2
        target = np.maximum(w, truth)
        it = 89
        init = X["D_recorded"]
    else:
        weights *= np.where(w, 1.8, 1.0) * np.where(rare, 1.45, 1.0)
        if tag.startswith("last"):
            keep &= X["rank"] >= 4
    names = mfilter(list(X), tag)
    fp = name / "config.json"
    if not fp.exists():
        fp.write_text(json.dumps(dict(params=cfg, names=names, steps=it, tag=tag)))
    delta = np.zeros(len(y), "f")
    for j in range(4):
        ck = name / f"fold{j}.lgb"
        if ck.exists():
            model = lgb.Booster(model_file=str(ck))
        else:
            ok = (fold != j)[:, None] & keep
            val = np.flatnonzero(ok)
            M = np.empty((len(val), len(names)), "f")
            for i, k in enumerate(names):
                M[:, i] = X[k].ravel()[val]
            ng = np.bincount(q[ok])
            ng = ng[ng > 0]
            ds = lgb.Dataset(
                M,
                label=target[ok],
                weight=weights[ok],
                init_score=None if init is None else init[ok],
                group=ng if g else None,
                feature_name=names,
                params=cfg,
            )
            model = lgb.train(cfg, ds, it)
            tmp = ck.with_suffix(".part")
            model.save_model(str(tmp))
            tmp.rename(ck)
            del ds, M
            gc.collect()
        te = np.where(fold == j)[0]
        for a0 in range(0, len(te), 900):
            sub = te[a0 : a0 + 900]
            M = matrix({k: X[k][sub] for k in names}, names)
            inc = model.predict(M, num_threads=cfg["num_threads"], raw_score=True)
            if g:
                inc -= b[sub].ravel()
            delta[ix[sub].ravel()] = inc
            del M
    if not (name / "delta.npz").exists():
        persist(name / "delta.npz", delta=delta[ix])
    return delta
