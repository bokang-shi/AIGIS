"""Produce individual candidate covariates for the larger union. Feature calculation is shared at prediction time."""

from .base15 import K
from .bridge14 import layout
from .combine import BN
from .combine import BO
from .combine import GN
from .combine import GO
from .near15 import FN
from .space14 import W
from .space14 import ax
from .space14 import common
from .space14 import read
from functools import lru_cache
import json
import numpy as np
import pandas as pd

PVIEW = K / "cache"


def subtype(m, q, t, early):
    n = len(m[GO])
    v = np.zeros((n, 2637), "i2")
    a = {}
    for k in BN + GN:
        v.fill(54)
        v[np.arange(n)[:, None], m[k]] = np.arange(1, 1 + m[k].shape[1])
        a[k] = v[q, t].astype("f")
        if k in (GO, "wide_deep", "expand_local", "aigis_cb"):
            a["share_" + k] = (v[np.arange(n)[:, None], m[BO][:, :10]] <= 10).sum(1)[q]
    for k in ("distW", "distC", "distP23", "distB"):
        a[k] = m[k][q]
    a["inter3"] = (m[BO][:, :3, None] == m[GO][:, None, :3]).sum((1, 2))[q]
    a["series"] = np.maximum(a["distC"], a["distB"]) - a["distW"]
    a["expanded"] = a["distP23"] - a["distW"]
    a["prior"] = np.log1p(history(early)[t])
    for tag, names in [("W", BN), ("G", GN)]:
        r = np.stack([a[s] for s in names], 1)
        a[tag + "_mean"] = np.mean(1.0 / (1.0 + r), 1)
        a[tag + "_confirmed"] = (r <= 10).sum(1)
        a[tag + "_noise"] = np.log(r).std(1)
        a[tag + "_min"] = r.min(1)
        a[tag + "_median"] = np.median(r, 1)
    a["veto"] = a["G_mean"] - a["W_mean"]
    a["total"] = a["W_mean"] + a["G_mean"]
    a["best"] = np.minimum(a[BO], a[GO])
    a["prior_odds"] = np.log(a[BO] / a[GO])
    a["consensus"] = 1 / (0.5 + a[BO]) + 1 / (0.5 + a[GO])
    a["gap_local"] = np.log(a["expand_local"] / a["wide_hybrid"])
    return a


@lru_cache(None)
def history(early):
    if not early:
        return common()
    a = np.load(W / "early/links.npz")["active"]
    b = pd.Index(np.load(W / "table.npz")["ids"]).get_indexer(ax.target)
    return np.where(b >= 0, a[b], 0)


def aggregate(q, x, base, raw, special, graph):
    off = layout(q)[0]
    fields = base.copy()
    for k, v in raw.items():
        for name in [
            "peak",
            "diffuse",
            "exclusive",
            "reciprocal",
            "alone",
            "count",
            "wsharp",
            "odds",
            "opposition",
            "reverse",
            "weak",
            "wdiff",
        ]:
            if k == "B" and name in [
                "weak",
                "wsharp",
                "odds",
                "opposition",
                "reverse",
                "wdiff",
            ]:
                continue
            if k == "M" and name not in ["peak", "diffuse", "count", "weak"]:
                continue
            if name == "odds":
                val = np.log((v[:, 1] + 0.006) / (v[:, 14] + 0.006))
            else:
                val = v[:, FN.index(name)]
            fields[k + "_" + name] = val
        fields[k + "_deficit"] = v[:, 0] - np.maximum.reduceat(v[:, 0], off)[q]
    for name in ["peak", "diffuse", "exclusive"]:
        h = np.stack([fields[k + "_" + name] for k in ["W", "B", "C", "P23"]])
        fields["max_" + name] = h.max(0)
        fields["other_" + name] = h.sum(0) - h.max(0)
        fields["votes_" + name] = (
            (h > 0) & (h == np.maximum.reduceat(h, off, axis=1)[:, q])
        ).sum(0)
        fields["displace_" + name] = h[1:].max(0) - h[0]
    for name, v in special.items():
        if name in [
            "weakRel",
            "pubRel",
            "specificRel",
            "reliableRel",
            "selectRel",
            "peakRel",
            "morganRel",
        ]:
            continue
        fields["full_" + name] = v
    if graph:
        for key, v in graph.items():
            fields["graph_" + key] = v
    return fields


def view(m, q, x, early, raw, sp, extra=None):
    a = aggregate(q, x, subtype(m, q, x, early), raw, sp, extra)
    v = np.stack([a[k].astype("f", copy=False) for k in a], axis=1)
    assert np.isfinite(v).all()
    return v, list(a)


def viewdata(graph=False):
    labels = read(K / "pool.npz", ["q", "t", "head"])
    files = json.loads((PVIEW / "index.json").read_text())
    v = None
    for name in files:
        d = read(PVIEW / name)
        if v is None:
            cols = d["names"].tolist()
            v = np.empty((len(labels["q"]), len(cols)), "f")
        assert d["names"].tolist() == cols
        v[d["lo"] : d["hi"]] = d["x"]
    if graph:
        z = read(K / "arbitrary_graph.npz")
        assert np.array_equal(z["q"], labels["q"]) and np.array_equal(
            z["t"], labels["t"]
        )
        cols = cols + ["graph_" + k for k in z["names"].tolist()]
        v = np.c_[v, z["x"]]
    return v, cols, labels
