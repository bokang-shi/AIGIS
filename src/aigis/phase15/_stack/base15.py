"""Strict out-of-group experiments on historical 23 and source-shift development only."""

from ._location import PH15
from .bridge14 import layout
from .bridge14 import roles
from .combine import BN
from .combine import BO
from .combine import GN
from .combine import GO
from .combine import gethits
from .routes import input_data
from .space14 import D0
from .space14 import common
from .space14 import read
import numpy as np


def save(path, **values):
    from .coords15 import persist

    persist(path, **values)


K = PH15 / "fusion"


def rival(u, q, x):
    off, j = layout(q)

    def gaps(n):
        s = u[n]
        return s - np.minimum.reduceat(s, off)[q]

    wh, gh = u["wide_hybrid"], u["expand_local"]
    c = u["prior"]
    b, g = u[BO], u[GO]
    ii = {
        "g_support": np.maximum.reduce([u["distC"], u["distB"], u["distP23"]]),
        "direction": (g <= 2) * 1.0 - (b <= 2),
        "deep_local": np.log((wh + 1) / (u["wide_deep"] + 1)),
        "replicate": np.log((u["rc6_replay"] + 1) / (g + 1)),
        "source_local": np.log((wh + 1) / (gh + 1)),
        "agree": 1 / np.sqrt((wh + 1) * (gh + 1)),
        "bridge_witness": np.minimum(g, gh) / np.maximum(g, gh),
        "availability": np.minimum(b, g) / np.maximum(b, g),
        "both3": ((b <= 3) & (g <= 3)) * 1.0,
        "onlyB": ((b <= 3) & (g > 10)) * 1.0,
        "onlyG": ((g <= 3) & (b > 10)) * 1.0,
        "patch": np.minimum(gh, wh),
    }
    for key, a in [("bl", b), ("gl", g), ("ll", gh), ("wl", wh)]:
        idx = off + np.argmax(
            np.where(
                np.arange(36)[None, :] < np.diff(np.r_[off, len(x)])[:, None],
                -a[np.minimum(len(a) - 1, off[:, None] + np.arange(36)[None, :])],
                -1e8,
            ),
            axis=1,
        )
        for k, v in [
            ("density", c),
            ("chem", ii["source_local"]),
            ("parents", u["parent_gap"]),
        ]:
            ii[key + k] = v - v[idx][q]
        ii[key + "wins"] = (a == 1) * 1.0
        ii[key + "parent"] = np.log(b[idx][q] / g[idx][q])
    for k, n in [("W", BN), ("G", GN)]:
        rr = np.stack([np.log(u[i]) for i in n])
        ii[k + "_loge"] = rr.mean(0)
        ii[k + "_vlog"] = rr.std(0)
        ii[k + "_n1"] = (rr == 0).sum(0)
        for name in ["mean", "var", "confirmed"]:
            f = u[k + "_" + name]
            ii[k + "peak_" + name] = np.maximum.reduceat(f, off)[q] - f
    return {k: np.asarray(v, "f") for k, v in ii.items()}


def basic():
    m, t = input_data()
    r = read(D0 / "oof_series.npz", ["q", "t", "folds"])
    q, x, u = roles(m)
    assert np.array_equal(q, r["q"]) and np.array_equal(x, r["t"])
    return m, t, r["folds"], q, x, u


def classes(t):
    return np.array([["late", "article", "public_dev"].index(s) for s in t["origin"]])


def targets(q, x, t):
    y = gethits(t["y"], q, x)
    w = gethits(t["w"], q, x)
    cnt = np.diff(t["y"].indptr)
    rare = (common() >= 6) & (common() <= 25)
    yc = t["y"].multiply(rare).tocsr()
    yc.eliminate_zeros()
    return y, w, cnt, rare[x], np.diff(yc.indptr)
