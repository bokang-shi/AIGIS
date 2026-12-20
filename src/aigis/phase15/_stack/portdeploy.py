"""Deploy the two preselected AIGIS models with static, molecular and B-only controls."""

from . import directheads
from . import publicfit as pf
from ._location import SUPPLEMENT
from .portable_select import PUBLIC
from .portable_select import broad0
from .portable_select import direct
from .portable_select import features0
from .portbank import KIND
from .portbank import R
from .portbank import logp
from .portbank import neural
from .portbank import observations
from .portbank import read0
from .portbank import rows
from .portmix import default
from .portmix import estimate0
from .portmix import matrix0
from .portmix import trees0
from .portprefs import PAIR
from .portprefs import descriptors
from functools import lru_cache
import json
import numpy as np

RECIPE = SUPPLEMENT / "locked_portable.json"

NAMES = ("cb", "expanded", "fastdecision")


@lru_cache(None)
def decision():
    return {
        n: np.array(d["coef"], "f")
        for n, d in json.loads(RECIPE.read_text())["prechosen"].items()
    }


@lru_cache(None)
def gatecoef():
    return np.load(R / "regime/combined/all.npz")["b"]


def applygate(five):
    a = np.unpackbits(five, axis=-1).astype("f")
    a /= np.sqrt(a.sum(2, keepdims=True).clip(1) * 5)
    b = gatecoef()
    return (a.reshape(len(a), -1) @ b[1:] + b[0]).astype("f")


@lru_cache(None)
def packed(k, axis):
    fit = read0(PAIR / (k + "_" + axis + ".npz"))
    model = {"full": "full_0.5_1", "global": "global_0.12_5"}[axis]
    assert fit["holds"][-1] == "all"
    return fit["coeff"][-1, list(fit["models"]).index(model)], fit["fields"]


@lru_cache(None)
def trees(k, fields):
    return trees0(k, default(), np.array(fields))


def infer(k, cols, a, heads, gate):
    def contrast(axis):
        w, keys = packed(k, axis)
        d, e = descriptors(k, a, cols, axis)
        assert np.array_equal(keys, e)
        return d @ w

    u = estimate0(trees(k, tuple(cols)), a)
    x, c = matrix0(u, a, cols, gate)
    z = features0(x, a, cols, contrast("global"), contrast("full"), heads)
    return z, c.astype("f")


def scatter(a, ii, base):
    p = logp(base)
    p = p - p.max(1, keepdims=True) + a.min(1, keepdims=True) - 1.0
    np.put_along_axis(p, ii, a, axis=1)
    return p


def table0(five, raw, broad, hits):
    scores = {}
    for n in PUBLIC:
        scores["broad_" + n] = broad[n]
    gate = applygate(five)
    for k in KIND:
        ik = "cb" if k == "cb" else "expanded"
        s = neural(raw[ik], observations(k, False))["avg"]
        scores["cb_replay" if k == "cb" else "rc6_replay"] = s
        ii, cols, values, _ = rows(
            k, False, raw, hits, np.empty(0, int), np.empty(0, int)
        )
        take = lambda v: np.take_along_axis(v, ii, axis=1)
        z, c = infer(k, cols, values, {n: take(u) for n, u in broad.items()}, gate)
        for n in ["aigis_" + k, "fixed_" + k]:
            res = direct(z, c, decision()[n])
            scores[n] = scatter(res, ii, s)
        ix = list(cols)
        peak = values[..., ix.index("l_any")]
        local = values[..., ix.index("l_sharp")]
        scores[k + "_local"] = scatter(peak + 1.0e-5 * local, ii, s)
        scores["exact_" + k] = scatter(
            direct(z, c, decision()["aigis_" + k]) + 100.0 * (peak >= 0.99999), ii, s
        )
    assert all(np.isfinite(x).all() for x in scores.values())
    return scores


def neuralnet():
    import torch

    m = directheads.Multi(NAMES)
    aux = {n: pf.recover("B", n, 8251, "best") for n in PUBLIC}

    def run(five):
        with torch.no_grad():
            uk = m.raw(five)
            v = {}
            for n, (model, z) in aux.items():
                y = pf.inference(
                    model, pf.ten(five), z["options"]["n"], z["options"]["scale"]
                )
                v[n] = broad0(y, n)
            return uk, v

    return run
