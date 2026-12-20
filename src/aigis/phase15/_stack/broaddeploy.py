"""Apply frozen broad models. Does not open benchmark labels."""

from .broadbank import PUB
from .broadbank import T
from .broadbank import both
from .broadeval import controls
from .broadfields import loadbank
from .broadlearn import forecast
from .broadlearn import root
from .broadselect import LOCK
from .broadselect import assemble
from .growth import supported
from .listnet import predict as infer_sets
from .listnet import restore
from .portbank import O
from .studywide import additional
import json
import lightgbm as lgb
import numpy as np
import pandas as pd


def prepare():
    rules = json.loads(LOCK.read_text())
    networks = loadbank("all", rules["nets"])
    trees = {}
    for k in rules["models"]:
        trees[k] = lgb.Booster(model_file=str(root(rules["cache"]) / f"model_{k}.lgb"))
    sets = {key: restore(PUB / "sets" / (key + ".pt")) for key in rules.get("sets", [])}
    return rules, networks, trees, both("all"), sets


def score0(x, names, trees, rules, nt, idx=None, sets=None, era="all", support=None):
    assert names == rules["fields"]
    v = {k: x[:, :, i] for i, k in enumerate(names)}
    estimates = {
        "neural": np.log(v["neural"].clip(1.0e-20)),
        "hybrid": np.log(v["knn_hybrid"].clip(1.0e-20)),
    }
    joint = None
    for stem, m in trees.items():
        n, _, k = stem.split("_")
        if supported(n):
            if joint is None:
                delta, extras = additional(era, support[0], idx, support[1])
                joint = np.concatenate([x, delta], 2)
                extra_names = list(names) + extras
            estimates[stem] = forecast(m, n, joint, extra_names, [int(k)], nt)[0]
        else:
            estimates[stem] = forecast(m, n, x, names, [int(k)], nt)[0]
    if sets:
        estimates.update(infer_sets(era, sets, idx, x, names))
    static = controls(v)[rules["fixed_method"]]
    products = dict(
        deep=v["neural"], local=v["knn_local"], hybrid=v["knn_hybrid"], fixed=static
    )
    for key, form in rules["forms"].items():
        products[key] = assemble(estimates, form["terms"], form["weights"])
    assert all(np.isfinite(v).all() for v in products.values())
    return products


def masks(ids, count):
    p = pd.read_table(O / "ppb36/axes.tsv")
    assert np.array_equal(p.t, np.arange(len(p)))
    t = pd.Index(p.target).get_indexer(ids)
    f = t >= 0
    valid = count > 0
    axes = {}
    for name in ["all", "supported", "ppb3", "both"]:
        if name in ("all", "supported"):
            a = np.arange(T)
            loc = np.arange(T)
            if name == "supported":
                a = loc = np.flatnonzero(valid)
        else:
            a = np.flatnonzero(f & p[name].values[t])
            loc = t[a]
            assert len(a) == int(p[name].sum())
        axes[name] = (a, loc)
    return axes


def orderbank(candidates0, sbase, values, axes, valid, he, keep=30):
    # Sort the 80 nominees by each learned score, then append the original hybrid order.
    # After restriction to a smaller vocabulary this supplies missing tail positions.
    n = len(values["fixed"])
    rows = np.arange(n)[:, None]
    out = {}
    for axis, (a, loc) in axes.items():
        # Exclude proteins with no active training example in this reconstitution.
        u = valid[a]
        a = a[u]
        loc = loc[u]
        raw = sbase[:, a]
        g = np.argpartition(-raw, keep - 1, axis=1)[:, :keep]
        g = g[rows, np.lexsort((a[g], -raw[rows, g]), axis=1)]
        map0 = np.full(T, -1, "i4")
        map0[a] = np.arange(len(a))
        ci = map0[candidates0]
        known = ci >= 0
        # At a tied score the 80-way partition and subset partition may break a tie
        # differently. Keep every nominee and skip those exact IDs when filling.
        nhit = np.minimum(keep, known.sum(1))
        gmask = np.arange(keep)[None, :] >= nhit[:, None]
        short = np.flatnonzero(nhit < keep)
        if len(short):
            present = (g[short, :, None] == ci[short, None, :]).any(2)
            clash = (present & gmask[short]).any(1)
            if np.any(clash):
                print("skip repeated tail IDs", axis, short[clash].tolist())
                gmask[short[clash]] = ~present[clash]
        for k, z in values.items():
            if axis in ("joint", "cmt35", "super", "tn") and k != "rank":
                continue
            rank = np.argsort(-z, axis=1, kind="stable")
            u = ci[rows, rank]
            # Only rows with under 30 retained candidates require a fallback.
            fill = np.concatenate([u, g], axis=1)
            good = np.concatenate([u >= 0, gmask], 1)
            good &= np.cumsum(good, 1) <= keep
            top = loc[fill[good].reshape(n, keep)].astype("i2")
            assert np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
            out["wide_" + k + "__" + axis] = top
            if he and axis == "all":
                rest = np.argsort(-raw, axis=1, kind="stable")
                # Ranks after the candidate list follow the original hybrid proposal order.
                assert np.all(known)
                taken = np.zeros(raw.shape, bool)
                taken[rows, u] = True
                rest = rest[~taken[rows, rest]].reshape(n, -1)
                full = loc[np.concatenate([u, rest], 1)]
                assert np.array_equal(top, full[:, :keep])
                scores = np.full((n, T), -np.inf, "f")
                scores[rows, full] = 1.0 / np.arange(1, 1 + full.shape[1])
                out["he_wide_" + k] = scores
    return out
