"""A paired decision at the front or at the admission boundary."""

from . import graph15 as graph
from .base15 import K
from .context15 import relations
from .coords15 import persist
from .heads15 import params
from scipy.special import expit
import gc
import json
import lightgbm as lgb
import numpy as np
import os

DU = K / "duels"

RAW = "budget front support rank method position_wide_rank position_aigis_expand position_wide_deep position_expand_local gap_experts H_adaptive H_patent H_paper H_broad H_head H_support H_coverage H_priority H_observation H_selectivity H_rank H_protect D_front D_first D_best D_weak D_select D_ramp D_focus D_recorded D_measured expected activity_mass divergence biological risk positive layer neural".split()

HTTP = "budget front support rank position_wide_rank position_aigis_expand H_broad H_adaptive H_head H_observation H_selectivity D_best D_weak D_measured D_recorded biological risk positive layer".split()


def packbase(v, ix, X, t, p, B, M, H, co, early, nets):
    q = v["q"][ix]
    F = {k: X[k] for k in RAW if k in X}
    F.update(
        biological=B[ix, 0],
        risk=B[ix, 3],
        positive=B[ix, 2],
        layer=M["last"],
        neural=nets["complete"][:, :, 1],
    )
    assert set(F) == set(RAW)
    G = {
        k: X[k][:, 0]
        for k in [
            "patent",
            "literature",
            "public",
            "gap1",
            "gap10",
            "closestW",
            "closestB",
            "closestC",
            "closestP23",
            "cutoff",
        ]
        if k in X
    }
    G["commit"] = (
        np.sort(X["front"], axis=1)[:, -1] - np.sort(X["front"], axis=1)[:, -2]
    )
    G["margin"] = X["budget"][:, 9] - X["budget"][:, 10]
    G["diversity"] = (X["front"] > X["front"].max(1, keepdims=True) - 1.8).sum(1)
    G["centroid"] = X["front"].std(1)
    G["effort"] = B[ix, 0].max(1)
    # Additional within-set evidence, without absolute receptor or molecule IDs.
    F["moment"] = nets["entry"][:, :, 0] - X["budget"]
    F["priority"] = nets["first"][:, :, 1] - X["front"]
    F["estimate"] = nets["respond"][:, :, 2]
    F["select"] = M["screen"]
    F["hurdle"] = M["panel"]
    F["cross"] = H["complement"][ix]
    return (
        {k: u.astype("f", copy=False) for k, u in F.items()},
        {k: u.astype("f", copy=False) for k, u in G.items()},
        graph.global_to_shared[t[ix]],
        early,
    )


def pairs(inputs, rows, j, k, flip=False):
    F, G, T, early = inputs
    X = {}
    h = T[rows, j]
    b = T[rows, k]
    if flip:
        j, k = k, j
        h, b = b, h
    for key, z in G.items():
        X["query_" + key] = z[rows]
    for key, z in F.items():
        a = z[rows, j]
        v = z[rows, k]
        X["delta_" + key] = a - v
        if key in HTTP:
            X["level_" + key] = a + v
            X["spread_" + key] = np.abs(a - v)
    # Keep co-measurement and response, including direction-specific preference, as distinct matrices.
    if np.any(early[rows]):
        lo = relations("early")
    hi = relations("all")
    for key in (
        "fold",
        "homo",
        "function",
        "pathway",
        "activity",
        "seen",
        "sign",
        "success",
    ):
        y = hi[key][b, h]
        if np.any(early[rows]):
            e = early[rows]
            y[e] = lo[key][b[e], h[e]]
        X["bio_" + key] = y
        if key in ("success", "sign"):
            z = hi[key][h, b]
            if np.any(early[rows]):
                z[e] = lo[key][h[e], b[e]]
            X["reverse_" + key] = z
            X["contrast_" + key] = y - z
    Z = np.column_stack(list(X.values())).astype("f", copy=False)
    return Z, list(X)


def span(inputs, arm):
    score = inputs[0]["budget" if arm.startswith("admit") else "front"]
    rank = np.argsort(-score, axis=1, kind="stable")
    if arm.startswith("admit"):
        start = 3
        stop = 22
        refs = [8, 10]
    elif arm.startswith("short"):
        start = 0
        stop = 6
        refs = [0, 1, 2]
    else:
        start = 0
        stop = 10
        refs = [0, 1]
    return rank, start, stop, refs


def fit_examples(inputs, arm, y, w, n, c):
    rank, start, stop, refs = span(inputs, arm)
    rows, ix, j = np.where(
        y[:, :, None] > y[np.arange(len(y))[:, None], rank[:, start:stop]][:, None, :]
    )
    k = rank[rows, j + start]
    if arm.startswith("admit"):
        keep = np.isin(np.arange(32)[ix], np.arange(3, 29))
    else:
        keep = (
            inputs[0]["front"][rows, ix]
            >= np.take_along_axis(inputs[0]["front"], rank[:, [13]], axis=1).ravel()[
                rows
            ]
        )
    if arm.startswith("measured"):
        keep = w[rows, k] > 0
    rows = rows[keep]
    ix = ix[keep]
    k = k[keep]
    freq = np.bincount(rows, minlength=len(y))
    V, N = pairs(inputs, rows, ix, k)
    A, M = pairs(inputs, rows, ix, k, True)
    assert N == M
    wt = (
        np.where(c[rows] == 2, 3.0, np.where(c[rows] == 1, 2.9, 1.0))
        / freq[rows].clip(1) ** 0.67
    )
    val = V[:, N.index("delta_budget" if arm.startswith("admit") else "delta_front")]
    if arm.endswith("hard"):
        wt *= np.where(w[rows, k], 2.9, 1.0) * (0.12 + expit(2.5 - np.abs(val)))
    if arm.endswith("ordinary"):
        val *= 0.0
    if arm.endswith("edge"):
        wt *= np.where(w[rows, k], 1.8, 1.0) * np.where(np.abs(val) < 1.0, 1.6, 0.94)
    X = np.vstack((V, A))
    u = np.r_[wt, wt]
    z = np.r_[val, -val]
    return (X, N, u / u.mean(), z, np.r_[rows, rows], np.repeat([1, 0], len(V)))


def compare(inputs, mode, ids, models, nt, engine=None):
    F = inputs[0]
    order, start, stop, refs = span(inputs, mode)
    slots = order[ids, start:stop]
    z = np.zeros(slots.shape, "f")
    for r in refs:
        for k in range(0, len(ids), 1800):
            sel = slice(k, k + 1800)
            q = ids[sel]
            ix = slots[sel]
            a = np.repeat(q, ix.shape[1])
            b = np.repeat(order[q, r], ix.shape[1])
            j = ix.ravel()
            values = []
            for sense in (False, True):
                X, N = pairs(inputs, a, j, b, sense)
                if engine is None:
                    y = np.mean(
                        [m.predict(X, raw_score=True, num_threads=nt) for m in models],
                        axis=0,
                    )
                else:
                    y = engine(X, N)
                values.append(y)
            z[sel] += (
                (0.5 * (values[0] - values[1]) / len(refs))
                .reshape(ix.shape)
                .astype("f")
            )
    out = np.zeros((len(ids), 32), "f")
    out[np.arange(len(ids))[:, None], slots] = z
    return out


def fit(inputs, mode, y, w, n, c, fold, outdir):
    directory = outdir / mode
    cfg = params(77036 + sum(map(ord, mode)))
    nt = int(os.getenv("NT15", 3))
    cfg.update(
        objective="binary",
        learning_rate=0.060,
        max_depth=4,
        num_leaves=9,
        lambda_l1=0.39,
        lambda_l2=7.5,
        max_bin=60,
        min_data_in_leaf=61,
        feature_fraction=0.50,
        num_threads=nt,
        min_gain_to_split=0.22,
    )
    steps = 128 if mode.endswith("ordinary") else 86
    if mode.startswith("measured"):
        cfg.update(num_leaves=6, min_data_in_leaf=34, lambda_l2=12.0)
    data, names, wt, initial, rows, label = fit_examples(inputs, mode, y, w, n, c)
    print("fit", mode, data.shape, len(np.unique(rows)), flush=True)
    out = np.zeros(y.shape, "f")
    fp = directory / "config.json"
    if not fp.exists():
        fp.write_text(json.dumps(dict(cfg=cfg, steps=steps, mode=mode, names=names)))
    for j in range(4):
        path = directory / f"fold{j}.lgb"
        if not path.exists():
            keep = fold[rows] != j
            ds = lgb.Dataset(
                data[keep],
                label=label[keep],
                weight=wt[keep],
                init_score=initial[keep],
                feature_name=names,
                params=cfg,
            )
            model = lgb.train(cfg, ds, steps)
            model.save_model(str(path))
            del ds
            gc.collect()
        else:
            model = lgb.Booster(model_file=str(path))
        ids = np.flatnonzero(fold == j)
        out[ids] = compare(inputs, mode, ids, [model], nt)
        print("held", mode, j, np.round(np.quantile(out[ids], [0.01, 0.99]), 4))
    if not (directory / "pred.npz").exists():
        persist(directory / "pred.npz", delta=out)
    return out
