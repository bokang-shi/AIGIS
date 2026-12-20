"""Query-conditioned residual ranking on full observed candidate evidence; no target IDs as covariates."""

from .base15 import K
from .base15 import classes
from .base15 import targets
from .combine import BO
from .combine import GO
from .coords15 import persist
from .extension15 import layout_extend
from .heads15 import params
from .hybrid15 import chunks
from .routes import input_data
from .space14 import D0
from .space14 import read
from scipy.special import expit
import gc
import json
import lightgbm as lgb
import numpy as np
import time

BOT = K / "boost"


def arrange(lab, source):
    q, t = lab["q"], lab["t"]
    j = source["ix"]
    assert (
        len(q) == source["n"]
        and np.array_equal(q[j], source["q"])
        and np.array_equal(t[j], source["t"])
    )
    return j, source["x"], source["names"].tolist()


def fullchunks(lab):
    j, x, ns = arrange(lab, read(K.parent / "biological/hybrid_cal.npz"))
    for sl, v, n in chunks(lab):
        f = np.zeros((len(v), len(ns)), "f")
        g = slice(*np.searchsorted(j, [sl.start, sl.stop]))
        f[j[g] - sl.start] = x[g]
        yield sl, np.column_stack([v, f]), n + ns


def signals(lab):
    V = None
    for sl, z, n in fullchunks(lab):
        if V is None:
            V = np.empty((len(lab["q"]), len(n)), dtype=np.float32)
            names = n
        assert names == n
        V[sl] = z
    return V, names


def initial(arm, get):
    a, b = get(BO), get(GO)
    p = np.log(np.maximum(1, a))
    g = np.log(np.maximum(1, b))
    base = np.logaddexp(-1.46 * p, -1.4 * g) - 1.42
    gate = expit(
        4.0 * (get("distP23") - get("distW"))
        + 1.8 * (get("distB") - get("distW"))
        + 0.2
    )
    if arm == "adaptive":
        cp = get("CPdelta")
        w = get("wideg_delta")
        gap0 = np.clip((cp + 5.0) * 0.19, -1.4, 1.4)
        gap1 = np.clip((w + 5.0) * 0.19, -1.4, 1.4)
        # weak-only corrections are focal; nearby negative activity is a stronger signal than remote positive inference.
        effect = np.maximum(-3.0, np.minimum(0.0, get("ligand_evidence32") + np.log(2)))
        return base + 0.50 * (gate * gap0 + (1.0 - gate) * gap1) + 0.55 * gate * effect
    if arm == "coverage":
        return base - 0.5
    if arm == "horizon":
        return np.logaddexp(-1.65 * p, -1.43 * g - 0.45) - 1.18
    if arm == "protect":
        return base
    if arm == "complement":
        return -1.8 + 0.86 * base + 0.28 * get("respond")
    if arm == "support":
        return base
    return None


class Rows(lgb.Sequence):
    batch_size = 12288

    def __init__(self, v, i):
        self.v, self.i = v, i

    def __len__(self):
        return len(self.i)

    def __getitem__(self, j):
        a = self.v[self.i[j]]
        return a.astype("d") if a.ndim == 1 else np.ascontiguousarray(a)


def setup(arm, arr, lab, y, w, cnt, cl, r):
    q = lab["q"]
    c = cl[q]
    h = lab["head"]
    cfg = params(351 + int(sum(ord(x) for x in arm)))
    cfg.update(
        learning_rate=0.06,
        max_bin=52,
        num_leaves=18,
        max_depth=6,
        feature_fraction=0.62,
        bin_construct_sample_cnt=62000,
        feature_pre_filter=False,
    )
    steps = 155
    wt = np.select([c == 1, c == 2], [3.65, 3.4], default=1.0) / cnt[q].clip(1) ** 0.57
    base = initial(arm, arr)
    want = cnt[q] > 0
    target = y.copy()
    group = False
    best = arr("best")
    if arm == "broad":
        want &= c == 2
        cfg.update(lambda_l2=5.0, max_depth=4, num_leaves=9, min_data_in_leaf=46)
        steps = 138
    elif arm == "horizon":
        want &= c == 2
        cfg.update(
            lambda_l2=8.0,
            max_depth=4,
            num_leaves=8,
            min_data_in_leaf=53,
            feature_fraction=0.43,
        )
        steps = 99
    elif arm in ("patent", "paper"):
        want &= c == int(arm == "paper")
        if arm == "paper":
            cfg.update(lambda_l2=6.0, max_depth=4, num_leaves=8, min_data_in_leaf=43)
            steps = 119
    elif arm == "head":
        want &= best <= 9
        cfg.update(num_leaves=13, max_depth=5)
        steps = 133
        wt *= np.where(w > 0, 1.55, 1.0)
    elif arm == "mixed":
        wt *= np.where(w > 0, 1.33, 1.0)
        cfg.update(feature_fraction=0.54, num_leaves=22, min_data_in_leaf=82)
        steps = 162
    elif arm == "coverage":
        wt *= np.where(w > 0, 1.55, 1.0) * np.where(best > 12, 1.38, 1.0)
        cfg.update(num_leaves=24, learning_rate=0.05)
    elif arm == "observation":
        target = np.maximum(y, w)
        want = c < 2
        wt = np.where(c == 1, 4.0, 1.0) / cnt[q].clip(1) ** 0.55
    elif arm == "selectivity":
        want = ((w + y) > 0) & (c != 2)
        wt = np.where(c == 1, 2.0, 1.0) / np.sqrt(cnt[q].clip(1))
        cfg.update(num_leaves=10, max_depth=4, min_data_in_leaf=26, lambda_l2=4.5)
        steps = 145
    elif arm == "support":
        wt *= np.where(w > 0, 1.35, 1.0) * np.where(r, 1.7, 1.0)
        cfg.update(feature_fraction=0.51, num_leaves=15, lambda_l2=5.0)
        steps = 138
    elif arm == "complement":
        want &= (c == 0) | (c == 1) | (best > 2)
        wt *= np.where(w > 0, 1.4, 1.0)
        steps = 111
    elif arm in ("protect", "adaptive", "pure"):
        steps = 146 if arm == "pure" else 117
        if arm == "adaptive":
            cfg.update(num_leaves=22, max_depth=6, feature_fraction=0.60)
            wt *= np.where(w > 0, 1.35, 1.0)
    elif arm == "late":
        want &= c != 2
        wt *= np.where(c == 1, 0.65, 1.0) * np.where(w > 0, 1.4, 1.0)
        cfg.update(num_leaves=15, lambda_l2=3.0, feature_fraction=0.69)
    elif arm in ("rank", "priority"):
        group = True
        cfg.update(
            objective="lambdarank",
            lambdarank_truncation_level=10 if arm == "rank" else 2,
            num_leaves=16,
        )
        wt *= np.where(w > 0, 1.55, 1.0)
        steps = 130
    else:
        raise KeyError(arm)
    return cfg, steps, wt, base, want, target, group


def score_part(model, V, idx, base, cfg):
    out = []
    for j in range(0, len(idx), 48128):
        b = idx[j : j + 48128]
        r = model.predict(V[b], raw_score=True, num_threads=cfg["num_threads"])
        out.append(r if base is None else r + base[b])
    return np.concatenate(out)


def do_train(arms, out):
    start = time.time()
    lab = layout_extend()
    V, names = signals(lab)
    print("features ready", V.shape, round(time.time() - start, 1))
    gc.collect()
    q, t, h = [lab[k] for k in ["q", "t", "head"]]
    m, truth = input_data()
    Y, W, cnt, rare, nlow = targets(q, t, truth)
    f = read(D0 / "oof_series.npz", ["folds"])["folds"]
    groups = classes(truth)
    for arm in arms:
        stamp = time.time()
        dest = out / arm
        if (dest / "pred.npz").exists():
            continue
        cfg, steps, w, base, want, y, group = setup(
            arm, lambda x: V[:, names.index(x)], lab, Y, W, cnt, groups, rare
        )
        parameters = dict(arm=arm, steps=steps, features=names, config=cfg)
        path = dest / "parameters.json"
        if not path.exists():
            path.write_text(json.dumps(parameters, indent=1))
        else:
            assert json.loads(path.read_text()) == parameters
        score = np.empty(len(q), "f")
        for k in range(4):
            evalrows = np.where(f[q] == k)[0]
            model = dest / f"fold{k}.lgb"
            if not model.exists():
                acc = np.where((f[q] != k) & want)[0]
                seq = Rows(V, acc)
                g = np.bincount(q[acc])
                g = g[g > 0]
                ds = lgb.Dataset(
                    seq,
                    label=y[acc].astype("f"),
                    group=g if group else None,
                    weight=w[acc].astype("f"),
                    feature_name=names,
                    init_score=base[acc] if base is not None else None,
                    params=cfg,
                )
                ds.construct()
                booster = lgb.train(cfg, ds, steps)
                booster.save_model(str(model.with_suffix(".writing")))
                model.with_suffix(".writing").rename(model)
                del ds, seq
            else:
                booster = lgb.Booster(model_file=str(model))
            score[evalrows] = score_part(booster, V, evalrows, base, cfg)
            del booster
            gc.collect()
            print("fold", arm, k, round(time.time() - stamp, 1))
        assert np.isfinite(score).all()
        if not (dest / "pred.npz").exists():
            persist(dest / "pred.npz", score=score)
