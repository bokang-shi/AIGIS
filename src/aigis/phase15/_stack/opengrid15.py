"""Expanded nominations, full candidate binary likelihood and listwise models with hard measured negatives."""

from .base15 import classes
from .base15 import save
from .base15 import targets
from .heads15 import params
from .poolview15 import viewdata
from .receptor15 import features
from .routes import input_data
from .space14 import D0
from .space14 import read
from scipy.special import expit
import gc
import lightgbm as lgb
import numpy as np
import time


def receptor_features(kind):
    return features(kind)


families = "broad pooled lead rival conditional supported article mixed interest therapeutic universal coverage competition penalty agreement fair manual".split()


def grids(tag, names, arm, v, y, w, cnt, q, x, f, a, rare):
    cfg = params(950 + families.index(arm))
    n = 116
    wt = np.where(a == 1, 3.5, np.where(a == 2, 3.0, 1.0)) / cnt[q].clip(1) ** 0.60
    want = cnt[q] > 0
    label = y.copy()
    group = False
    best = v[:, names.index("best")]
    logn = v[:, names.index("prior")]
    if arm == "broad":
        want &= a == 2
        cfg.update(
            num_leaves=9,
            lambda_l2=6.0,
            min_data_in_leaf=45,
            max_depth=4,
            feature_fraction=0.68,
        )
    if arm == "article":
        want &= a == 1
        cfg.update(num_leaves=7, max_depth=4, min_data_in_leaf=45)
    if arm == "mixed":
        want &= a == 0
    if arm == "pooled":
        cfg.update(
            num_leaves=19,
            feature_fraction=0.61,
            learning_rate=0.055,
            lambda_l2=4.0,
            max_depth=6,
        )
        n = 136
    if arm == "therapeutic":
        want &= a < 2
        wt *= np.where(w > 0, 2.0, 1.0)
    if arm == "penalty":
        wt *= np.where(w > 0, 3.0, 1.0)
    if arm == "lead":
        want &= best <= 8
        wt *= np.where(w > 0, 1.8, 1.0)
        cfg.update(num_leaves=12)
    if arm == "conditional":
        want = ((y + w) > 0) & (a != 2)
        wt = np.where(a == 1, 2.0, 1.0) / np.sqrt(cnt[q].clip(1))
        cfg.update(
            num_leaves=8,
            max_depth=4,
            feature_fraction=0.70,
            min_data_in_leaf=32,
            lambda_l2=6.0,
        )
    if arm == "interest":
        want = a < 2
        label = np.maximum(y, w)
        cfg.update(num_leaves=13, max_depth=5, feature_fraction=0.67)
    if arm == "supported":
        wt *= np.where(w > 0, 1.8, 1.0) * (1.0 + 3.0 * expit(4.0 - logn))
    if arm in ["coverage", "fair"]:
        multi = np.where(best > 18, 1.45, 1.0) * np.where(w > 0, 1.45, 1.0)
        wt *= multi
        cfg.update(
            num_leaves=19, lambda_l2=3.0, min_data_in_leaf=42, feature_fraction=0.65
        )
        if arm == "fair":
            # Each training target has reduced influence if the development set includes many positives.
            # Per-fold inverse frequency is computed in the training partition only.
            cfg.update(num_leaves=13, lambda_l2=4.0)
    if arm in ["rival", "competition"]:
        group = True
        cfg.update(
            objective="lambdarank",
            lambdarank_truncation_level=(12 if arm == "rival" else 3),
        )
        wt *= np.where(w > 0, 2.0, 1.0)
    return n, wt, want, label, group, cfg


def train(kind, arms, out):
    tic = time.time()
    (out / kind).mkdir(exist_ok=True)
    v, names, lab = receptor_features(kind) if kind == "dense" else viewdata(True)
    q, x, s = lab["q"], lab["t"], lab["head"]
    print("train", kind, v.shape, round(time.time() - tic, 2))
    f = read(D0 / "oof_series.npz", ["folds"])["folds"]
    m, t = input_data()
    y, w, cnt, rare, nlow = targets(q, x, t)
    a = classes(t)[q]
    for arm in arms:
        name = kind + "_" + arm
        dest = out / kind / f"{arm}.npz"
        if dest.is_file():
            continue
        n, wt, want, label, group, cfg = grids(
            kind, names, arm, v, y, w, cnt, q, x, f, a, rare
        )
        start = time.time()
        pr = np.empty(len(q), "f")
        for j in range(4):
            te = f[q] == j
            chk = out / kind / f"{arm}_{j}.lgb"
            if chk.exists():
                bo = lgb.Booster(model_file=str(chk))
            else:
                tr = want & ~te
                g = np.bincount(q[tr])
                g = g[g > 0]
                h = wt[tr].astype("f")
                if arm == "fair":
                    rare0 = (
                        np.bincount(x[tr & (y > 0)], minlength=2637)[x[tr]] + 16
                    ) ** (-0.32)
                    h = h * np.clip(rare0 / 0.16, 0.5, 3.0)
                x0 = v[tr]
                dataset = lgb.Dataset(
                    x0,
                    label[tr],
                    weight=h,
                    group=g if group else None,
                    feature_name=names,
                    params={**cfg, "feature_pre_filter": False},
                )
                dataset.construct()
                del x0
                bo = lgb.train(cfg, dataset, n)
                bo.save_model(str(chk))
                del dataset
            pr[te] = bo.predict(v[te], raw_score=True, num_threads=cfg["num_threads"])
            del bo
            gc.collect()
            print("fit", name, j, round(time.time() - start, 2))
        assert np.isfinite(pr).all()
        if not dest.exists():
            save(dest, score=pr)
