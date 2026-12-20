"""Learn local evidence calibration, response reliability and which type of nomination to favour per molecule."""

from .base15 import K
from .base15 import classes
from .base15 import rival
from .base15 import save
from .bridge14 import layout
from .combine import BO
from .combine import GO
from .near15 import enriched
import lightgbm as lgb
import numpy as np
import os

SE = K / "heads"


def basedata(q, x, u, raw):
    a = {**u, **rival(u, q, x), **enriched(q, x, raw)}
    return a


def matcols(a, cols):
    return np.stack([a[k] for k in cols], axis=1).astype("f", copy=False)


def params(ik=0):
    return dict(
        num_threads=int(os.environ.get("NT15", "3")),
        verbosity=-1,
        force_col_wise=True,
        max_bin=44,
        seed=12077 + ik,
        deterministic=True,
        feature_fraction=0.7,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.053,
        objective="binary",
        min_data_in_leaf=51,
        lambda_l2=4.0,
        lambda_l1=0.09,
        min_data_in_bin=6,
        max_cat_to_onehot=4,
        metric="None",
        min_gain_to_split=0.035,
    )


def srcfeatures(q, u):
    off, j = layout(q)
    out = {}
    for k in [
        "distP23",
        "distC",
        "distB",
        "distW",
        "series",
        "expanded",
        "inter3",
        "same1",
        "inter_aigis_expand",
        "inter_aigis_cb",
        "inter_wide_deep",
        "inter_expand_local",
        "inter_rc6_replay",
        "inter_wide_hybrid",
    ]:
        out[k] = u[k][off]
    for k in ["W", "C", "B", "P23", "M"]:
        for n in [
            "peak",
            "weak",
            "single",
            "count",
            "wdiff",
            "diffuse",
            "opposition",
            "exclusive",
            "reciprocal",
            "odds",
        ]:
            name = k + "_" + n
            if name in u:
                out[name] = np.maximum.reduceat(u[name], off)
        out[k + "_observed"] = np.add.reduceat((u[k + "_peak"] > 0).astype("f"), off)
    for k in [BO, GO, "wide_deep", "expand_local"]:
        idx = u[k] == 1
        # Some auxiliary top candidates may be outside the union.
        i = (
            np.bincount(q[idx], np.flatnonzero(idx) + 1, minlength=len(off)).astype(
                "i4"
            )
            - 1
        )
        for name in [
            "prior",
            "parent_gap",
            "W_mean",
            "G_mean",
            "effective" if "effective" in u else "vote",
            "W_peak",
            "C_peak",
            "P23_peak",
            "B_peak",
            "W_diffuse",
            "P23_diffuse",
        ]:
            out[k + "_" + name] = np.where(i < 0, 0.0, u[name][i])
    return out


def source_model(q, t, fold, u, output):
    f = output / "source.npz"
    if f.exists():
        return
    c = srcfeatures(q, u)
    m = matcols(c, list(c))
    a = classes(t)
    z = []
    info = []
    for j in range(4):
        sel = fold != j
        te = ~sel
        model_path = output / f"source_{j}.lgb"
        if model_path.exists():
            bo = lgb.Booster(model_file=str(model_path))
        else:
            cfg = params(2)
            cfg.update(
                objective="multiclass",
                num_class=3,
                num_leaves=11,
                learning_rate=0.06,
                min_data_in_leaf=50,
            )
            l = lgb.Dataset(m[sel], label=a[sel], feature_name=list(c))
            bo = lgb.train(cfg, l, 126)
            bo.save_model(str(model_path))
        pred = bo.predict(m[te], raw_score=True, num_threads=2) - np.log(
            np.bincount(a[sel])
        )
        z.append((te, pred))
    v = np.zeros((len(a), 3), "f")
    for te, b in z:
        v[te] = b
    save(f, score=v)
