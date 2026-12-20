"""Second-stage learners over out-of-fold predictions. All fits and model selection use development only."""

from . import search15 as study
from .base15 import K
from .base15 import targets
from .boost15 import Rows
from .boost15 import score_part
from .bridge14 import layout
from .combine import BO
from .combine import GO
from .combine15 import blend
from .combine15 import inputs15
from .combine15 import sourcep
from .coords15 import persist
from .heads15 import params
from .poolview15 import history
from .routes import input_data
import gc
import json
import lightgbm as lgb
import numpy as np

DEC = K / "decision"


def rankwise(q, base, sort):
    off, ix = layout(q)
    w = ix.max() + 1
    M = len(off)

    def rank(x):
        k = np.full((M, w), -1.0e6, "f")
        k[q, ix] = x
        order = np.argsort(-k, axis=1, kind="stable")
        rk = np.empty_like(order, dtype="u1")
        rk[np.arange(M)[:, None], order] = np.arange(w)
        s = np.take_along_axis(k, order[:, :12], axis=1)
        return rk[q, ix], s

    entry, sm = rank(base)
    aim = sort - (entry >= 10) * np.float32(1.0e4)
    r, so = rank(aim)
    return entry, r, sm, so


def reference(s):
    cfg = json.loads((study.ST / "combined.json").read_text())["coverage__entry"]
    return tuple(blend(s, cfg[k]) for k in ["select", "rank"])


def fields2(s, q, t, h, pr, m, co):
    member, front = reference(s)
    e, r, sm, so = rankwise(q, member, front)
    # Query-specific dependence does not require a target identifier.
    v = {
        "loc": member,
        "front": front,
        "cutoff": member - sm[:, 9][q],
        "lead": front - so[:, 0][q],
        "topgap": (so[:, 0] - so[:, 1])[q],
        "tailgap": (sm[:, 9] - sm[:, 10])[q],
        "spread": (so[:, 0] - so[:, 9])[q],
        "frontgap": (so[:, 0] - so[:, 2])[q],
        "entry": np.minimum(e, 50),
        "position": np.minimum(r, 40),
        "novel": h,
        "context": pr[q, 0],
        "papers": pr[q, 1],
        "source": pr[q, 2],
        "support": np.log1p(co),
    }
    for k in ["W", "C", "B", "P23"]:
        v["distance_" + k] = m["dist" + k][q]
    for k in (BO, GO, "wide_deep", "expand_local"):
        p = np.full((len(m[k]), 2637), 54, "u1")
        p[np.arange(len(m[k]))[:, None], m[k]] = np.arange(1, 31)
        v["source_" + k] = p[q, t]
    for k in [
        "H_adaptive",
        "H_mixed",
        "H_head",
        "H_patent",
        "H_paper",
        "H_broad",
        "H_coverage",
        "ol_generalise_score",
        "old_front",
        "old_member",
        "W",
    ]:
        x = s[k]
        j = layout(q)[0]
        mx = np.maximum.reduceat(x, j)[q]
        v["peak_" + k] = x - mx
        v["diff_" + k] = x - front
    for k, x in s.items():
        if k.startswith(("k_", "W", "H_", "ol_")) or k in (
            "response",
            "qual",
            "old_protect",
            "safe_choice",
        ):
            v[k] = x
    names = list(v)
    return np.column_stack([a.astype("f", copy=False) for a in v.values()]), names


def history_rows(t, q):
    j = q < 18324
    d = history(False)[t]
    return np.where(j, d, history(True)[t])


def prep(tags):
    lab, s = inputs15(tags)
    q, t, h = [lab[k] for k in ["q", "t", "head"]]
    m, y = input_data()
    V, names = fields2(s, q, t, h, sourcep(), m, history_rows(t, q))
    return V, names, lab


def init(arm, v):
    base = v("front")
    if arm in ["front", "study", "paper", "focus", "rescue", "casual"]:
        return base
    if arm in ["select", "ramp", "weak"]:
        return v("loc")
    return None


def fit(arm, V, N, lab, target, a, fold, job, out):
    q, t = lab["q"], lab["t"]
    y, w, cnt, rare, nlow = targets(q, t, target)
    seed = 4428 + sum(map(ord, arm))
    cfg = params(seed)
    cfg.update(
        max_bin=48,
        feature_fraction=0.52,
        learning_rate=0.045,
        max_depth=4,
        min_data_in_leaf=94,
        num_leaves=9,
        lambda_l2=9.0,
        min_gain_to_split=0.11,
    )
    g = False
    v = lambda k: V[:, N.index(k)]
    base = init(arm, v)
    truth = y
    wt = np.where(a == 2, 2.65, np.where(a == 1, 3.62, 1.0)) / cnt[q].clip(1) ** 0.56
    want = cnt[q] > 0
    steps = 79
    if arm == "front":
        want &= v("entry") < 10
        steps = 81
        wt *= np.where(w > 0, 1.5, 1.0)
    elif arm == "select":
        want &= v("entry") >= 2
        wt *= np.where(v("entry") < 22, 1.2, 0.8)
    elif arm == "paper":
        want &= a == 2
        cfg.update(num_leaves=6, lambda_l2=12.0, min_data_in_leaf=56)
    elif arm == "focus":
        want &= v("entry") < 4
        steps = 108
    elif arm == "ramp":
        wt *= np.where(w > 0, 1.45, 1.0) * np.where(rare, 1.6, 1.0)
        cfg.update(num_leaves=13, lambda_l2=6.0)
        steps = 132
    elif arm == "weak":
        wt *= np.where(w > 0, 3.0, 0.95)
    elif arm == "rescue":
        want &= a < 2
        wt *= np.where(v("entry") <= 2, 1.0, 1.8)
        steps = 104
    elif arm in ("best", "first"):
        want &= v("entry") < (6 if arm == "first" else 32)
        g = True
        cfg.update(
            objective="lambdarank",
            lambdarank_truncation_level=2 if arm == "first" else 11,
            min_data_in_leaf=55,
            num_leaves=10,
        )
        steps = 120
    elif arm == "measured":
        want = ((y + w) > 0) & (a != 2)
        cfg.update(num_leaves=7, max_depth=4, min_data_in_leaf=30, lambda_l2=5.0)
        steps = 148
    elif arm == "recorded":
        want = a != 2
        truth = np.maximum(y, w)
        steps = 147
    elif arm == "full":
        cfg.update(num_leaves=14, min_data_in_leaf=66)
        steps = 144
    else:
        raise KeyError(arm)
    pp = out / job / arm
    config = pp / "config.json"
    if not config.exists():
        config.write_text(json.dumps(dict(cfg=cfg, steps=steps, names=N, arm=arm)))
    a0 = np.empty(len(q), "f")
    for j in range(4):
        ck = pp / f"fold{j}.lgb"
        te = fold[q] == j
        if ck.exists():
            model = lgb.Booster(model_file=str(ck))
        else:
            valid = np.where(want & ~te)[0]
            ng = np.bincount(q[valid])
            ng = ng[ng > 0]
            d = lgb.Dataset(
                Rows(V, valid),
                label=truth[valid],
                weight=wt[valid].astype("f"),
                feature_name=N,
                group=ng if g else None,
                init_score=base[valid] if base is not None else None,
                params={**cfg, "feature_pre_filter": False},
            )
            model = lgb.train(cfg, d, steps)
            model.save_model(str(ck.with_suffix(".partial")))
            ck.with_suffix(".partial").rename(ck)
            del d
        a0[te] = score_part(model, V, np.where(te)[0], base, cfg)
        del model
        gc.collect()
    dest = pp / "pred.npz"
    if not dest.exists():
        persist(dest, score=a0)
    return a0, config
