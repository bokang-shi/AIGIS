"""The four selected candidate heads on the masked calibration panel."""

import numpy as np

from ..molecular.assets import read
from .data import TREES


def labels(z, d):
    q, t, y = d.q.values, d.t.values, d.y.values.astype(bool)
    np.testing.assert_array_equal(z["q"], q)
    np.testing.assert_array_equal(z["t"], t)
    match = z["ids"][q] == t[:, None]
    hit, j = match.any(1), match.argmax(1)
    positive = np.zeros_like(z["ids"], bool)
    weak = positive.copy()
    positive[q[hit & y], j[hit & y]] = True
    weak[q[hit & ~y], j[hit & ~y]] = True
    return positive, weak


def design(bank, k, head):
    from .._stack.portlearn import subset

    if head not in TREES:
        raise ValueError("Unknown General tree")
    base = bank.input_port / k / "calib"
    z = read(base / "index.npz", "ids", "q", "t", "cols", "probe")
    d = bank.data("calib")
    sel = subset(z["cols"], "human")
    cols = z["cols"][sel]
    positive, weak = labels(z, d)
    cfg = dict(
        objective="binary",
        num_threads=2,
        num_leaves=12,
        min_data_in_leaf=100,
        learning_rate=0.06,
        max_bin=63,
        bagging_fraction=0.82,
        bagging_freq=1,
        feature_fraction=0.65,
        lambda_l2=1.5,
        verbosity=-1,
        seed=7013,
        force_col_wise=True,
    )
    if head == "activity":
        # Only explicitly assayed targets enter the activity classifier.
        x = z["probe"][:, sel]
        y = d.y.to_numpy(bool).astype("i4")
        weight = 1.0 / np.sqrt(d.groupby("doc").q.transform("size").values)
        cfg.update(min_data_in_leaf=30, num_leaves=6)
    else:
        rng = np.random.default_rng(7013)
        if head == "seen":
            positive = positive | weak
        n = positive.sum(1, keepdims=True)
        budget = positive.shape[1]
        p = np.where(positive | weak | (np.arange(budget) < 12), 1.0, 0.13)
        i, j = np.where((rng.random(positive.shape) < p) & (n > 0))
        weight = np.where(positive[i, j], 1.0 / n[i, 0], 1.0 / budget / p[i, j])
        if head == "price":
            weight *= np.where(weak[i, j] & ~positive[i, j], 14.0, 1.0)
        y = positive[i, j].astype("i4")
        bank_x = np.load(base / "main.npy", mmap_mode="r")
        x = bank_x[i[:, None], j[:, None], sel[None, :]]
    return x, y, (weight / np.mean(weight)).astype("f"), list(cols), cfg


def train(bank, out, k, head):
    import lightgbm as lgb

    dst = out / bank.relative(bank.port) / k / "models/human" / f"{head}_7013.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(dst)
    x, y, weight, cols, cfg = design(bank, k, head)
    data = lgb.Dataset(x, label=y, weight=weight, feature_name=cols)
    model = lgb.train(cfg, data, num_boost_round=170)
    with dst.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(model.model_to_string())
    print(k, head, x.shape, int(y.sum()), flush=True)
