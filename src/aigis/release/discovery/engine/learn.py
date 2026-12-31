"""Apply fitted Established rankers and validate their configuration."""

import numpy as np


def forecast(model, frame, cfg, arm):
    names = model.feature_name()
    outputs = []
    m = len(frame.ids[arm].ravel())
    for start in range(0, m, 65536):
        ix = np.arange(start, min(start + 65536, m))
        cols, xx = frame.data(cfg["mode"], arm, ix, selection=cfg.get("select"))
        assert cols == names
        outputs.append(model.predict(xx, raw_score=True, num_threads=cfg.get("threads", 3)))
        del xx
    x = np.concatenate(outputs).reshape(frame.n, frame.width).astype("f")
    return x


def config(mode="full", objective="lambda", **kw):
    x = dict(
        mode=mode,
        objective=objective,
        leaves=13,
        leaf=50,
        lr=0.052,
        l2=2.0,
        seed=2401,
        grade="strict",
        budget=128,
        balance="doc",
        epochs=125,
        threads=3,
        bins=63,
    )
    x.update(kw)
    return x


def designs():
    out = {}
    for mode in ["full", "graph", "bio", "null", "chem"]:
        for obj in ["lambda", "binary", "signed", "assay", "focus", "xe"]:
            if mode in ("chem", "null", "bio") and obj in ("assay", "focus", "xe"):
                continue
            kwargs = {
                "signed": dict(leaves=9, leaf=25, epochs=105),
                "xe": dict(epochs=90),
                "focus": dict(epochs=100),
            }.get(obj, {})
            out[mode + "_" + obj] = config(mode, obj, **kwargs)
    return out
