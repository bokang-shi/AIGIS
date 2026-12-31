import json
import numpy as np
import learn
from paths24 import sha
from prepare import R

OUT = R / "conditional"
lgb = learn.lgb
THREADS = 3
MODEL_DIR = OUT / "models"


def apply(cut, base, x, extra, names, control=None):
    f = MODEL_DIR / str(cut)
    meta = json.loads((f / "receipt.json").read_text())
    assert (
        meta["clock"] == "paper" and meta["cut"] == cut and all(q["latest"] <= cut for q in meta["inputs"])
    )
    assert (
        np.array_equal(names, meta["features"])
        and meta["extractor"] == "23e8b448db4a11111257472a022bb71c95ccd3052e1cf67c5d65fb69665452e9"
    )
    assert x.shape[:2] == extra.shape[:2]
    cache = {}
    x = x.reshape(-1, x.shape[-1])
    extra = extra.reshape(-1, extra.shape[-1])
    out = {}
    shape = base.shape
    for name, params in meta["models"].items():
        p = f / f"{name}.txt"
        assert sha(p) == params["sha"]
        instance = lgb.Booster(model_file=str(p))
        columns = params["columns"]
        assert np.array_equal(instance.feature_name(), np.asarray(names)[columns])
        cache[name] = instance, columns
        out[name] = np.zeros(len(x), "f")
    for offset in range(0, len(x), 30000):
        block = slice(offset, min(len(x), offset + 30000))
        full = np.concatenate((x[block], extra[block]), axis=1)
        for name, (booster, columns) in cache.items():
            out[name][block] = booster.predict(
                np.ascontiguousarray(full[:, columns]), num_threads=THREADS, raw_score=True
            )
    out = {k: v.reshape(shape) for k, v in out.items()}
    out["combined"] = (
        0.46 * out["complete"] + 0.16 * out["response"] + 0.20 * out["strict"] + 0.18 * out["journal"]
    )
    out["blend"] = 0.43 * base + 0.44 * out["combined"] + 0.13 * out["chemical"]
    out["point_list"] = 0.71 * out["blend"] + 0.29 * out["list"]
    assert all(np.isfinite(v).all() for v in out.values())
    return out
