import json
import numpy as np
import learn
from paths24 import pin, sha
from prepare import R

OUT = R / "signed"
LGB = learn.lgb
THREADS = 3


def folder(arm, cut):
    return OUT / arm / f"models_{cut}"


def score(arm, cut, x, v, names, base):
    path = folder(arm, cut)
    info = json.loads(pin(path / "manifest.json").read_text())
    assert info["arm"] == arm and info["cut"] == cut and all(p["end"] <= cut for p in info["history"])
    assert list(names) == info["features"]
    shape = x.shape[:2]
    x = x.reshape(-1, x.shape[-1])
    v = v.reshape(-1, v.shape[-1])
    out = {}
    for head, meta in info["models"].items():
        model = path / f"{head}.txt"
        assert sha(model) == meta["sha"]
        booster = LGB.Booster(model_file=str(model))
        assert booster.feature_name() == list(names)
        y = np.empty(len(x), "f")
        for i in range(0, len(x), 50000):
            block = slice(i, min(i + 50000, len(x)))
            z = np.concatenate([x[block], v[block]], axis=1)
            y[block] = booster.predict(z, num_threads=THREADS, raw_score=True)
        out[head] = y.reshape(shape)
    q = 0.34 * out["signed"] + 0.44 * out["conditions"] + 0.22 * out["binding"]
    q = np.clip(q, -4, 4)
    out["pooled"] = q
    out["guarded"] = base["point_list"] + 0.25 * np.minimum(q - 0.35, 0)
    out["combined"] = base["point_list"] + 0.24 * q
    out["selective"] = base["point_list"] + 0.55 * q
    out["direct"] = base["response"] + 0.50 * q
    out["profile_order"] = (
        0.75 * base["point_list"] + 0.25 * base["response"] + 0.12 * q + 0.12 * out["within"]
    )
    out["balanced"] = 0.75 * base["point_list"] + 0.25 * base["response"] + 0.14 * q
    assert all(np.isfinite(k).all() for k in out.values())
    return out
