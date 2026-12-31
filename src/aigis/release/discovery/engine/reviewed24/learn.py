import numpy as np
import json
from paths24 import sha
from prepare import R
import lightgbm as lgb

OUTPUT = R / "rolling"
VIEWS = {
    "no_bio": "qpch",
    "integrated": "qpchb",
    "evidence": "bph",
    "chem_only": "qpc",
    "biological": "b",
    "document": "qpchb",
}


def features(names, view):
    columns = [j for j, n in enumerate(names) if n[0] in VIEWS[view]]
    if view in ("biological", "evidence"):
        columns = [j for j in columns if not names[j].startswith(("b_hybrid", "h_linear"))]
    return columns


def predict(clock, cut, values, names, threads=3):
    destination = OUTPUT / clock / f"models_{cut}"
    receipt = json.loads((destination / "receipt.json").read_text())
    assert receipt["names"] == list(names) and receipt["cut"] == cut and receipt["clock"] == clock
    assert all(meta["high"] <= cut for meta in receipt["episodes"].values())
    out = {}
    for view, details in receipt["models"].items():
        file = destination / f"{view}.txt"
        assert sha(file) == details["sha"]
        model = lgb.Booster(model_file=str(file))
        cols = features(names, view)
        assert model.feature_name() == np.asarray(names)[cols].tolist()
        x = values.reshape(-1, len(names))
        pred = np.empty(len(x), "f")
        for i in range(0, len(pred), 65536):
            pred[i : i + 65536] = model.predict(
                np.asarray(x[i : i + 65536, cols], order="C"), num_threads=threads, raw_score=True
            )
        out[view] = pred.reshape(values.shape[:2])
    # Preserve an independent chemical/profile component when transferring to low-support targets.
    out["ensemble"] = (
        0.45 * out["integrated"] + 0.27 * out["document"] + 0.16 * out["no_bio"] + 0.12 * out["evidence"]
    )
    return out
