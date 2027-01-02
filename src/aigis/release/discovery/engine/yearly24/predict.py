"""Prediction-only transformation shared by the private operating setup and replays."""

from pathlib import Path
import json
import numpy as np
import lightgbm as lgb
from paths24 import N, sha
from ranking import ties
from yearly24 import policy
from landmarks24 import project

ROOT = N / "yearly24/operating"
SELF = Path(__file__)
OBJECTIVES = ["binary", "lambda", "xe", "assay", "focus", "signed"]
FAMILY = ["all", "primary", "balanced"]
POLICY = "selective"


def record(p):
    return json.loads(p.read_bytes())


def transform(z, frame, columns):
    # The operational worker has one value row per eligible query/protein.
    # Address only the declared primary shortlist to reproduce the annual learner.
    mask = z["blocked"][:, z["eligible"]]
    assert columns.shape == (len(z["g"]), 256)
    assert np.all(np.diff(z["g"].astype("i8")) > 0)
    assert not np.take_along_axis(mask, columns, 1).any()
    assert np.all(np.diff(np.sort(columns, 1), axis=1) > 0)
    idx = np.arange(len(columns))[:, None] * frame.width + columns
    assert frame.width == len(z["eligible"])
    assert np.array_equal(np.take_along_axis(frame.targets("protein"), columns, 1), columns)
    names, f = frame.data("full", "protein", ix=idx.ravel())
    x = project.contrasts(z, columns)
    raw = np.column_stack([f, np.stack(list(x.values()), -1).reshape(len(f), len(x))])
    tab = (np.sign(raw) * np.log1p(np.abs(raw))).astype("f2")
    assert np.isfinite(tab).all()
    return list(names) + list(x), tab


def tree_scores(models, x, names, shape):
    heads = {}
    assert x.shape == (int(np.prod(shape)), len(names))
    for k, tree in models.items():
        assert tree.feature_name() == names
        heads[k] = (
            tree.predict(np.ascontiguousarray(x, dtype="f"), raw_score=True, num_threads=2)
            .reshape(shape)
            .astype("f")
        )
        assert np.isfinite(heads[k]).all()
    return heads


def models():
    reg = ROOT / "manifest.json"
    card = record(reg)
    assert (
        card["training_cut"] == 2023
        and card["policy"] == "ff924a290e5159879f928787745d41899f7ec0977793134e4753636aa79268dd"
    )
    assert card["feature_code"] == "9a98dfc7d975704070afd8b7a4fa48a66835d43c9f43dc7cb7a6d57b915c737d"
    assert set(card["heads"]) == {m + "_" + h for m in FAMILY for h in OBJECTIVES}
    out = {}
    for m in FAMILY:
        assert sha(ROOT / m / "cohort.json") == card["cohorts"][m]
    for k, item in card["heads"].items():
        path = ROOT / item["model"]
        assert sha(path) == item["hash"] and sha(path.with_suffix(".json")) == item["metadata"]
        out[k] = lgb.Booster(model_file=str(path))
    return out


def corrections(z, frame, col, score, parts, *, query_history=None):
    pin = record(ROOT / "ready.json")
    assert (
        pin["manifest"] == sha(ROOT / "manifest.json")
        and pin["module"] == "1a9b6bee003fb874bfbb2b986d7027a99d4a439ca4f6f9620df3df6ab6f68a9e"
    )
    assert pin["test"] == sha(ROOT / "parity.json") and pin["policy"] == POLICY
    # Endpoint contrasts are query-specific. Tie support remains the immutable donor population.
    names, x = transform(z if query_history is None else query_history, frame, col)
    pred = tree_scores(models(), x, names, col.shape)
    raw = policy.project(col, parts["history_score"], score, parts["attenuation"], ties(z), pred)
    out = policy.apply(score, col, raw[POLICY])
    # Explicit separation for evidence and ablation.
    a = sum(i * raw[k + "_global"] for i, k in zip([0.30, 0.30, 0.40], FAMILY))
    s = 0.85 * a
    zero = np.zeros(score.shape, dtype="f")

    def project_(v):
        mat = zero.copy()
        np.put_along_axis(mat, col, v, 1)
        return mat

    num = project_(s)
    other = project_(raw[POLICY] - s)
    good = np.isfinite(out)
    np.testing.assert_allclose(out[good], (score + num + other)[good], atol=1.0e-5)
    for v in [num, other]:
        assert not np.any(v[~parts["admitted"]])
    return out, dict(annual_response=num, annual_retrieval=other)
