import numpy as np
from engine import anchors, rr
from ranking import scale
from frames import CHEM, ABBR


def molecular(z, chem, trees):
    # Reproduce the exact earlier chemistry-only schema without creating a
    # fictitious pharmacological profile. Only the current mask uses membership.
    e = z["eligible"]
    blocked = z["blocked"][:, e]
    tar, _ = anchors(z)
    m = ~blocked
    r, c = np.where(m)
    values = {}
    for k, v in tar.items():
        values["c_target_" + k] = v[e[c]]

    def f(x):
        return np.where(blocked, 0.0, x)

    def extract(k, x):
        values["c_" + k] = x[r, c]
        if k in ABBR or k == "base_chem":
            mx = f(x).max(1)
            values["c_max_" + k] = mx[r]
            values["c_rel_" + k] = x[r, c] / np.maximum(mx[r], 1.0e-9)
            values["c_r_" + k] = rr(x, blocked)[r, c]

    for k in CHEM:
        extract(k, chem[k])
    extract(
        "base_chem", 0.6 * scale(chem["wide_local"], blocked) + 0.4 * scale(chem["all_peak"], blocked, 14)
    )
    for k in ("nearest", "r2"):
        values["c_query_" + k] = chem[k][r]
    for k, x in dict(
        wide=chem["all_peak"] - chem["all_weak"],
        r2=chem["all_r2peak"] - chem["all_r2weak"],
        local=chem["wide_peak"] - chem["wide_weak"],
        ratio=chem["all_peak"] - chem["nearest"][:, None],
    ).items():
        values["c_delta_" + k] = x[r, c]
    schema = sorted(values)
    out = {}
    x = np.column_stack([values[k] for k in schema]).astype("f")
    assert np.isfinite(x).all()
    for name in ["chem_binary", "chem_lambda"]:
        classifier = trees[name][0]
        assert schema == classifier.feature_name(), set(schema) ^ set(classifier.feature_name())
        a = np.full(m.shape, -np.inf, "f")
        a[m] = classifier.predict(x, num_threads=2, raw_score=True)
        out[name] = a
    return 0.60 * out["chem_binary"] + 0.40 * out["chem_lambda"]


def fuse(chemistry_score, heads, mode):
    left, right, px = (heads[mode + "_" + s].astype("f") for s in ["vintage", "no_potency", "px"])
    cr = (left[0] + right[0]) * 0.5
    penalty = np.logaddexp(0.0, -0.5 * (left[1] + right[1]))
    field = 0.17 * cr + 0.13 * px[0] - 0.34 * np.logaddexp(0.0, -px[1]) - 0.08 * penalty
    predict = chemistry_score + field
    return dict(
        combined=predict,
        profile=field,
        px=px[0],
        response=px[1],
        cross=cr,
        selective=predict - 0.85 * np.logaddexp(0.0, -px[1]),
        mild=chemistry_score + 0.5 * field,
    )
