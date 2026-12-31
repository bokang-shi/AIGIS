"""Historical-support prior plus two response corrections and full Eligible backoff.

Prediction-only surface. Receives pre-cutoff data for replay or the private live
development bank. No grade file, benchmark predictions or outcome access.
"""

import json
import numpy as np
from scipy.special import expit
from workspace.portable import predict, check
from ranking import ties, support, protein, top
from combine24 import recipes


def dist(x, beta):
    p = np.exp((x - x.max(1, keepdims=True)) * beta)
    return p / p.sum(1, keepdims=True)


def wide_prior(d):
    b, l, c, s = [d[k] for k in ["full_binary", "full_lambda", "full_assay", "full_signed"]]
    # Same 6 heads, projected to the whole eligible axis.
    x = d["full_xe"]
    order = np.argsort(-x, axis=1, kind="stable")
    out = np.zeros_like(x, "f")
    np.put_along_axis(out, order, 1.0 / (1.0 + np.arange(x.shape[1], dtype="f")), 1)
    out[~np.isfinite(x)] = 0
    out /= np.maximum(out.sum(1, keepdims=True), 1.0e-10)
    rank = 0.37 * dist(b, 1.25) + 0.23 * dist(l, 1.40) + 0.23 * dist(d["full_focus"], 1.25) + 0.17 * out
    return 0.78 * rank + 0.22 * dist(c - 0.80 * np.logaddexp(0.0, -s), 1.35)


def blend(z, primary, columns, full, peak, preds):
    axis = z["eligible"]
    m = z["blocked"][:, axis]
    assert np.all(np.isfinite(peak)) and not np.take_along_axis(m, columns, 1).any()
    for name, s in full.items():
        assert np.array_equal(np.isfinite(s), ~m), name
        np.testing.assert_allclose(np.take_along_axis(s, columns, 1), primary[name], atol=2.0e-4)
    baseline = dict(recipes(primary))
    ref = np.full(m.shape, -np.inf, "f")
    np.put_along_axis(ref, columns, np.log(baseline["supported"].clip(min=1.0e-24)), 1)
    wide = np.where(m, -np.inf, np.log(wide_prior(full).clip(min=1.0e-24)))
    base = np.where(np.isfinite(ref), ref, wide - 0.5)
    left, right = preds["vintage"], preds["no_potency"]
    cross = 0.5 * (left[0] + right[0])
    delta = np.logaddexp(0.0, -0.5 * (left[1] + right[1]))
    a, r = preds["px"]
    penalty = np.logaddexp(0.0, -r)
    signal = 0.17 * cross + 0.13 * a - 0.34 * penalty - 0.08 * delta
    borders = np.argsort(-ref, kind="stable", axis=1)[:, 6:24]
    shift = np.median(np.take_along_axis(signal, borders, 1), axis=1, keepdims=True)
    dx = np.where(m, 0.0, signal - shift)
    pop = ties(z)[None, :]
    amount = support(z, None)[axis][None, :]

    def maxima(channel):
        mat = protein(channel)[:, axis].tocsr()
        return np.stack(
            [mat[v].max(0).toarray()[0] if v.any() else np.zeros(len(axis), "f") for v in z["prior_active"]]
        )

    hom = np.maximum.reduce(
        [
            expit((maxima("esm") - 0.80) * 22),
            expit((maxima("pocket") - 0.58) * 22),
            expit((maxima("seq") - 0.12) * 40),
        ]
    )
    shield = np.minimum(1.0, 5.0 / (5.0 + pop) + 0.7 * hom * expit((0.44 - peak) * 16))
    value = base + dx + np.maximum(-dx, 0.0) * shield + 0.8 * (amount == 0)
    assert np.array_equal(np.isfinite(value), ~m) and not np.isnan(value).any()
    terms = {
        "history_score": base,
        "neural_delta": dx,
        "attenuation": shield,
        "known_response": r,
        "admitted": np.isfinite(ref),
        "active_n": np.broadcast_to(pop, m.shape),
        "total_n": np.broadcast_to(amount, m.shape),
    }
    return value, terms


def priorities(z, x, k):
    m = z["blocked"][:, z["eligible"]]
    order = top(np.where(m, 0.0, x), m, ties(z), k)
    assert (order >= 0).all() and not np.take_along_axis(m, order, 1).any()
    return order


def query_values(z, fp):
    p, w = [z[k] for k in ["prior_active", "prior_weak"]]
    px = np.zeros_like(p, "f")
    for q, g in enumerate(z["g"]):
        lo, hi = np.searchsorted(z["hist_g"], [g, g + 1])
        t = z["hist_t"][lo:hi]
        px[q, t] = np.nan_to_num(z["hist_strength"][lo:hi], nan=6.0).clip(0, 13)
        np.testing.assert_array_equal(np.sort(t), np.flatnonzero(p[q] | w[q]))
    return fp[:, [0, 1, 3, 4]], p, w, px


def evaluate(root, z, args):
    cert = json.loads((root / "checks.json").read_bytes())
    check(root / "heads.json", cert["heads"])
    assert cert["inference"] == "251503a7645ac33116b822f05e6784f918f88daab5da26cc56d09db767c7be68"
    index = json.loads((root / "heads.json").read_bytes())
    assert set(index) == {"px", "vintage", "no_potency"}
    outputs = {}
    for name, digest in index.items():
        assert digest == cert["items"][name]["sha"]
        # One compound at a time to avoid dimension-sensitive BLAS accumulation.
        y, _ = predict(root / name, *args, expected=digest, bs=1)
        outputs[name] = y[:, :, z["eligible"]]
    return outputs
