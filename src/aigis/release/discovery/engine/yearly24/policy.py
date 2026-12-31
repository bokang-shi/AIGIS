"""Common inference code for the historical study and private reaction to response evidence."""

import numpy as np
from combine24 import recipes
from ranking import top


def priors(pred):
    ans = {}
    for arm in ("all", "primary", "balanced"):
        if arm + "_binary" not in pred:
            continue
        part = {
            "full_" + k: pred[arm + "_" + k] for k in ["lambda", "binary", "focus", "signed", "assay", "xe"]
        }
        ans[arm] = np.log(dict(recipes(part))["supported"].clip(min=1.0e-24))
    return ans


def project(col, original, fixed, safety, pop, pred):
    n, p = fixed.shape
    rows = np.arange(n)[:, None]
    assert original.shape == fixed.shape == safety.shape
    assert col.shape == (n, 256) and pop.shape == (p,)
    assert np.isfinite(fixed[rows, col]).all() and np.isfinite(original[rows, col]).all()
    assert (np.diff(np.sort(col, axis=1), axis=1) > 0).all()
    block = ~np.isfinite(fixed)
    best = top(np.where(block, 0.0, fixed), block, pop, 1)
    found = col == best
    t = original[rows, col]
    q = fixed[rows, col]
    shield = safety[rows, col]
    edge = np.argsort(-t, axis=1, kind="stable")[:, 6:24]

    def centered(x):
        return x - np.take_along_axis(x, edge, axis=1).mean(1, keepdims=True)

    base = priors(pred)
    out = {}
    for arm in ("all", "primary", "balanced"):
        k = arm + "_signed"
        if k not in pred:
            continue
        raw = np.asarray(pred[k], dtype="f")
        assert raw.shape == col.shape and np.isfinite(raw).all()
        negative = np.any(found & (raw < 0), axis=1, keepdims=True)
        boost = np.clip(0.70 * raw, -1.5, 1.5)
        out[arm + "_global"] = boost
        out[arm + "_gated"] = np.where(negative, boost, 0.0)
        if arm in base:
            out[arm + "_only"] = base[arm] - t
            out[arm + "_partial"] = 0.45 * centered(base[arm] - t).clip(-2.0, 2.0)
    if "primary_signed" in pred:
        boost = out["primary_global"]
        out["positive"] = np.maximum(boost, 0.0) + 0.25 * np.minimum(boost, 0.0)
        out["safe"] = boost - 0.80 * shield * np.minimum(boost, 0.0)
        out["local"] = np.where(q >= q.max(1, keepdims=True) - 2.0, boost, 0.2 * boost)
        out["reorder"] = np.where(found.any(1, keepdims=True), centered(boost), 0.0)
        if "all" in base:
            out["mixed"] = 0.78 * out["all_partial"] + 0.65 * boost
            out["protected"] = 0.92 * out["all_partial"] + 0.65 * out["safe"]
            out["disagree"] = 0.83 * out["all_partial"] + 0.95 * out["primary_gated"]
            out["weighted"] = 0.55 * out["all_partial"] + 0.68 * out["primary_gated"] + 0.32 * boost
            out["select"] = 0.65 * out["all_partial"] + 0.925 * boost
        if "balanced" in base and "primary" in base and "all" in base:
            fused = (
                0.45 * out["all_partial"] + 0.3 * out["balanced_partial"] + 0.25 * out["primary_partial"]
            )
            active = 0.30 * out["all_global"] + 0.40 * out["balanced_global"] + 0.30 * boost
            out["selective"] = 0.78 * fused + 0.85 * active
            out["consensus"] = fused + 0.70 * active
            out["focused"] = 0.81 * fused + 0.92 * out["primary_gated"]
    return out


def apply(base, col, correction):
    y = base.copy()
    assert np.isfinite(correction).all()
    y[np.arange(len(col))[:, None], col] += correction
    assert np.array_equal(np.isfinite(y), np.isfinite(base))
    return y
