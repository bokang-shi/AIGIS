"""Routed ranking with alternative observation and activity signals."""

from .portlearn import estimate
from .portlearn import loadmodel
import numpy as np


def matrix0(logits, values, cols, g):
    def arr(k):
        return np.array(values[..., list(cols).index(k)], "f")

    prob = arr("m_center")
    pressure = arr("m_weak")
    broad = arr("m_broad")
    p = np.maximum(arr("q_Br2"), arr("q_Cr2"))
    if "q_Pr2" in cols:
        p = np.maximum(p, arr("q_Pr2"))
    evidence = (p - 0.38).clip(-0.22, 0.27) * 5
    list0 = logits["list"]
    pos = logits["seen"]
    a = logits["activity"]
    r = logits["price"]
    # The trees have fitted their own intercepts with different sample weights.
    # Mix only within-query differences, preserving calibrated relative log odds.
    entropy = arr("mspread_m_center")
    relative = (entropy - 3.25).clip(-3.0, 3.0)
    tier = np.log1p(
        np.exp(arr("p_n0")) + np.exp(arr("p_n2")) + 0.1 * np.exp(arr("p_n4"))
    )
    advantage = (broad - prob).clip(-5, 2)
    risk = np.logaddexp(pressure - prob, -2.0).clip(-2.0, 2.0)
    features = [list0, r, pos, prob, advantage, risk, tier, a]
    assert all(np.isfinite(x).all() for x in features)
    return np.stack(features, axis=-1), np.column_stack(
        [g, evidence[:, 0], relative[:, 0]]
    ) if prob.ndim == 2 else None


def trees0(k, spec, cols):
    return {
        n: [(loadmodel(k, r, n, sd, cols), it) for r, sd, it in e]
        for n, e in spec.items()
    }


def estimate0(m, a):
    return {
        n: np.mean([estimate(model, a, [it])[0] for model, it in stages], axis=0)
        for n, stages in m.items()
    }


def default():
    return {
        n: [("human", 7013, it)]
        for n, it in zip(["list", "price", "activity", "seen"], [106, 170, 106, 106])
    }
