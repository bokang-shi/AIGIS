"""Exact sorted gradients for squared-hinge recovery at fixed false-call fractions."""

import numpy as np
from scipy.special import expit

OBJECTIVES = ('binary', 'global', 'broad', 'early', 'joint')
RATES = dict(binary=0.0, global_=1.0, broad=0.20, early=0.05, joint=0.05)
RATES['global'] = RATES.pop('global_')
MASS = 0.20
STEPS = 140


def penalty(scores, y, fraction):
    """Sum-scale gradient and diagonal Hessian of mean weighted squared hinge.

    Boundary ties share the last portion of the eligible mass equally.
    At a hinge boundary the chosen diagonal curvature is zero.
    """
    assert np.isfinite(scores).all() and 0 < fraction <= 1
    n = len(y)
    positive = np.flatnonzero(y > 0)
    sampled = np.flatnonzero(y == 0)
    q = len(sampled) * fraction
    assert len(positive) and q > 0
    p = positive[np.argsort(scores[positive], kind='stable')]
    m = sampled[np.argsort(scores[sampled], kind='stable')]
    x = scores[p]
    all_negative = scores[m]
    threshold = all_negative[-int(np.ceil(q))]
    first = np.searchsorted(all_negative, threshold, side='left')
    more = np.searchsorted(all_negative, threshold, side='right')
    tied = (q - (len(m) - more)) / (more - first)
    assert tied > 0 and tied <= 1.0 + 1e-10
    m = m[first:]
    s = scores[m]
    w = np.where(s == threshold, tied, 1.0)
    assert abs(w.sum() - q) < 1e-7
    # For one report collect the upper tail of sampled scores with 1+s-x>0.
    # For one sampled example collect the lower tail of reports with x<1+s.
    v = 1.0 + s
    ri = np.searchsorted(v, x, side='right')
    li = np.searchsorted(x, v, side='left')
    count = np.r_[np.cumsum(w[::-1])[::-1], 0.0]
    above = np.r_[np.cumsum((v * w)[::-1])[::-1], 0.0]
    below = np.r_[0.0, np.cumsum(x)]
    c = n / (len(p) * q)
    g = np.zeros(n, dtype='d')
    h = np.zeros(n, dtype='d')
    h[p] = c * count[ri]
    h[m] = c * w * li
    g[p] = c * (count[ri] * x - above[ri])
    g[m] = c * w * (li * v - below[li])
    assert abs(g.sum()) < 1e-6 * max(1, np.max(np.abs(g))) and h.min() >= 0
    return g, h


def contribution(scores, y, choice, conditional=None):
    assert choice in OBJECTIVES
    if choice == 'joint':
        # Reuse the matched previous conditional pair gradient, including the original pointwise term.
        g, h = conditional(scores, None)
    else:
        p = expit(scores)
        g, h = p - y, p * (1.0 - p)
    if choice != 'binary':
        a, b = penalty(scores, y, RATES[choice])
        g += MASS * a
        h += MASS * b
    return g, h


def objective(offset, y, d, t, name):
    callback = None
    if name == 'joint':
        import f5_models

        callback = f5_models.conditional(d, t, y)
    assert len(offset) == len(y) == len(d) == len(t)

    def gradient(raw, data):
        del data
        return contribution(raw + offset, y, name, callback)

    return gradient
