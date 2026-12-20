"""Joint nomination, activity and weak-response optimisation on development data only."""

from .portbank import observations
from scipy.special import expit
from scipy.special import log_expit
from scipy.special import logsumexp
import numpy as np

PUBLIC = ["five", "balanced", "ppb"]


def features0(x, a, cols, c1, c2, g):
    def f(s):
        return a[..., list(cols).index(s)]

    m = x[..., 3]
    fields = [
        m,
        x[..., 0],
        x[..., 1],
        x[..., 2],
        x[..., 7],
        c1,
        c2,
        x[..., 4],
        x[..., 5],
        np.minimum(f("m_aff"), f("m_inh")).clip(m - 5.0, m + 2.0) - m,
        (f("l_initial") - m).clip(-1.0, 6.0),
        f("l_agree"),
        x[..., 6],
    ]
    for name in PUBLIC:
        v = (g[name].astype("f") - m).clip(-5.0, 5.0)
        fields.append(v)
    return np.stack(fields, -1).astype("f")


def broad0(v, name):
    mask = observations("cb", False)[2, 0] > 0
    if name == "ppb":
        v = log_expit(v)
    # Log probabilities for a single normalised task. No untrained head is eligible.
    raw = np.where(mask[None], v, -100.0)
    if name == "ppb":
        raw = raw * 1.45
    return raw - logsumexp(raw, axis=1, keepdims=True)


def direct(score, c, w):
    g = expit(c @ w[1:4] + w[0])
    u = (1.0 - g[:, None]) * w[4:20] + g[:, None] * w[20:36]
    if score.ndim == 3:
        return np.einsum("ijk,ik->ij", score, u)
    return np.einsum("ij,ij->i", score, u)
