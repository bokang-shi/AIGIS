"""Learn relative target evidence, conditioning out the number of records.

The condition is available for a training compound only. At prediction,
integrate over its probability distribution. A single pooled model gives
the same order for every profile size. Two conditional heads allow genuine
rank reversals when a molecule is likely to have broader reporting.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit

from .profile_cardinality import conditional

CHEMICAL = (
    "admit",
    "display",
    "donor",
    "support",
    "scarcity",
    "peak",
    "early",
    "vote",
    "disagreement",
)
CHEMISTRY = len(CHEMICAL)
POOLED = CHEMICAL + ("record", "auxiliary")
PROFILE = POOLED + ("given_narrow", "given_broad")


def descriptors(admit, display, donor, frequency, mass, auxiliary, event, gate):
    """Construct B x K x C contrasts with no target identity parameters.

    The three score arrays are normalised by each compound's own top 14
    scores. Frequency is the number of reference ligands for each proposal.
    event = P(D>=5), gate_i = P(D>=5 | Y_i=1), mass_i = P(Y_i=1).
    """
    a, b, v, f, p, m, h = (
        np.asarray(u, dtype="d")
        for u in (admit, display, donor, frequency, mass, auxiliary, gate)
    )
    if (
        any(x.shape != a.shape for x in (b, v, f, p, m, h))
        or np.shape(event) != a.shape[:1]
    ):
        raise ValueError("Features must share the same slate")
    e = np.asarray(event, dtype="d")[:, None]
    lo = np.clip(a, -14.0, 0.0)
    hi = np.clip(b, -14.0, 0.0)
    vv = np.clip(v, -14.0, 0.0)
    small = np.maximum(1.0 - e, 1.0e-14)
    large = np.maximum(e, 1.0e-14)

    def link(x):
        return logit(np.clip(x, 1.0e-7, 1.0 - 1.0e-7))

    features = [
        lo,
        hi,
        vv,
        np.log1p(f),
        np.sqrt(np.minimum(1.0, f / 70.0)),
        np.log1p(-lo),
        np.log1p(-hi),
        np.log1p(-vv),
        np.abs(vv - lo),
        link(p),
        link(m),
        link(p * (1.0 - h) / small),
        link(p * h / large),
    ]
    x = np.stack(features, axis=2)
    if not np.isfinite(x).all():
        raise ValueError("Features must be finite")
    return x - x.mean(1, keepdims=True)


def optimise(features, memberships, *, kernel=conditional, ridge=35.0, prior=None):
    """Penalised conditional maximum likelihood on observed unordered sets.

    Optional kernel is a batch implementation of the same conditional
    function. Each retained query contributes one unordered-set loss.
    """
    f = np.asarray(features, dtype="d")
    y = np.asarray(memberships, dtype="u1")
    if f.ndim != 3 or f.shape[:2] != y.shape or not np.all((y == 0) | (y == 1)):
        raise ValueError("Expected one binary observation per candidate")
    n, k, c = f.shape
    if n == 0 or k < 2 or c == 0 or ridge <= 0:
        raise ValueError("Positive ridge and a nonempty feature matrix required")
    center = np.zeros(c) if prior is None else np.asarray(prior, dtype="d")
    if center.shape != (c,):
        raise ValueError("Wrong prior dimension")
    scale = np.maximum(np.sqrt(np.einsum("abc,abc->c", f, f) / (n * k)), 0.25)
    x = np.ascontiguousarray(f.reshape(-1, c) / scale)
    reg = center * scale

    def evaluate(beta):
        score = (x @ beta).reshape(n, k)
        # Bound temporary memory of the portable conditional likelihood.
        if kernel is conditional:
            val = np.empty(n)
            ds = np.empty_like(score)
            for start in range(0, n, 128):
                sl = slice(start, start + 128)
                val[sl], ds[sl] = kernel(score[sl], y[sl])
        else:
            val, ds = kernel(score, y)
        diff = beta - reg
        return val.sum() + 0.5 * ridge * (diff @ diff), x.T @ ds.ravel() + ridge * diff

    result = minimize(
        evaluate,
        reg,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1.0e-10, "maxiter": 160, "maxcor": 24},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return {
        "terms": c,
        "training": n,
        "coefficient": (result.x / scale).tolist(),
        "regularization": float(ridge),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "gradient": float(np.abs(result.jac).max()),
    }


def two_heads(
    features, observed, pooled, *, kernel=conditional, ridge=35.0, threshold=5
):
    """Fit narrow and broad likelihoods centred at a common pooled estimate."""
    x = np.asarray(features, dtype="d")
    y = np.asarray(observed)
    width = y.sum(1)
    prior = np.zeros(x.shape[2])
    prior[: len(pooled["coefficient"])] = pooled["coefficient"]
    heads = []
    for rows in (width < threshold, width >= threshold):
        heads.append(
            optimise(x[rows], y[rows], prior=prior, ridge=ridge, kernel=kernel)
        )
    return heads


def utility(x, heads):
    """Return scores B x K x 1 x G. G is 1 for pooled or 2 for split size."""
    if isinstance(heads, dict):
        heads = [heads]
    beta = np.asarray([h["coefficient"] for h in heads], dtype="d").T
    fields = x[:, :, : len(beta)]
    return (fields @ beta)[:, :, None, :]
