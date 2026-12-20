"""Refine identity preferences within a latent profile, fixing its size law.

No gradient modifies the fitted probability of reporting a particular
number of targets. Full density learning and response-discrimination
learning remain separately interpretable.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .profile_cardinality import conditional, count_law


def conditional_states(states, weights, memberships):
    """State posterior conditioned only on the training set cardinality."""
    d = np.asarray(memberships).sum(1).astype("i")
    out = []
    for start in range(0, len(states), 128):
        sl = slice(start, start + 128)
        idx = np.arange(len(d[sl]))
        a = count_law(states[sl], weights[sl])[idx, :, d[sl]]
        if np.any(a.sum(1) <= 0.0):
            raise ArithmeticError("Impossible count under source")
        out.append(a / a.sum(1, keepdims=True))
    return np.concatenate(out)


def conditional_mix(correction, base, temperature, posterior, y, *, kernel=conditional):
    """Marginalise latent states in the set likelihood and differentiate.

    The observed target count determines the nuisance normalisation.
    A single additive correction per target is shared between all states.
    State utilities have one shared scale. Set its value to one and all
    additive corrections to zero to recover the original conditional law.
    """
    n, k, s = base.shape
    cost = np.empty((n, s))
    weight = np.asarray(posterior, dtype="d")
    if (
        weight.shape != (n, s)
        or (weight < 0).any()
        or not np.allclose(weight.sum(1), 1.0)
    ):
        raise ValueError("Expected conditional latent probabilities")
    grad = np.empty((s, n, k))
    step = 128 if kernel is conditional else n
    for j in range(s):
        for first in range(0, n, step):
            sl = slice(first, first + step)
            u = correction[sl] + temperature * base[sl, :, j]
            cost[sl, j], grad[j, sl] = kernel(u, y[sl])
    with np.errstate(divide="ignore"):
        logp = np.log(weight) - cost
    normal = logsumexp(logp, axis=1)
    assignment = np.exp(logp - normal[:, None])
    grad *= assignment.T[:, :, None]
    return -normal, grad.sum(0), np.einsum("sij,ijs->i", grad, base)


def refine(x, y, z, post, *, prior=None, kernel=conditional, ridge=35.0, progress=None):
    """Fit an offset to a frozen classifier using its held predictions only."""
    n, k, q = x.shape
    if not n or x.shape[:2] != z.shape[:2] or y.shape != x.shape[:2]:
        raise ValueError("One held state tensor and label vector required per slate")
    scale = np.maximum(np.sqrt(np.einsum("abc,abc->c", x, x) / (n * k)), 0.25)
    arr = np.ascontiguousarray(x.reshape(n * k, q) / scale)
    ref = np.zeros(q + 1)
    ref[-1] = 1.0
    if prior is not None:
        key = prior["coefficient"]
        ref[: len(key)] = scale[: len(key)] * key
        ref[-1] = prior["temperature"]
    base = np.asarray(z, dtype="d")
    labels = np.asarray(y, dtype="u1")

    def objective(w):
        offset = (arr @ w[:-1]).reshape(n, k)
        losses, dr, dt = conditional_mix(
            offset, base, w[-1], post, labels, kernel=kernel
        )
        diff = w - ref
        loss = losses.sum() + 0.5 * ridge * (diff @ diff)
        gradient = np.r_[arr.T @ dr.ravel(), dt.sum()] + ridge * diff
        if progress is not None:
            progress(loss, w[-1])
        return loss, gradient

    fit = minimize(
        objective,
        ref,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * q + [(0.0, None)],
        options={"maxcor": 24, "ftol": 1.0e-9, "maxiter": 150},
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    return {
        "terms": q,
        "training": n,
        "coefficient": (fit.x[:-1] / scale).tolist(),
        "temperature": float(fit.x[-1]),
        "iterations": int(fit.nit),
        "objective": float(fit.fun),
        "regularization": float(ridge),
        "gradient": float(np.abs(fit.jac).max()),
    }


def refine_utilities(x, z, heads):
    """Apply pooled or count-specific offsets to an entire state tensor."""
    if isinstance(heads, dict):
        heads = [heads]
    output = []
    for spec in heads:
        beta = np.asarray(spec["coefficient"], dtype="d")
        shift = x[:, :, : len(beta)] @ beta
        output.append(spec["temperature"] * z + shift[:, :, None])
    return np.stack(output, axis=-1)
