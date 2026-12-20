"""Order targets using a shared score learned from assay-matched comparisons.

Both orientations are implied by the sign of the difference, so a single
function can score an arbitrary candidate without its comparison partner.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def weights(document, molecule):
    """Each study unit has equal mass, split equally across its compounds."""
    _, group = np.unique(document, return_inverse=True)
    _, ix, back, rep = np.unique(
        molecule, return_index=True, return_inverse=True, return_counts=True
    )
    if not np.all(document[ix[back]] == document):
        raise ValueError("Use one study per compound")
    total = np.bincount(group[ix])
    return 1.0 / len(total) / total[group] / rep[back]


def learn(x, left, right, w, *, ridge=0.003):
    if x.ndim != 2 or left.shape != right.shape or left.shape != w.shape or left.ndim != 1:
        raise ValueError("Inconsistent design and pairs")
    if (
        not len(left)
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
        or ridge <= 0
    ):
        raise ValueError("Invalid objective")
    if np.any(
        (left == right) | (left < 0) | (right < 0) | (left >= len(x)) | (right >= len(x))
    ):
        raise ValueError("Each contrast must compare distinct valid candidate cells")
    delta = x[left].astype("d") - x[right]
    mass = w / w.sum()
    scale = np.sqrt(mass @ np.square(delta)).clip(0.05)
    delta /= scale

    def obj(beta):
        margin = delta @ beta
        loss = mass @ np.logaddexp(0.0, -margin) + 0.5 * ridge * (beta @ beta)
        grad = ridge * beta - (mass * expit(-margin)) @ delta
        return loss, grad

    opt = minimize(
        obj,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 2.0e-7, "maxiter": 300, "ftol": 1.0e-11},
    )
    if not opt.success:
        raise ArithmeticError(opt.message)
    return opt.x / scale
