"""Separate drug-level evidence from protein-specific evidence.

A donor bank supplies the following four raw scores. The first is the
mean signed response over donors. The second is an optional potency prior
specific to the ligand. The third is the change from the mean response
after weighting donors by protein similarity. The fourth is the analogous
change for observation propensity. Learn the drug and pair gates jointly
without permitting the drug gate to observe the candidate protein.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .adaptive_bridge import _pairs


def _clean(x):
    a = np.asarray(x, float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected a matrix with finite values.")
    return a


def _norm(x, mean, sd):
    if x.shape[1] != len(mean):
        raise ValueError("Feature dimensions changed after training.")
    return np.ascontiguousarray(np.clip((x - mean) / sd, -4.0, 4.0))


def _candidate(theta, xl, xp, scores, coefficient):
    k = xl.shape[1] + 1
    drug = xl @ theta[1:k] + theta[0]
    link = xp @ theta[k + 1 :] + theta[k]
    p, q = expit(drug), expit(link)
    a, b, r, v = scores.T
    marginal = coefficient[0] * a + coefficient[1] * b
    delta = coefficient[2] * r - coefficient[3] * v
    molecule = p * marginal
    pair = coefficient[3] * v + q * delta
    return molecule, pair, p, q, marginal, delta, drug, link


@dataclass
class SeparatedPolicy:
    means: tuple
    sds: tuple
    coefficient: np.ndarray
    weights: np.ndarray
    offset: float
    spread: float

    def predict(self, scores, drug_features, pair_features):
        """Return the correction, the two components and two gate weights."""
        values = [_clean(v) for v in (scores, drug_features, pair_features)]
        if len({len(v) for v in values}) != 1:
            raise ValueError("Use aligned candidate rows.")
        s, l, x = [_norm(v, a, b) for v, a, b in zip(values, self.means, self.sds)]
        a, b, p, q = _candidate(self.weights, l, x, s, self.coefficient)[:4]
        return (a + b - self.offset) / self.spread, a, b, p, q


def fit_policy(
    scores,
    drug_features,
    pair_features,
    y,
    compound,
    protein,
    *,
    coefficient=(0.65, 0.35, 0.9, 1.0),
    reg=0.015,
    pair_weight=(0.20, 0.15),
    role=None,
    guide=0.0,
    rank_scale=0.5,
    fixed=None,
    training_offset=None,
):
    """Fit the policy using only training rows, with optional programme supervision.

    Set role to 1 for observations from a measured-active/weak programme
    and 0 for a reported/unreported programme. When guide is zero, the
    policy uses no programme labels even in training. The guide is a
    training-only source of supervision. No group or source identifiers
    enter the prediction function.
    """
    values = [_clean(v) for v in (scores, drug_features, pair_features)]
    y = np.asarray(y, float)
    if (
        y.ndim != 1
        or set(y.tolist()) != {0.0, 1.0}
        or any(len(v) != len(y) for v in values)
    ):
        raise ValueError("Expected aligned outputs and binary labels.")
    if len(compound) != len(y) or len(protein) != len(y) or values[0].shape[1] != 4:
        raise ValueError("Need exactly four scores and aligned entity IDs.")
    if (
        reg <= 0
        or guide < 0
        or rank_scale <= 0
        or min(pair_weight) < 0
        or sum(pair_weight) > 1
    ):
        raise ValueError("Invalid penalty, scaling or weights.")
    coefficient = np.asarray(coefficient, float)
    if coefficient.shape != (4,) or not np.isfinite(coefficient).all():
        raise ValueError("Use four finite coefficients.")
    # Only the first two scores and ligand features may affect the marginal term.
    _, first, reverse = np.unique(compound, return_index=True, return_inverse=True)
    for v in (values[0][:, :2], values[1]):
        if not np.allclose(v, v[first][reverse], rtol=1.0e-5, atol=1.0e-7):
            raise ValueError(
                "The drug-only branch received candidate-dependent information."
            )
    if guide:
        role = np.asarray(role, float)
        if role.shape != y.shape or set(role) != {0.0, 1.0}:
            raise ValueError("Guide training requires both reference roles.")
        mass = 0.5 * role / role.sum() + 0.5 * (1 - role) / (1 - role).sum()
    means = tuple(x.mean(0) for x in values)
    sds = tuple(x.std(0).clip(1.0e-8) for x in values)
    s, l, x = [_norm(v, a, b) for v, a, b in zip(values, means, sds)]
    k = l.shape[1] + 1
    penalty = np.full(2 + l.shape[1] + x.shape[1], reg)
    penalty[[0, k]] *= 0.12
    intercept = np.log(y.mean() / (1 - y.mean()))
    if training_offset is not None:
        extra = np.asarray(training_offset, float)
        if extra.shape != y.shape or not np.isfinite(extra).all():
            raise ValueError("Expected one finite cross-fitted offset per row.")
        intercept = intercept + extra
    pairs = []
    for idx, w in zip((compound, protein), pair_weight):
        if not w:
            continue
        a = _pairs(np.asarray(idx), y)
        if a is not None:
            pairs.append((w, a))
    point = 1.0 - sum(w for w, _ in pairs)

    def objective(theta):
        a, b, p, q, marginal, delta, drug, link = _candidate(
            theta, l, x, s, coefficient
        )
        f = rank_scale * (a + b) + intercept
        h = point * (expit(f) - y) / len(y)
        v = point * np.mean(np.logaddexp(0.0, f) - y * f)
        for weight, (i, j, w) in pairs:
            diff = f[j] - f[i]
            v += weight * (w @ np.logaddexp(0.0, diff))
            g = weight * w * expit(diff)
            h += np.bincount(j, weights=g, minlength=len(y)) - np.bincount(
                i, weights=g, minlength=len(y)
            )
        dl = rank_scale * h * marginal * p * (1 - p)
        dx = rank_scale * h * delta * q * (1 - q)
        if guide:
            v += guide * (
                mass
                @ (np.logaddexp(0, drug) + np.logaddexp(0, link) - (drug + link) * role)
            )
            dl += guide * mass * (p - role)
            dx += guide * mass * (q - role)
        gradient = np.r_[dl.sum(), dl @ l, dx.sum(), dx @ x]
        return v + 0.5 * ((penalty * theta) @ theta), gradient + penalty * theta

    theta = np.zeros_like(penalty)
    if fixed is not None:
        if len(fixed) != 2 or min(fixed) < 0 or max(fixed) > 1:
            raise ValueError("Need two gate probabilities.")
        probabilities = np.clip(fixed, 1.0e-12, 1.0 - 1.0e-12)
        theta[[0, k]] = np.log(probabilities / (1 - probabilities))
    else:
        fit = minimize(
            objective,
            theta,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 120, "ftol": 2.0e-9, "gtol": 3.0e-6},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        theta = fit.x
    d, p = _candidate(theta, l, x, s, coefficient)[:2]
    return SeparatedPolicy(
        means,
        sds,
        coefficient,
        theta,
        float((d + p).mean()),
        max(0.12, float((d + p).std())),
    )
