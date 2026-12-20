import unittest
from itertools import product

import numpy as np
from aigis.phase16.profile_size_fit import optimise
from aigis.phase16.profile_state_fit import conditional_mix, conditional_states
from scipy.special import expit


def test_conditional_mixture_likelihood():
    rng = np.random.default_rng(908)
    n, k, m = 5, 8, 3
    z = rng.normal(size=(n, k, m))
    y = (rng.uniform(size=(n, k)) < 0.4).astype("u1")
    w = rng.dirichlet(np.ones(m), size=n)
    posterior = conditional_states(z, w, y)
    offset = np.zeros(y.shape)
    loss, du, dt = conditional_mix(offset, z, 1.0, posterior, y)
    profiles = np.array(list(product([0, 1], repeat=k)))
    for i, truth in enumerate(y):
        observed = profiles[profiles.sum(1) == truth.sum()]
        p = expit(z[i])
        law = np.prod(np.where(observed[:, :, None], p, 1.0 - p), axis=1) @ w[i]
        observed_law = law[(observed == truth).all(1)].sum()
        np.testing.assert_allclose(loss[i], -np.log(observed_law / law.sum()))
    eps = 1.0e-5

    def objective(dx, t):
        return conditional_mix(dx, z, t, posterior, y)[0]

    direction = rng.normal(size=y.shape)
    slope = (objective(direction * eps, 1.0) - objective(-direction * eps, 1.0)) / (
        2.0 * eps
    )
    np.testing.assert_allclose(slope, (du * direction).sum(1), atol=1.0e-8)
    temp = (objective(offset, 1.0 + eps) - objective(offset, 1.0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(temp, dt, atol=1.0e-8)


def test_source_coefficients():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(150, 12, 2))
    y = (
        rng.uniform(size=x.shape[:2]) < expit(1.2 * x[:, :, 0] - 0.45 * x[:, :, 1])
    ).astype("u1")
    fit = optimise(x, y, ridge=1.0)
    assert fit["coefficient"][0] > 0.8 and fit["coefficient"][1] < -0.2
    assert fit["gradient"] < 1.0e-3


class TestProfileStateFit(unittest.TestCase):
    test_conditional_mixture_likelihood = staticmethod(
        test_conditional_mixture_likelihood
    )
    test_source_coefficients = staticmethod(test_source_coefficients)
