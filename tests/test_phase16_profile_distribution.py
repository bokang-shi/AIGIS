import unittest
from itertools import product

import numpy as np
from aigis.phase16.profile_distribution import calibrate, components, estimate, reweight
from scipy.special import expit


def test_coefficients_match_enumeration():
    rng = np.random.default_rng(107)
    z = rng.normal(0.0, 3.0, size=(5, 9, 3))
    z[0, 0, :] = 1000.0
    z[1, 6, :] = -1000.0
    weights = rng.dirichlet([1, 2, 3], size=5)
    mass, joint = components(z, weights, (1, 2, 4, 6))
    y = np.array(list(product([0, 1], repeat=9)))
    b = np.searchsorted((1, 2, 4, 6), y.sum(1), side="right")
    for i in range(len(z)):
        p = expit(z[i])
        probabilities = np.where(y[:, :, None], p, 1.0 - p).prod(1) @ weights[i]
        bins = probabilities[:, None] * np.eye(5)[b]
        np.testing.assert_allclose(mass[i], bins.sum(0), atol=1.0e-11)
        np.testing.assert_allclose(joint[i], y.T @ bins, atol=1.0e-11)


def test_independent_rank_is_invariant_to_every_positive_width_tilt():
    rng = np.random.default_rng(19)
    z = rng.normal(0.0, 3.0, size=(28, 64, 1))
    p = expit(z[:, :, 0])
    mass, joint = components(z, np.ones((len(z), 1)))
    q = mass * np.exp(rng.normal(0.0, 2.0, size=mass.shape))
    result = reweight(mass, joint, q)
    np.testing.assert_array_equal(np.argsort(result, axis=1), np.argsort(p, axis=1))


def test_exact_population_and_null_examples():
    prior = np.array([0.1, 0.2, 0.7])
    perfect = np.eye(3)[np.repeat(np.arange(3), [30, 64, 6])]
    np.testing.assert_allclose(
        estimate(perfect, prior), (perfect.sum(0) + 2.0 * prior) / 102.0, atol=1.0e-7
    )
    null = np.tile(prior, (100, 1))
    np.testing.assert_allclose(estimate(null, prior), prior)
    cal = calibrate(perfect, np.repeat([0, 1, 3], [30, 64, 6]), (1, 2))
    assert np.all(cal.predict(perfect).max(1) > 0.99)


class TestProfileDistribution(unittest.TestCase):
    test_coefficients_match_enumeration = staticmethod(
        test_coefficients_match_enumeration
    )
    test_independent_rank_is_invariant_to_every_positive_width_tilt = staticmethod(
        test_independent_rank_is_invariant_to_every_positive_width_tilt
    )
    test_exact_population_and_null_examples = staticmethod(
        test_exact_population_and_null_examples
    )
