import unittest
from itertools import product

import numpy as np
from aigis.phase16.profile_cardinality import (
    adjust_width,
    conditional,
    count_law,
    include,
    marginals,
    transitions,
)
from scipy.special import expit, softmax


def test_conditional_against_full_enumeration():
    rng = np.random.default_rng(50)
    z = rng.normal(0.0, 4.0, size=(14, 9))
    y = rng.uniform(size=z.shape) < 0.46
    y[0] = False
    y[1] = True
    cost, derivative = conditional(z, y)
    shifted, sd = conditional(z + 1.0e3, y)
    np.testing.assert_allclose(shifted, cost, atol=1.0e-10)
    np.testing.assert_allclose(sd, derivative, atol=1.0e-10)
    profiles = np.array(list(product([0, 1], repeat=z.shape[1])))
    for i, s in enumerate(y):
        allowed = profiles[profiles.sum(1) == s.sum()]
        exact = softmax(allowed @ z[i])
        truth = (allowed == s).all(1)
        np.testing.assert_allclose(cost[i], -np.log(exact[truth].sum()), atol=1.0e-10)
        np.testing.assert_allclose(derivative[i], exact @ allowed - s, atol=1.0e-10)


def test_preserves_original_law_and_two_regimes():
    rng = np.random.default_rng(72)
    z = rng.normal(0.0, 1.7, size=(6, 8, 3))
    weights = rng.dirichlet([1, 1, 1], size=len(z))
    law = count_law(z, weights)
    expected = (expit(z) * weights[:, None, :]).sum(2)
    raw = marginals(z[:, :, :, None], law)
    np.testing.assert_allclose(expected, raw, atol=1.0e-11)
    u = np.stack((z, -z), axis=-1)
    profiles = np.array(list(product([0, 1], repeat=z.shape[1])))
    assert np.isclose(law.sum(), len(z))
    d = profiles.sum(1)
    out = marginals(u, adjust_width(law, 2.0, 4), 4)
    for row in range(len(z)):
        p = expit(z[row])
        base = np.where(profiles[:, :, None], p, 1.0 - p).prod(1) * weights[row]
        base[d >= 4] *= 2.0
        base /= base.sum()
        exact = np.zeros(profiles.shape[1])
        for q in np.unique(d):
            subset = profiles[d == q]
            for s in range(z.shape[2]):
                frac = softmax(subset @ u[row, :, s, int(q >= 4)])
                exact += base[d == q, s].sum() * (frac @ subset)
        np.testing.assert_allclose(exact, out[row], atol=1.0e-11)


def test_preserves_total_count_and_reverses_preference():
    rng = np.random.default_rng(56)
    z = rng.uniform(-250.0, 250.0, size=(11, 64))
    _, t = transitions(z)
    law = rng.dirichlet(np.ones(65), size=11)
    out = include(t, law)
    np.testing.assert_allclose(out.sum(1), law @ np.arange(65), atol=1.0e-8)


class TestProfileCardinality(unittest.TestCase):
    test_conditional_against_full_enumeration = staticmethod(
        test_conditional_against_full_enumeration
    )
    test_preserves_original_law_and_two_regimes = staticmethod(
        test_preserves_original_law_and_two_regimes
    )
    test_preserves_total_count_and_reverses_preference = staticmethod(
        test_preserves_total_count_and_reverses_preference
    )
