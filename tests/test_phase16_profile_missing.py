import unittest
from itertools import product

import numpy as np
from aigis.phase16.profile_cardinality import count_law
from aigis.phase16.profile_missing import corrected, estimate, evidence, fit
from scipy.special import expit


def test_known_missed_mass():
    rng = np.random.default_rng(250)
    z = rng.normal(size=(4, 8, 2))
    weights = rng.dirichlet(np.ones(2), size=len(z))
    laws = count_law(z, weights)
    ix = np.array([[0, 1, 6], [2, 4, 5], [4, 7, 2], [0, 6, 7]])
    width = np.arange(9)
    # An external constant number of additional labels is known only in
    # this synthetic check. Enumerate the exact total-AP denominator.
    missed = 3
    c = np.broadcast_to(width / (width + missed), (len(z), 9))
    a, b = corrected(z[:, :, :, None], laws, ix, c)
    profiles = np.array(list(product([0, 1], repeat=8)))
    for i, subset in enumerate(ix):
        p = expit(z[i])
        probs = np.where(profiles[:, :, None], p, 1.0 - p).prod(1) @ weights[i]
        tilted = probs / (profiles.sum(1) + missed)
        x = profiles[:, subset]
        pooled = x.T @ (x * tilted[:, None])
        np.fill_diagonal(pooled, 0.0)
        np.testing.assert_allclose(a[i], tilted @ profiles, atol=1.0e-12)
        np.testing.assert_allclose(b[i], pooled, atol=1.0e-12)


def test_estimator_needs_no_query_denominator():
    rng = np.random.default_rng(8)
    p = rng.uniform(size=(80, 32))
    x = evidence(p, rng.integers(0, 200, (80, 32)))
    model = fit(x, rng.integers(1, 9, 80), np.full(80, 10))
    scores = estimate(x[:3, :], model, 32)
    assert scores.shape == (3, 33) and ((scores > 0) & (scores <= 1)).all()


class TestProfileMissing(unittest.TestCase):
    test_known_missed_mass = staticmethod(test_known_missed_mass)
    test_estimator_needs_no_query_denominator = staticmethod(
        test_estimator_needs_no_query_denominator
    )
