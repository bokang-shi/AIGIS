import unittest

import numpy as np
from aigis.phase16.profile_null import common_shift
from aigis.phase16.profile_ranking import moments, optimal_order
from scipy.special import expit


class CoverageTest(unittest.TestCase):
    def test_matched(self):
        rng = np.random.default_rng(37650)
        w = rng.dirichlet(np.ones(8), size=25)
        z = rng.normal(-3.0, 3.0, (25, 64, 8)) + rng.normal(0.0, 2.0, (25, 1, 8))
        original = expit(z)
        q = expit(common_shift(z, w))
        p = (w[:, None, :] * original).sum(2)
        np.testing.assert_allclose(q.sum(1), original.sum(1), atol=2.0e-8, rtol=0.0)
        np.testing.assert_allclose((w[:, None, :] * q).sum(2), p, atol=2.0e-8, rtol=0.0)
        expected = np.argsort(-p, axis=1)
        self.assertTrue(np.all(np.argsort(-q, axis=1) == expected[:, :, None]))
        rows = np.arange(len(q))[:, None]
        idx = expected[:, :10][:, ::-1]
        a, b = moments(q, w, idx)
        slots, _ = optimal_order(a[rows, idx], b)
        np.testing.assert_array_equal(idx[rows, slots], expected[:, :10])

    def test_exact(self):
        rng = np.random.default_rng(7142)
        z = rng.normal(-2.0, 1.0, (34, 44, 1)) + rng.normal(0.0, 2.0, (34, 1, 5))
        w = rng.dirichlet(np.ones(5), size=34)
        np.testing.assert_allclose(common_shift(z, w), z, atol=1.0e-6, rtol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
