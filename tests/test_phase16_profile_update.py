import unittest
from itertools import product

import numpy as np
from aigis.phase16.profile_update import log_factors, statistics, strength, update
from scipy.special import expit, softmax


class TestUpdate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(871)
        self.z = rng.normal(size=(7, 5, 4))
        self.w = softmax(rng.normal(size=(7, 4)), axis=1)
        self.d = rng.normal(size=(7, 5))
        self.y = rng.integers(2, size=(7, 5))

    def test_all_sets(self):
        patterns = np.array(list(product([0, 1], repeat=5)))

        def law(z, w):
            p = expit(z)[:, None, :, :]
            mask = patterns[None, :, :, None] > 0
            return (np.prod(np.where(mask, p, 1.0 - p), axis=2) * w[:, None, :]).sum(2)

        before = law(self.z, self.w)
        after = law(*update(self.z, self.w, self.d, 0.35))
        expected = softmax(np.log(before) + 0.35 * self.d @ patterns.T, axis=1)
        np.testing.assert_allclose(after, expected, rtol=2.0e-14, atol=2.0e-14)

    def test_derivatives_and_optimum(self):
        def loss(a):
            return statistics(self.z, self.w, self.d, self.y, a)

        d = 1.0e-5
        minus = loss(0.31 - d)
        plus = loss(0.31 + d)
        mid = loss(0.31)
        self.assertAlmostEqual((plus[0] - minus[0]) / (2 * d), mid[1], 8)
        self.assertAlmostEqual((plus[1] - minus[1]) / (2 * d), mid[2], 8)
        a = strength(self.z, self.w, self.d, self.y)
        self.assertTrue(0.0 <= a <= 1.0)
        self.assertLessEqual(
            loss(a)[0], min(loss(r)[0] for r in np.linspace(0.0, 1.0, 91)) + 1.0e-9
        )

    def test_no_shift(self):
        z, w = update(self.z, self.w, self.d, 0.0)
        np.testing.assert_array_equal(z, self.z)
        np.testing.assert_allclose(w, self.w)
        with self.assertRaises(ValueError):
            update(z, w, self.d, 1.1)
        self.assertLessEqual(np.abs(log_factors(self.d * 20.0, self.d)).max(), 6.0)


if __name__ == "__main__":
    unittest.main()
