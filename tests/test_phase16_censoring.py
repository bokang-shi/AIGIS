import importlib.util
import unittest

import numpy as np
from aigis.phase16.censoring import fit_bounds, truncated_mean


@unittest.skipUnless(importlib.util.find_spec("scipy"), "optional SciPy dependency")
class CensoringTest(unittest.TestCase):
    def test_tail_behaviour(self):
        means = truncated_mean([0.0, 0.0], [0.0, 0.0], [1, -1], 1.0)
        np.testing.assert_allclose(means, np.sqrt(2 / np.pi) * np.array([1.0, -1.0]))
        extreme = truncated_mean([-20.0, 20.0], [1.0, -1.0], [1, -1], 0.5)
        self.assertTrue(np.isfinite(extreme).all())
        self.assertGreater(extreme[0], 1.0)
        self.assertLess(extreme[1], -1.0)

    def test_exact_fit(self):
        k = np.array([[1.0, 0.3], [0.3, 1.0]])
        y = np.array([0.4, -0.1])
        direct = np.linalg.solve(k + 0.2 * np.eye(2), y)
        np.testing.assert_allclose(fit_bounds(k, y, [0, 0]), direct)
        np.testing.assert_allclose(fit_bounds(k, y, [1, -1], iterations=0), direct)
        lower, upper = k @ fit_bounds(k, y, [1, -1])
        self.assertGreater(lower, y[0])
        self.assertLess(upper, y[1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit_bounds([[1.0]], [np.nan], [1])
        with self.assertRaises(ValueError):
            fit_bounds([[1.0]], [0.0], [2])


if __name__ == "__main__":
    unittest.main()
