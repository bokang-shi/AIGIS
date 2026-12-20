"""Deterministic opposing preferences with a fixed receptor offset."""

import importlib.util
import unittest

import numpy as np
from aigis.phase16.worst_call import correct, fit_worst


class OppositeTest(unittest.TestCase):
    def test_swap(self):
        x = np.array([[1.0, 2.0], [-1.0, 2.0]])
        weight = [1.0, -0.3]
        base = np.array([0.5, 1.0])
        actual = correct(x, weight, base)
        np.testing.assert_allclose(actual, -correct(-x, weight, -base))
        np.testing.assert_allclose(actual, correct(x, weight) + base / 3.0)
        with self.assertRaises(ValueError):
            correct(x, [1.0])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "fitting requires scipy")
    def test_opposing_compounds(self):
        x = np.array([[1.0, 2.0], [-1.0, 2.0], [0.7, 2.0], [-0.7, 2.0]])
        y = np.array([1.0, -1.0, 1.0, -1.0])
        pairs = [[0, 1], [2, 3]]
        a = fit_worst(x, y, pairs, [0.0, 1.0])
        b = fit_worst(-x, -y, [[1, 0], [3, 2]], [0.0, 1.0])
        np.testing.assert_allclose(a, b)
        self.assertTrue(np.all(y * correct(x, a) > 0))
        with self.assertRaises(ValueError):
            fit_worst(x, y, [[0, 2]], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
