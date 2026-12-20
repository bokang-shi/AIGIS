"""Generated-data checks for neighbourhood."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.ligands.neighbourhood import FIELDS, balanced, signals


class Neighbours(unittest.TestCase):
    def test_unique_series_and_locality(self):
        y = csr_matrix(
            np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        )
        ref = np.array([[0, 1, 2], [1, 2, 3]])
        series = np.array([5, 5, 1, 7])
        sim = np.array([[0.95, 0.93, 0.76], [0.9, 0.85, 0.81]])
        ids = np.array([[1, 2, 3], [2, 1, 0]])
        x, top, v = signals(y, ref, sim, series, ids, top=2)
        x0, a, b = signals(y, ref[:1], sim[:1], series, ids[:1], top=2)
        np.testing.assert_allclose(x[:1], x0)
        np.testing.assert_array_equal(top[:1], a)
        np.testing.assert_allclose(v[:1], b)
        self.assertEqual(top[0, 0], 1)
        self.assertEqual(x[0, 2, FIELDS.index("mass")], 0)
        self.assertAlmostEqual(x[0, 0, FIELDS.index("log_series")], np.log(2.0), 6)
        self.assertAlmostEqual(x[0, 0, FIELDS.index("log_count")], np.log(3.0), 6)
        self.assertLess(
            x[0, 0, FIELDS.index("balanced")], x[0, 0, FIELDS.index("mass")]
        )
        w, down = balanced(ref, sim, series)
        np.testing.assert_allclose(down[0], [2**-0.5, 2**-0.5, 1])
        np.testing.assert_allclose(w.sum(1), 1.0, atol=1.0e-6)
        with self.assertRaises(ValueError):
            signals(y, ref, sim[:, ::-1], series, ids, top=2)
