"""Generated-data checks for controlled exchange."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.controlled_exchange import changes, select


class Price(unittest.TestCase):
    def test_cost(self):
        x = np.array([[2, 3, 4, 5]])
        z = np.array([[2, 3, 8, 9]])
        y = np.array([[2, 3, 4, 6]])
        keys = np.array([[4, 5, 7, 8, 9]])
        s = np.array([[1.0, 0.5, 0.1, 1.3, 1.1]])
        u = np.array([[0.03, 0.1, 0.0, 0.2, 0.0]])
        g, r = changes(x, z, keys, s, u, prefix=2)
        np.testing.assert_allclose(g, [[0.3, 0.6]])
        np.testing.assert_allclose(r, [[0.0, 0.1]])
        np.testing.assert_array_equal(select(y, z, g, r, 0.0), z)
        np.testing.assert_array_equal(select(y, z, g, r, 10.0), [[2, 3, 8, 6]])
        with self.assertRaises(ValueError):
            changes(x, z, keys, -s, u, prefix=2)

    def test_unmodified(self):
        x = np.array([[1, 2, 3]])
        y = np.array([[1, 2, 7]])
        t = np.array([[2, 3, 4, 5]])
        q = np.zeros_like(t, dtype=float)
        g, r = changes(x, x, t, q, q, prefix=1)
        np.testing.assert_array_equal(select(y, x, g, r, 0.0), y)
