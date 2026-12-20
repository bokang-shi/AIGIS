"""Generated-data checks for paired offsets."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.paired_offsets import fit, loss


class Pair(unittest.TestCase):
    def test_center(self):
        x = np.array([1.0, -1.0, 0.2, 0.1])
        w = np.array([0.1, 0.2, 0.4, 0.3])
        a = np.array([1, 1, 2])
        b = np.array([2, 3, 0])
        p = np.array([0.2, 0.3, 0.5])

        def fn(z):
            return loss(z, w, a, b, p, slope=0.7, bias=0.4)

        v, g = fn(x)
        num = []
        for delta in np.eye(4) * 1.0e-6:
            num.append((fn(x + delta)[0] - fn(x - delta)[0]) / 2.0e-6)
        np.testing.assert_allclose(g, num, atol=1.0e-8)
        self.assertTrue(v > 0.0)

    def test_antisymmetric(self):
        z = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, -1.0], [0.0, 0.0]])
        l = np.array([0, 2])
        r = np.array([1, 3])
        a = np.array([0])
        b = np.array([1])
        w = np.array([0.9, 0.1])
        p = np.array([1.0])
        fit0 = fit(z, l, r, w, a, b, p)
        fit1 = fit(z, l, r, w, a, b, p, bias=1.0)
        self.assertLess(abs(fit1[1]), abs(fit0[1]))
        np.testing.assert_allclose(fit(z, r, l, w, a, b, p), -fit0, atol=1.0e-7)
        with self.assertRaises(ValueError):
            fit(z, r, l, w, a, b + 1, p)
