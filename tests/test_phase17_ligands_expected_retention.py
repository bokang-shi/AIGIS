"""Generated-data checks for expected retention."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import itertools

import numpy as np

from aigis.phase17.ligands.assay.expected_retention import contributions, difference


class Retention(unittest.TestCase):
    def test_exhaustive(self):
        p = np.array([[0.2, 0.7, 0.3, 1.0, 0.99], [0.0, 0.01, 0.6, 0.7, 0.9]])
        expected = np.zeros_like(p)
        for bits in itertools.product((0, 1), repeat=p.shape[1]):
            if sum(bits):
                weight = np.where(bits, p, 1.0 - p).prod(1)
                expected += weight[:, None] * bits / sum(bits)
        np.testing.assert_allclose(contributions(p), expected)
        np.testing.assert_allclose(contributions(p, batch=1), expected)
        np.testing.assert_allclose(difference(p, p, 2.0), -expected)

    def test_degenerate(self):
        x = np.array([[0.0] * 64, [1.0] * 64, [0.2] * 64])
        y = contributions(x)
        np.testing.assert_allclose(y[0], 0.0)
        np.testing.assert_allclose(y[1], 1.0 / 64)
        np.testing.assert_allclose(y[2], (1.0 - 0.8**64) / 64)
        np.testing.assert_allclose(contributions(x[:, :1]), x[:, :1])
        with self.assertRaises(ValueError):
            contributions(x + 1.0)

    def test_changes_one_hit_weight(self):
        x = np.array([[0.7, 0.0, 0.0], [0.7, 0.99, 0.98]])
        c = contributions(x)
        self.assertGreater(c[0, 0], c[1, 0])
        self.assertEqual(c[0, 0], 0.7)
