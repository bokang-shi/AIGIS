"""Generated-data checks for conditional dose."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.conditional_dose import (
    conditionals,
    direction,
    estimate,
    probability,
)


class Resolve(unittest.TestCase):
    def test_probability(self):
        rng = np.random.default_rng(77)
        z = rng.normal(size=(302, 4))
        y = (z[:, 3] + rng.normal(size=302)) > 0.0
        trained = estimate(z, y, np.arange(302) // 3)
        result = probability(z, trained)
        self.assertGreater(result[y].mean(), result[~y].mean())
        self.assertTrue(np.all((result > 0) & (result < 1)))

    def test_exposure(self):
        p = np.array([[0.8, 0.2, 0.65], [0.3, 0.5, 0.6]])
        r = np.array([[1.0, 1.0, 0.8], [1.0, 0.75, 0.4]])
        m = np.array([[1.0, 0.0, 0.0], [0.45, 0.3, 0.2]])
        s, n, a = direction(p, r, m)
        rev = direction(1.0 - p, r, m)
        self.assertAlmostEqual(a[0, 0, 1], 0.60)
        self.assertAlmostEqual(n[0], 0.68)
        self.assertEqual(s[0, 2], 0.0)
        np.testing.assert_allclose(s, -rev[0], atol=1.0e-12)
        np.testing.assert_allclose(n, rev[1], atol=1.0e-12)
        np.testing.assert_allclose(a, -a.transpose(0, 2, 1))
        np.testing.assert_allclose(s.sum(1), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(direction(p * 0.0 + 0.5, r, m)[0], 0.0)

    def test_repeated_observations(self):
        e = np.array(
            [
                (2, 8, 1, 1, 2),
                (2, 8, 1, 1, 2),
                (2, 8, 1, 2, 2),
                (2, 7, 1, 1, 2),
                (3, 7, 1, 1, 2),
            ],
            dtype=[(k, "i4") for k in ("parent", "target", "doc", "kind", "endpoint")],
        )
        q, pos, g = conditionals(
            e, np.array([2]), np.array([[8, 7]]), np.array([1, -1, 1, -1, -1])
        )
        np.testing.assert_array_equal(q, [0, 0, 0])
        np.testing.assert_array_equal(pos, [0, 0, 1])
        np.testing.assert_array_equal(g, [0, 1, -1])
