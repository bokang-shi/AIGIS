"""Generated-data checks for role loss."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy", "lightgbm"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.exchange_fit import predict
from aigis.phase17.ligands.role_loss import RoleComparison, fit


class RoleTest(unittest.TestCase):
    def test_derivatives(self):
        y = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
        enabled = np.ones(y.shape, bool)
        enabled[1, 1] = False
        roles = RoleComparison.build(y, enabled, 2)
        self.assertEqual(len(roles.row), 5)
        prior = np.zeros(y.shape, float)
        _, g, h = roles.derivatives(prior)
        np.testing.assert_allclose(h.sum(1), [1.0, 2.0 / 3.0, 0.0])
        np.testing.assert_allclose(g.sum(1), 0.0)
        scores = np.random.default_rng(8).normal(size=y.shape)
        v, g, h = roles.derivatives(scores)
        np.testing.assert_allclose(roles.derivatives(scores + 8.0)[0], v)
        eps = 1.0e-5
        for i, j in np.ndindex(scores.shape):
            q = np.zeros(scores.shape)
            q[i, j] = eps
            plus = roles.derivatives(scores + q)
            minus = roles.derivatives(scores - q)
            self.assertAlmostEqual(
                (plus[0][i] - minus[0][i]) / (2.0 * eps), g[i, j], places=8
            )
            self.assertAlmostEqual(
                (plus[1][i, j] - minus[1][i, j]) / (2.0 * eps), h[i, j], places=8
            )

    def test_fit(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(210, 12))
        y = x > 0.55
        use = np.ones(y.shape, bool)
        use[:, 0] = False
        m = fit({"feature": x}, np.arange(180), y, use, 4, rounds=6)
        p = predict(m, {"feature": x}, np.arange(180, 210), "conditioned")
        self.assertGreater(p[y[180:]].mean(), p[~y[180:]].mean() + 0.1)
