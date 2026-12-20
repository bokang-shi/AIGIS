"""Generated-data checks for bounded gate."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.bounded_gate import contrasts, fit_gate, objective


class Bounded(unittest.TestCase):
    def test_gradient_and_inference(self):
        rng = np.random.default_rng(608)
        n, k = 70, 14
        z = rng.normal(size=(n, k))
        x = rng.normal(size=(n, k, 3))
        score = rng.normal(size=(n, k))
        pos = np.broadcast_to(np.arange(k), z.shape)
        y = (score + z * (x[:, :, 0] > 0.0) > 0.0).astype(int)
        i, j, w = contrasts(y, pos)
        beta = np.zeros(3)
        args = x.reshape(-1, 3), z.ravel(), score.ravel(), i, j, w, 0.4, 0.7, -1.1
        d = objective(beta, *args)[1]
        eps = np.eye(len(beta)) * 1.0e-6
        exact = [
            (objective(b, *args)[0] - objective(-b, *args)[0]) / 2.0e-6 for b in eps
        ]
        np.testing.assert_allclose(d, exact, atol=1.0e-7)
        prev = np.concatenate([x, score[..., None]], axis=2)
        fit = fit_gate(x, z, prev, score, y, pos, project=True)
        v, a = fit.apply(x, z, prev)
        self.assertTrue(np.all(a > 0.0) and np.all(a < 0.4))
        self.assertGreater(a[x[:, :, 0] > 0.8].mean(), a[x[:, :, 0] < -0.8].mean())
        np.testing.assert_allclose(v[:1], fit.apply(x[:1], z[:1], prev[:1])[0])
        self.assertLess(np.max(np.abs(v)), 1.0)
