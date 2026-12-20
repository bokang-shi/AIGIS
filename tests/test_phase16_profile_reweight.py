import unittest

import numpy as np
from aigis.phase16.profile_reweight import CONDITIONS, fit, objective
from aigis.phase16.profile_update import update
from scipy.special import expit, softmax


class TestReweight(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(246)
        self.z = rng.normal(size=(24, 7, 5))
        self.w = softmax(rng.normal(size=(24, 5)), axis=1)
        self.x = rng.normal(size=(24, 7, 4))
        self.y = rng.binomial(1, expit(self.x[:, :, 1] - 0.3))
        self.t = rng.normal(size=4)

    def test_curvature(self):
        for law in ("joint", "fixed"):

            def f(theta, mode=law):
                return objective(self.x, self.z, self.w, self.y, theta, mode, 0.1)

            _loss, g, h = f(self.t)
            self.assertGreater(np.linalg.eigvalsh(h).min(), 0.0)
            for j, d in enumerate(np.eye(4) * 1.0e-5):
                l, d1, _ = f(self.t - d)
                r, d2, _ = f(self.t + d)
                self.assertAlmostEqual((r - l) / 2.0e-5, g[j], 7)
                np.testing.assert_allclose((d2 - d1) / 2.0e-5, h[j], atol=1.0e-7)

    def test_fit_and_analytic_posterior(self):
        for law in CONDITIONS:
            model, history = fit(self.x, self.z, self.w, self.y, law)
            self.assertLess(history[-1][0], -0.1)
            self.assertLess(history[-1][1], 1.0e-5)
            z, w = model.posterior(self.z, self.w, self.x)
            if law == "independent":
                self.assertEqual(z.shape[-1], 1)
            elif law == "fixed":
                np.testing.assert_array_equal(w, self.w)
            else:
                zs, ws = update(self.z, self.w, z[:, :, 0] - self.z[:, :, 0], 1.0)
                np.testing.assert_allclose(zs, z, atol=1.0e-13)
                np.testing.assert_allclose(ws, w, atol=1.0e-13)


if __name__ == "__main__":
    unittest.main()
