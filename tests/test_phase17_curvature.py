"""Synthetic checks for profile fitting and pair-independent response scoring."""

import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("Requires scipy")
else:
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    from aigis.phase17.curvature.fisher import Profiled
    from aigis.phase17.curvature.iterative import Nonlinear
    from aigis.phase17.curvature.routing import evaluate
    from aigis.phase17.cycles.circulation import oriented, solve
    from aigis.phase17.cycles.model import Support
    from aigis.phase17.cycles.randomise import matched


class TestCurvature(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8271)
        self.drug, self.target = np.indices((8, 5)).reshape(2, -1)
        self.y = ((self.drug + 2 * self.target) % 5 < (2 + self.drug % 2)).astype(int)
        a, b, m = oriented(self.drug, self.target, self.y)
        self.a, self.b = a[m], b[m]
        s = Support.prepare(self.drug, self.target, self.y)
        self.labels = self.y[m]
        self.controls = matched(s, 8, seed=722)
        self.F = rng.normal(size=(m.sum(), 7)) * 0.3
        self.query = rng.normal(size=(3, 7))
        self.G = self.F @ self.F.T
        self.Q = self.query @ self.F.T
        self.profile = Profiled(self.a, self.b, self.labels)
        self.H = self.profile.normal(self.G)

    def test_baseline(self):
        y = self.labels
        p = self.profile
        self.assertLess(p.graph.marginal_error(y - p.p), 2.0e-7)
        raw, sd, _ = solve(p.N, self.G, self.Q, y)
        res = p.run(self.H, self.Q, y, 0.0)
        np.testing.assert_allclose(res["raw"], raw, atol=1.0e-6)
        np.testing.assert_allclose(res["spread"], sd, atol=1.0e-6)

    def test_explicit_nuisance_system(self):
        # Direct weighted solve includes redundant intercepts. Compare
        # its fitted new-pair signal and influence norm after projection.
        a, b = self.a, self.b
        eye = np.eye(int(b.max()) + 1)
        X = np.column_stack((self.F, eye[a] + eye[b]))
        n = self.F.shape[1]
        p = self.profile.p
        w = p * (1.0 - p)
        A = X.T @ (w[:, None] * X)
        A[:n, :n] += 0.125 * np.eye(n)
        influence = self.query @ np.linalg.pinv(A)[:n] @ X.T
        ref = influence @ (self.labels - p)
        sd = np.sqrt(np.square(influence) @ w)
        fitted = self.profile.run(self.H, self.Q, self.labels)
        np.testing.assert_allclose(fitted["raw"][:, 0], 0.25 * ref, atol=1.0e-7)
        np.testing.assert_allclose(fitted["spread"], 0.5 * sd, atol=1.0e-7)

    def test_full_likelihood(self):
        a, b = self.a, self.b
        eye = np.eye(int(b.max()) + 1)
        X = np.column_stack((self.F, eye[a] + eye[b]))
        n = self.F.shape[1]

        def cost(coef):
            f = X @ coef
            ll = (
                np.logaddexp(0.0, (1.0 - 2.0 * self.labels) * f).sum()
                + 0.0625 * (coef[:n] ** 2).sum()
            )
            grad = X.T @ (expit(f) - self.labels)
            grad[:n] += 0.125 * coef[:n]
            return ll, grad

        opt = minimize(cost, np.zeros(X.shape[1]), method="BFGS", jac=True, tol=1.0e-10)
        fit = Nonlinear(a, b, self.G)
        first, last = fit.fit(self.labels, steps=(1, 512))
        raw, _, _ = solve(fit.N, self.G, self.Q, self.labels, 0.5)
        np.testing.assert_allclose(0.25 * (self.Q @ first[1]), raw, atol=1.0e-7)
        self.assertLess(last[-1][1], 1.0e-6)
        np.testing.assert_allclose(self.F.T @ last[1][:, 0], opt.x[:n], atol=1.0e-5)
        np.testing.assert_allclose(last[2][:, 0], X @ opt.x, atol=1.0e-5)

    def test_margins_required(self):
        y = self.labels.copy()
        y[0] = 1 - y[0]
        with self.assertRaises(ValueError):
            self.profile.run(self.H, self.Q, y)
        with self.assertRaises(ValueError):
            list(
                Nonlinear(self.a, self.b, self.G).fit(np.column_stack((self.labels, y)))
            )

    def test_new_queries_and_class_flip(self):
        rng = np.random.default_rng(844)
        matrices = {}
        for name, size in [("ligand", 8), ("local", 5), ("receptor", 5)]:
            A = rng.normal(size=(size, 6))
            A /= np.linalg.norm(A, axis=1, keepdims=True)
            matrices[name + "_kernel"] = A @ A.T
            matrices[name + "_query"] = rng.normal(size=(4, 6)) @ A.T

        def compute(negate=False, one=False):
            data = {
                name: (value[:1] if one and "query" in name else value)
                for name, value in matrices.items()
            }
            y = 1 - self.y if negate else self.y
            controls = 1 - self.controls if negate else self.controls
            return evaluate(self.drug, self.target, y, controls, **data, batch=2)

        full = compute()
        flipped = compute(negate=True)
        single = compute(one=True)
        self.assertEqual(full.routed.shape, (4, 9))
        np.testing.assert_allclose(full.routed[:1], single.routed, atol=1.0e-7)
        for k in ("routed", "unconstrained", "uniform", "fisher", "standardised"):
            np.testing.assert_allclose(
                getattr(full, k), -getattr(flipped, k), atol=1.0e-6
            )

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.profile.run(self.H, self.Q, self.labels, ridge=0.0)
        with self.assertRaises(ValueError):
            self.profile.run(self.H, self.Q, self.labels, strength=1.01)
        with self.assertRaises(ValueError):
            next(Nonlinear(self.a, self.b, self.G).fit(self.labels, steps=(-1,)))


if __name__ == "__main__":
    unittest.main()
