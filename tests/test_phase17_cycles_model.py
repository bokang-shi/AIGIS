"""Small synthetic reversal and margin tests for conditional transfer."""

import itertools
import os
import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("Requires scipy")
else:
    import numpy as np
    from scipy.linalg import null_space

    from aigis.phase17.cycles.circulation import basis, oriented, solve
    from aigis.phase17.cycles.model import CycleModel, Support
    from aigis.phase17.cycles.randomise import matched


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.d = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 2])
        self.p = np.array([1, 2, 1, 2, 3, 4, 3, 4, 3, 4, 1, 2])
        self.y = np.tile([1, 0, 0, 1], 3)
        self.graph = Support.prepare(self.d, self.p, self.y)
        self.a, self.b, u = oriented(self.d, self.p, self.y)
        self.assertTrue(u.all())
        self.X = np.eye(max(self.b) + 1)[self.a] + np.eye(max(self.b) + 1)[self.b]

    def test_fixed_and_conflicting(self):
        g = Support.prepare(
            [0, 0, 1, 1, 1, 2, 2], [0, 1, 0, 1, 2, 2, 3], [0, 1, 1, 0, 1, 0, 1]
        )
        np.testing.assert_array_equal(g.rows, [0, 1, 2, 3])
        stripped = Support.prepare([0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1])
        self.assertFalse(len(stripped.rows))
        with self.assertRaises(ValueError):
            CycleModel.fit(stripped, np.eye(2), np.eye(2))
        with self.assertRaises(ValueError):
            Support.prepare([0, 0], [1, 1], [0, 1])
        h = Support.prepare([0, 0, 1, 1, 1], [0, 1, 0, 1, 1], [1, 0, 0, 1, 1])
        np.testing.assert_array_equal(h.rows, [0, 1, 2, 3])

    def test_closed_form(self):
        G = basis(self.a, self.b)
        Z = null_space(self.X.T)
        self.assertEqual(G.shape, Z.shape)
        np.testing.assert_array_equal(
            G.T @ self.X, np.zeros((G.shape[1], self.X.shape[1]))
        )
        rng = np.random.default_rng(2019)
        u = rng.normal(size=(len(self.y), 22))
        k = u @ u.T
        q = rng.normal(size=(7, 22)) @ u.T
        labels = np.column_stack(
            (self.y, self.y + self.X @ rng.normal(size=self.X.shape[1]))
        )
        value, deviation, coef = solve(G, k, q, labels)
        response = Z @ np.linalg.solve(Z.T @ k @ Z + 0.5 * np.eye(Z.shape[1]), Z.T)
        np.testing.assert_allclose(value[:, 0], q @ response @ self.y, atol=1e-10)
        np.testing.assert_allclose(value[:, 0], value[:, 1], atol=1e-10)
        np.testing.assert_allclose(
            deviation, np.linalg.norm(q @ response, axis=1), atol=1e-10
        )
        np.testing.assert_allclose(self.X.T @ coef, 0.0, atol=1e-10)

    def test_no_roster(self):
        rng = np.random.default_rng(945)
        d, p = (rng.normal(size=(k, 9)).astype("f") for k in (4, 5))
        kd, kp = d @ d.T, p @ p.T
        qd, qp = (rng.normal(size=(6, 9)).astype("f") @ x.T for x in (d, p))
        fitted = CycleModel.fit(self.graph, kd, kp)
        batch = fitted.evaluate(qd, qp)
        one = fitted.evaluate(qd[:1], qp[:1])
        self.assertAlmostEqual(float(batch.unit[0]), float(one.unit[0]), places=5)

        def center(k, q, indices):
            h = np.unique(indices)
            v = q[:, h] - k[np.ix_(h, h)].mean(axis=0)
            return (v - v.mean(1, keepdims=True))[:, np.searchsorted(h, indices)]

        K = kd[np.ix_(self.d, self.d)] * kp[np.ix_(self.p, self.p)]
        Q = center(kd, qd, self.d) * center(kp, qp, self.p)
        z, s, w = solve(basis(self.a, self.b), K, Q, self.y)
        np.testing.assert_allclose(batch.raw, z[:, 0], atol=2.0e-5)
        np.testing.assert_allclose(batch.sensitivity, s, atol=2.0e-5)
        np.testing.assert_allclose(fitted.weights, w[:, 0], atol=1.0e-6)
        with self.assertRaises(ValueError):
            fitted.evaluate(qd, qp, controls=np.ones((12, 1)))

    def test_model(self):
        support = Support.prepare([0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 1])
        model = CycleModel.fit(support, np.eye(2), np.eye(2))
        ligands = np.array([[0.8, 0.2], [0.8, 0.2], [0.2, 0.8], [0.2, 0.8]])
        proteins = np.array([[0.7, 0.3], [0.3, 0.7], [0.7, 0.3], [0.3, 0.7]])
        p = model.evaluate(ligands, proteins, controls=(1 - support.y[:, None]))
        np.testing.assert_array_equal(p.unit[:, 0] > 0, [True, False, False, True])
        np.testing.assert_allclose(p.unit[:, 1], -p.unit[:, 0])
        self.assertEqual(model.evaluate(np.ones((1, 2)), proteins[:1]).unit[0], 0.0)

    def validate(self, library, draws, gap):
        exact = np.array(list(itertools.product([0, 1], repeat=len(self.y))))
        valid = exact[np.all(exact @ self.X == self.y @ self.X, axis=1)]
        h = matched(self.graph, draws, seed=1921, gap=gap, library=library)
        self.assertTrue(np.all(h.T @ self.X == self.y @ self.X))
        np.testing.assert_allclose(h.mean(1), valid.mean(0), atol=0.045)
        self.assertEqual(len(np.unique(h.T, axis=0)), len(valid))

    def test_exact_tiny_graph(self):
        self.validate(None, 2048, 8)

    @unittest.skipUnless(os.environ.get("CYCLE_LIBRARY"), "Optional C++ sampler")
    def test_native_sampler(self):
        self.validate(os.environ["CYCLE_LIBRARY"], 8192, 32)
