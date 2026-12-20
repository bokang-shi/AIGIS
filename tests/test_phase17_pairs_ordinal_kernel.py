"""Synthetic tests. No molecular assets are needed."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import numpy as np
    import torch

    from aigis.phase17.pairs.ordinal_kernel import (
        KernelSolver,
        RankingRisk,
        Risk,
        _edges,
    )


class OrdinalTests(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(831)
        self.d = np.repeat(np.arange(7), 5)
        self.t = np.tile(np.arange(5), 7)
        self.y = g.integers(2, size=len(self.d))
        a = g.standard_normal((7, 4))
        b = g.standard_normal((5, 3))
        h = (a[self.d, :, None] * b[self.t, None, :]).reshape(len(self.y), -1)
        self.kernel = torch.tensor(
            h @ h.T / 12 + 0.2 * np.eye(len(h)), dtype=torch.float64
        )
        self.settings = [
            Risk("flat"),
            Risk("mix", 0.35, 0.5, 1.0, 0.2),
            Risk("special", 0.8, 0.1, 0.25),
        ]
        self.risk = RankingRisk(self.y, self.d, self.t, self.settings)

    def test_exact_gradient_and_bound(self):
        v = torch.linspace(-1.0, 1.0, steps=len(self.y) * 3, dtype=torch.float64)
        v = v.view(-1, 3).requires_grad_()
        a = self.risk.objective(v).sum()
        expected = torch.autograd.grad(a, v)[0]
        grad = self.risk.gradient(v)
        torch.testing.assert_close(grad, expected)
        g = torch.Generator().manual_seed(1182)
        direction = torch.randn(v.shape, generator=g, dtype=v.dtype) * 0.1
        actual = self.risk.objective(v + direction).sum()
        self.assertLessEqual(
            float(actual.detach()),
            float(
                (
                    a + (grad * direction).sum() + 0.125 * direction.square().sum()
                ).detach()
            )
            + 1.0e-8,
        )

    def test_degree(self):
        l, r, w = _edges(self.d, self.y)
        self.assertTrue(np.all(self.d[l] == self.d[r]))
        self.assertTrue(np.all(self.y[l] > self.y[r]))
        self.assertLessEqual(np.bincount(np.r_[l, r], np.r_[w, w]).max(), 1.0 + 1.0e-10)

    def test_solver(self):
        model = KernelSolver(self.kernel, 0.5)
        h = model.fit(self.risk, (10, 240))
        x = h[240]
        torch.testing.assert_close(x.predict(self.kernel), x.scores)
        torch.testing.assert_close(
            x.coefficient.sum(0), torch.zeros(3, dtype=self.kernel.dtype)
        )
        self.assertLess(float(x.gradient_inf.max()), 5.0e-6)
        b = h[10]

        def loss(v):
            return self.risk.objective(v.scores) + model.ridge / 8.0 * (
                v.coefficient * (self.kernel @ v.coefficient)
            ).sum(0)

        self.assertTrue(torch.all(loss(x) <= loss(b) + 1.0e-9).item())
        alt = RankingRisk(self.y, self.d, self.t, [self.settings[1]])
        separate = model.fit(alt, (240,))[240]
        torch.testing.assert_close(separate.scores, x.scores[:, 1:2])
        torch.testing.assert_close(
            x.predict(self.kernel[:1]), x.predict(self.kernel)[:1]
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Risk("invalid", 0.6, 0.5)
        with self.assertRaises(ValueError):
            RankingRisk(np.ones_like(self.y), self.d, self.t, self.settings)
        with self.assertRaises(ValueError):
            KernelSolver(self.kernel, 0.0)


if __name__ == "__main__":
    unittest.main()
