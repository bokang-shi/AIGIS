import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import torch

    from aigis.phase17.pairs.conditional_kernel import (
        ConditionalEpisode,
        InteractionMap,
        compressed_predict,
    )


class TestConditional(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.rng = lambda *s: torch.randn(*s, dtype=torch.double)
        a = self.rng(31, 10)
        self.K = a @ a.T + 0.37 * torch.eye(31, dtype=torch.double)
        self.L = torch.linalg.cholesky(self.K)
        self.cross = self.rng(15, 10) @ a.T
        self.y = self.rng(31, 2)
        self.U = self.rng(31, 5).requires_grad_(True)
        self.V = self.rng(15, 5).requires_grad_(True)

    def test_direct_fit_and_gradient(self):
        for include in (False, True):
            strength = 21.0
            ep = ConditionalEpisode.from_factor(
                self.L, self.cross, self.y, include_intercept=include
            )
            f = ep.predict(self.U, self.V, strength)
            g = compressed_predict(
                self.L,
                self.cross,
                self.y,
                self.U,
                self.V,
                strength,
                include_intercept=include,
            )
            A = self.K + self.U @ self.U.T / strength
            q = self.cross + self.V @ self.U.T / strength
            t = torch.linalg.solve(A, self.y)
            v = torch.linalg.solve(A, t.new_ones((len(t), 1)))
            mu = t.sum(0) / v.sum()
            direct = q @ (t - v * mu) + (mu if include else 0.0)
            for value in (f, g):
                torch.testing.assert_close(value, direct, rtol=1e-9, atol=1e-9)
            a = torch.autograd.grad(f.square().sum(), (self.U, self.V))
            b = torch.autograd.grad(direct.square().sum(), (self.U, self.V))
            for left, right in zip(a, b):
                torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-9)

    def test_conditional_shifts_and_rejected_strength(self):
        a = ConditionalEpisode.from_factor(self.L, self.cross, self.y)
        b = ConditionalEpisode.from_factor(self.L, self.cross, self.y + 3.0)
        torch.testing.assert_close(
            a.predict(self.U, self.V, 5.0), b.predict(self.U, self.V, 5.0)
        )
        with self.assertRaises(ValueError):
            a.predict(self.U, self.V, 0.0)

    def test_predictions_independent_of_roster(self):
        x, y = self.rng(10, 13), self.rng(18, 7)
        d = torch.randint(0, len(x), (12,))
        p = torch.randint(0, len(y), (12,))
        for group in (
            "gated",
            "product",
            "hybrid",
            "additive",
            "ligand",
            "receptor",
            "tangent",
        ):
            model = (
                InteractionMap(x.shape[1], y.shape[1], 12, 5, mode=group)
                .double()
                .eval()
            )
            whole = model(x, y, d, p)
            part = model(x, y, d[:4], p[:4])
            torch.testing.assert_close(whole[:4], part)
            self.assertEqual(tuple(whole.shape), (12, 5))


if __name__ == "__main__":
    unittest.main()
