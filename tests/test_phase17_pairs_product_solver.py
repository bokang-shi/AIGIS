import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import torch

    from aigis.phase17.pairs.product_solver import ProductSystem


class ProductTests(unittest.TestCase):
    def test_duplicates_and_missing_receptor(self):
        torch.manual_seed(139)
        x = torch.randn(13, 7, dtype=torch.double)
        z = torch.randn(8, 5, dtype=torch.double)
        a = torch.randint(0, 13, (57,))
        t = torch.randint(0, 7, (57,))
        y = torch.randn(57, 3, dtype=torch.double)
        kernel = (x[a] @ x[a].T) * (z[t] @ z[t].T)
        w = 1.0 + torch.rand_like(y)
        expected = torch.column_stack(
            [torch.linalg.solve(kernel + torch.diag(v), u) for u, v in zip(y.T, w.T)]
        )
        fit = ProductSystem(x, z @ z.T, a, t, block=6)
        torch.testing.assert_close(fit.action(y), kernel @ y)
        beta, err = fit.solve(y, w, steps=(240,), tolerance=1.0e-10)[240]
        self.assertLess(float(err.max()), 1.0e-8)
        torch.testing.assert_close(beta, expected, rtol=1e-7, atol=1e-7)
        v = fit.predict(beta, x, z @ z.T, a, t, batch=5)
        torch.testing.assert_close(v, kernel @ expected, atol=1.0e-7, rtol=1.0e-7)


if __name__ == "__main__":
    unittest.main()
