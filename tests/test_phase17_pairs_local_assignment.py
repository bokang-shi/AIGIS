import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import torch

    from aigis.phase17.pairs.local_assignment import TokenAssignment, transport


class AssignmentTests(unittest.TestCase):
    def test_mass(self):
        torch.manual_seed(1403)
        score = torch.randn(3, 7, 11, dtype=torch.double, requires_grad=True)
        x = transport(score, 48)
        torch.testing.assert_close(x.sum(-1), torch.full_like(x[:, :, 0], 1.0 / 7))
        torch.testing.assert_close(x.sum(-2), torch.full_like(x[:, 0], 1.0 / 11))
        x.square().sum().backward()
        self.assertTrue(torch.isfinite(score.grad).all())

    def test_permutation(self):
        torch.manual_seed(511)
        a, b = torch.randn(6, 5, 3), torch.randn(8, 10, 4)
        u, v = torch.tensor([0, 1, 4, 2]), torch.tensor([4, 6, 1, 4])
        for mode in ("row", "joint", "marginal", "balanced", "residual", "additive"):
            m = TokenAssignment(3, 4, width=12, rank=6, mode=mode).eval()
            x = m(a, b, u, v)
            y = m(a[:, torch.randperm(5)], b[:, torch.randperm(10)], u, v)
            torch.testing.assert_close(x, y, atol=3.0e-6, rtol=3.0e-5)
            torch.testing.assert_close(
                x[:1], m(a, b, u[:1], v[:1]), atol=3.0e-6, rtol=3.0e-5
            )
        with self.assertRaises(ValueError):
            transport(a, 0)


if __name__ == "__main__":
    unittest.main()
