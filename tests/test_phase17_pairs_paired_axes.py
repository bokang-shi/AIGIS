import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import torch

    from aigis.phase17.pairs.paired_axes import compose, coupled_axes, precondition


class AxesTests(unittest.TestCase):
    def test_recovery(self):
        torch.manual_seed(107)
        x, p, w = (
            torch.randn(*s, dtype=torch.double) for s in [(21, 8), (13, 5), (8, 5)]
        )
        a, b = precondition(x), precondition(p)
        y, z, _s = coupled_axes(a, b, w, 5)
        c, d = x - a[0], p - b[0]
        torch.testing.assert_close((c @ y) @ (d @ z).T, c @ w @ d.T)
        u, v = c[:10] @ y, d[:10] @ z
        torch.testing.assert_close(
            compose(u, v, "tensor"),
            compose(u, v, "symmetric") + compose(u, v, "alternating"),
        )
        torch.testing.assert_close(
            compose(u, v, "alternating"), -compose(v, u, "alternating")
        )
        torch.testing.assert_close(
            compose(u, v, "paired").sum(1), ((c[:10] @ w) * d[:10]).sum(1)
        )


if __name__ == "__main__":
    unittest.main()
