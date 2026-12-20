import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import torch

    from aigis.phase17.pairs.covariance_scores import crossed_action, derivative


class CovarianceTests(unittest.TestCase):
    def test_finite_difference(self):
        torch.manual_seed(859)

        def gram(n, m):
            x = torch.randn(n, m, dtype=torch.double)
            return x @ x.T

        def inverse(matrix):
            h = torch.linalg.inv(matrix)
            e = h.sum(1)
            return h - e[:, None] * e[None, :] / e.sum()

        pairs = torch.tensor(
            [
                [0, 0],
                [1, 1],
                [0, 2],
                [3, 1],
                [2, 2],
                [3, 0],
                [3, 0],
                [4, 3],
                [5, 3],
                [6, 4],
            ]
        )
        d, t = pairs.T
        nr = 7
        r = gram(10, 4)[:, :nr]
        a = r[:nr] + 0.3 * torch.eye(nr, dtype=torch.double)
        q = r[nr:]
        x = gram(7, 2)[:, :4]
        p = gram(5, 3)[:, :3]
        k = x[d[:, None], d[:nr]] * p[t[:, None], t[:nr]]
        y = torch.randn(nr, dtype=torch.double)
        h = inverse(a)
        b = h @ y
        w = h.new_zeros((4, 3))
        w.index_put_((d[:nr], t[:nr]), b, accumulate=True)
        act = crossed_action(x, [p], d, t, w)
        torch.testing.assert_close(act[:, 0], k @ b)
        g = derivative(act[nr:], act[:nr], lambda v: q @ h @ v)

        def f(step):
            return (q + step * k[nr:]) @ inverse(a + step * k[:nr]) @ y

        fd = (f(1.0e-6) - f(-1.0e-6)) / (2.0e-6)
        torch.testing.assert_close(g[:, 0], fd, rtol=2.0e-6, atol=2.0e-6)


if __name__ == "__main__":
    unittest.main()
