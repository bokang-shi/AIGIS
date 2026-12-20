"""Synthetic invariance and gradient checks for the contrast reader."""

import unittest

try:
    import torch
    from aigis.phase16.contrast_reader import Reader
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "PyTorch is optional")
class TestContrastReader(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(39)
        self.x = torch.randn(11, 18, 17)
        self.net = Reader()
        with torch.no_grad():
            for layer in [self.net.map[-1], self.net.read[-1]]:
                layer.weight.normal_(std=0.22)

    def test_odd_and_zero(self):
        x = self.x.clone()
        a = self.net(x)
        x[..., 6:11] *= -1
        torch.testing.assert_close(a, -self.net(x))
        x[..., 6:11] = 0
        torch.testing.assert_close(self.net(x), torch.zeros(len(a)))

    def test_axis_order(self):
        p = torch.randperm(self.x.size(1))
        a = self.net(self.x)
        torch.testing.assert_close(a, self.net(self.x[:, p]))
        torch.testing.assert_close(a[:2], self.net(self.x[:2]))

    def test_prior(self):
        f = Reader("prior")
        a = f(self.x)
        x = self.x.clone()
        x[..., :6] += torch.randn_like(x[..., :6])
        torch.testing.assert_close(f(x), a)

    def test_gradient(self):
        self.net(self.x).sum().backward()
        self.assertGreater(self.net.map[-1].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(self.net.read[-1].weight.grad.abs().sum().item(), 0.0)
