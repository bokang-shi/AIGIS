import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")
else:
    import torch

    from aigis.phase17.pairs.field_gate import InfluenceGate


class InferenceTests(unittest.TestCase):
    def test_gradient_and_batch(self):
        x = torch.randn(21, 8, 7)
        y = torch.randn(len(x))
        net = InfluenceGate(8, 7)
        self.assertFalse(torch.any(net(x, y)))
        (net(x, y) - y).square().mean().backward()
        with torch.no_grad():
            net.bias.weight.sub_(0.1 * net.bias.weight.grad)
            net.expert.sub_(0.1 * net.expert.grad)
        self.assertTrue(torch.any(net(x, y)))
        torch.testing.assert_close(net(x, y)[:1], net(x[:1], y[:1]))
        self.assertFalse(torch.any(net(torch.zeros_like(x), y)))


if __name__ == "__main__":
    unittest.main()
