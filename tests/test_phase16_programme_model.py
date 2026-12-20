"""Small CPU forward/backward example without study records."""

import unittest

try:
    import torch
    from aigis.phase16.programme_model import ProgrammeModel, disjoint_loss
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Optional torch module unavailable")
class TestProgramme(unittest.TestCase):
    def test_conditional_training(self):
        torch.manual_seed(57)
        net = ProgrammeModel(8, 24, 8)
        code = torch.randint(256, (12, 5, 256), dtype=torch.uint8)
        r = torch.randn(8, 8)
        d = torch.arange(12)
        t = d % 8
        w = torch.ones(12)
        y = (d % 2).float()
        paired = torch.tensor([[1, 3], [2, 0]])
        loss = disjoint_loss(
            net,
            code,
            r,
            d,
            t,
            y,
            torch.zeros(12),
            w,
            paired,
            paired + torch.tensor([2, 0]),
            t.roll(3),
            w,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(net.response.weight.grad.norm().item(), 0.0)
        self.assertGreater(net.coverage.weight.grad.norm().item(), 0.0)
        net.eval()
        out = net(code, r[t])
        self.assertEqual(out.shape, (12, 4))
        torch.testing.assert_close(
            out[:2], net(code[:2], r[t[:2]]), atol=1.0e-5, rtol=1.0e-5
        )
