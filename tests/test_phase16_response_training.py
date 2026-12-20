"""Synthetic training tests. PyTorch is optional for non-training workflows."""

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from aigis.phase16 import response_training as model


@unittest.skipIf(torch is None, "Requires the optional PyTorch dependency")
class TestSupervision(unittest.TestCase):
    def test_contrast_swaps_sign(self):
        generator = torch.Generator().manual_seed(52)
        z = torch.rand(4, 8, generator=generator)
        u, v = torch.rand(2, 4, 2, 9, generator=generator)
        options = {"gate": 0.6, "modulation": torch.ones(8), "scale": torch.ones(4, 1)}
        a, _ = model.receptor_contrast(z, u, v, **options)
        b, _ = model.receptor_contrast(z, v, u, **options)
        torch.testing.assert_close(a, -b)

    def test_measured_supervision(self):
        o = torch.zeros(2, 3, requires_grad=True)
        h = torch.zeros(2, 3, requires_grad=True)
        loss = model.recognition_losses(
            o,
            h,
            torch.tensor([0, 2]),
            torch.tensor([0, 1]),
            torch.tensor([3.0, float("nan")]),
            dose_weight=0.3,
            gain=2.0,
            factor=1.0,
            weak_discount=0.1,
            observation_weight=0.25,
            detach=True,
        )
        loss.sum().backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(h.grad[0, 0] > 0)
        self.assertTrue(h.grad[1, 2] < 0)
        self.assertEqual(torch.count_nonzero(h.grad).item(), 2)
        self.assertEqual(torch.count_nonzero(o.grad).item(), 6)

    def test_direction_and_change(self):
        a = torch.ones(4)
        b = -a
        params = {
            "offset": 0.1,
            "gain": 1.0,
            "temperature": 1.0,
            "orientation": 0.25,
            "repulsion": 0.1,
            "slope": 0.5,
            "partial": 0.25,
            "level": 0.1,
        }
        good = model.contrast_losses(a, a, b, a, b, a, b, a, **params)
        poor = model.contrast_losses(b, b, a, b, a, a, b, a, **params)
        self.assertTrue((good < poor).all())


if __name__ == "__main__":
    unittest.main()
