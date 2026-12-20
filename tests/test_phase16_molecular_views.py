"""No weights or external molecular models are required."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch extension") from exc
from aigis.phase16.molecular_views import ViewModel, view_settings


class TestMolecularViews(unittest.TestCase):
    def model(self, lang=True):
        torch.manual_seed(83)
        config = view_settings(language=lang, align=lang)
        config.update(token=48, latent=64, graph=96, width=96)
        return ViewModel(config, 13)

    def data(self):
        n = 9
        return (
            torch.randint(0, 256, (n, 5, 256), dtype=torch.uint8),
            torch.randn(n, 2048),
            torch.arange(n) % 2 == 1,
            torch.randn(n, 768),
            torch.arange(n) % 3 == 1,
        )

    def test_representations(self):
        net = self.model()
        x = self.data()
        y, a, w, _v = net(*x, details=True)
        self.assertEqual(tuple(y.shape), (9, 6, 13))
        self.assertEqual(tuple(w.shape), (9, 8, 6))
        self.assertGreater(a.item(), 0.0)
        torch.testing.assert_close(w.sum(1), torch.ones(9, 6))
        self.assertFalse(w[~x[2], 6].any())
        self.assertFalse(w[~x[4], 7].any())
        (a + y.square().mean()).backward()
        for param in net.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_validity_masks(self):
        net = self.model().eval()
        x = self.data()
        with torch.no_grad():
            base = net(*x)[0]
            x[1][~x[2]] = 700.0
            x[3][~x[4]] = -700.0
            torch.testing.assert_close(base, net(*x)[0])
            torch.testing.assert_close(
                base[:1], net(*(v[:1] for v in x))[0], atol=2e-6, rtol=2e-5
            )
        with self.assertRaises(ValueError):
            net(x[0].float(), *x[1:])

    def test_language_ablation(self):
        net = self.model(False).eval()
        x = self.data()
        with torch.no_grad():
            y, aux, w, _ = net(*x, details=True)
            self.assertFalse(w[:, 7].any())
            self.assertEqual(aux.item(), 0.0)
            x[3].normal_()
            torch.testing.assert_close(y, net(*x)[0])
