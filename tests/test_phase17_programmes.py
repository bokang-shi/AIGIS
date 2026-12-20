"""Mathematical and indexing tests of the variable-receptor assay model."""

import itertools
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from aigis.phase16.molecular_views import view_settings
    from aigis.phase17.programmes import (
        PanelViews,
        Programmes,
        panel_defaults,
        programme_loss,
    )


@unittest.skipUnless(torch is not None, "Needs torch")
class LatentPanels(unittest.TestCase):
    @staticmethod
    def example():
        torch.manual_seed(2041)
        p = torch.randn(3, 3, dtype=torch.float64).log_softmax(1)
        v = torch.randn(3, 3, 5, dtype=torch.float64)
        return Programmes(p, v, torch.randn_like(v), torch.randn_like(v) * 0.2)

    def test_marginal_and_recall(self):
        z = self.example()
        logits = z.marginal()
        shape = (3, 6, 5)
        self.assertEqual(logits.shape, shape)
        mass = z.log_probability.exp()
        obs = z.exposure.sigmoid()
        active = obs * z.response.sigmoid()
        seen = torch.einsum("bk,bkt->bt", mass, obs)
        records = torch.einsum("bk,bkt->bt", mass, active)
        torch.testing.assert_close(seen, logits[:, 1].sigmoid())
        torch.testing.assert_close(records, logits[:, 0].exp())
        torch.testing.assert_close(records / seen, logits[:, 2].sigmoid())
        expected = torch.zeros_like(records)
        for state in itertools.product([False, True], repeat=5):
            item = torch.tensor(state)
            potential = torch.where(item, active, 1 - active).prod(-1)
            expected += (mass * potential).sum(1)[:, None] * item / max(1, sum(state))
        torch.testing.assert_close(z.expected_share(quadrature=True).exp(), expected)
        self.assertTrue((z.expected_share().exp() <= expected + 1.0e-9).all())

    def test_unique_measured_targets_and_channel_masks(self):
        z = self.example()
        labs = torch.tensor(
            [[0, 0, 0, 1], [0, 0, 1, 0], [0, 2, 1, 0], [1, 0, 2, 1], [2, 4, 0, 0]]
        )
        sign = torch.tensor([1.0, 1.0, -1.0])
        p, a = programme_loss(z, sign, labs)
        vis = z.exposure.sigmoid()
        known = torch.zeros(3, 5, dtype=torch.bool)
        known[labs[:, 0], labs[:, 1]] = True
        likelihood = torch.where(known[:, None], vis, 1.0 - vis).prod(2)
        exact = (z.log_probability.exp() * likelihood).sum(1).log()
        torch.testing.assert_close(
            p, -(exact / known.sum(1).to(torch.float64).pow(0.82)).mean()
        )
        r = labs.clone()
        r[3, 3] = 0
        for option in [True, False]:
            self.assertEqual(
                programme_loss(z, sign, r, independent=option),
                programme_loss(z, sign, labs, independent=option),
            )
        self.assertGreater(a.item(), 0.0)

    def test_exposure_gradient_and_no_false_weak(self):
        z = self.example()
        z.exposure.requires_grad_(True)
        z.response.requires_grad_(True)
        labels = torch.tensor([[0, 0, 0, 0], [1, 3, 2, 1], [2, 1, 1, 1]])
        p, q = programme_loss(z, torch.ones(3), labels)
        q.backward()
        self.assertIsNone(z.exposure.grad)
        self.assertGreater(z.response.grad[0, :, 0].min().item(), 0)
        self.assertEqual(z.response.grad[1].abs().sum().item(), 0)
        self.assertEqual(z.response.grad[0, :, 1:].abs().sum().item(), 0)
        p.backward()
        self.assertGreater(z.exposure.grad.abs().sum().item(), 0)

    def test_transfer_and_train(self):
        torch.manual_seed(404)
        c = view_settings()
        c.update(
            panel_defaults(),
            width=48,
            latent=32,
            graph=52,
            token=24,
            heads=4,
            depth=1,
            mixdepth=1,
            protein_width=48,
            latent_rank=16,
        )
        net = PanelViews(c, 7, 11)
        z = torch.randn(19, 11)
        net.programme.calibrate(z[:7])
        args = (
            torch.randint(256, (5, 5, 256), dtype=torch.uint8),
            torch.randn(5, 2048),
            torch.tensor([True, True, True, False, True]),
            torch.randn(5, 768),
            torch.tensor([False, True, True, True, True]),
        )
        counts = torch.arange(7)
        u, _raw, shared, h, frac, loss = net.components(args, z[:7], counts)
        labs = torch.tensor(
            [
                [0, 0, 0, 0],
                [0, 1, 1, 1],
                [1, 3, 2, 1],
                [2, 4, 0, 0],
                [3, 4, 1, 0],
                [4, 0, 0, 1],
            ]
        )
        y, m = programme_loss(h, torch.ones(5), labs)
        (u.square().mean() + loss + y + m).backward()
        self.assertEqual(frac.shape, (5, 2, 7))
        self.assertTrue(torch.isfinite(shared).all())
        for block in [
            net.programme.route,
            net.programme.view_attention[1].weight,
            net.programme.basis.weight,
            net.heads,
            net.channels,
        ]:
            self.assertTrue(torch.isfinite(block.grad).all())
            self.assertGreater(block.grad.abs().sum(), 0.0)
        net.eval()
        expected = net.score_external(args, z, block=4)
        pred = net(*args, descriptors=z)
        torch.testing.assert_close(expected, pred, atol=2.0e-5, rtol=2.0e-5)
        net.heads.data.fill_(float("nan"))
        torch.testing.assert_close(
            expected, net(*args, descriptors=z), atol=2.0e-5, rtol=2.0e-5
        )
        permutation = torch.randperm(len(z))
        torch.testing.assert_close(
            expected[:, :, permutation],
            net(*args, descriptors=z[permutation]),
            atol=2.0e-5,
            rtol=2.0e-5,
        )
