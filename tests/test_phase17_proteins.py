"""Small analytic fixtures. No fitted resources are required."""

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as e:
    if e.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch extension") from e

from aigis.phase16.molecular_views import view_settings
from aigis.phase17.interpolation import covariance, weights_for_query
from aigis.phase17.predictor import molecular_scores, restore, tensors
from aigis.phase17.receptor import ConditionedViews


class TestConditionalViews(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(520)
        c = view_settings()
        c.update(
            width=72,
            latent=48,
            token=32,
            graph=96,
            receptor_rank=19,
            receptor_width=63,
            cross_width=17,
        )
        self.net = ConditionedViews(c, 15, 12)
        self.rx = torch.randn(15, 12)
        self.s = torch.randn(15, 2)
        self.net.receptor.calibrate(self.rx)
        self.inp = tensors(
            torch.randint(0, 256, (9, 5, 256), dtype=torch.uint8),
            torch.randn(9, 2048),
            torch.randn(9, 768),
            "cpu",
        )
        self.inp[2][:3] = False
        self.inp[4][5:] = False

    def test_frozen_catalogue_and_new_protein_axis(self):
        net = self.net.eval()
        mixed, fixed, shared, _, trust = net(self.inp, self.rx, self.s)
        self.assertEqual(tuple(mixed.shape), (9, 6, 15))
        self.assertEqual(tuple(trust.shape), (9, 3, 15))
        historical, _ = net.molecule(*self.inp)
        torch.testing.assert_close(fixed, historical)
        forced = net(
            self.inp, self.rx, self.s, torch.ones((1, 1, 15), dtype=torch.bool)
        )[0]
        torch.testing.assert_close(shared, forced)
        first = molecular_scores(net, self.inp, self.rx, catalogue_support=self.s)
        torch.testing.assert_close(first["mass"].sum(1), torch.ones(9))
        rx = torch.randn(23, 12)
        one = molecular_scores(net, self.inp, rx, block_size=4)
        joint = molecular_scores(net, self.inp, rx, block_size=23)
        solo = molecular_scores(net, tuple(x[:1] for x in self.inp), rx, block_size=3)
        for name in one:
            torch.testing.assert_close(one[name], joint[name], atol=2.0e-5, rtol=1.0e-5)
            torch.testing.assert_close(
                one[name][:1], solo[name], atol=2.0e-5, rtol=1.0e-5
            )
        with torch.no_grad():
            net.molecule.heads.fill_(float("nan"))
            dy, alpha = net.score_unseen(self.inp, rx, explain=True)
        torch.testing.assert_close(dy[:, 2], one["response"])
        self.assertTrue(torch.isfinite(dy).all())
        self.assertEqual(alpha.shape, (9, 8, 23))
        self.assertEqual(alpha[:3, 6].abs().max().item(), 0.0)
        self.assertEqual(alpha[5:, 7].abs().max().item(), 0.0)
        torch.testing.assert_close(alpha.sum(1), torch.ones(9, 23))

    def test_train_and_load(self):
        net = self.net
        z, p, r, aux, _ = net(self.inp, self.rx, self.s)
        (z.square().mean() + p.square().mean() + r.square().mean() + aux).backward()
        for param in net.parameters():
            self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all())
        net.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pt"
            torch.save(
                {"config": net.c, "state": net.state_dict(), "support": self.s}, path
            )
            model, support, axis = restore(path)
            self.assertIsNone(axis)
            p = molecular_scores(net, self.inp, self.rx, catalogue_support=self.s)
            q = molecular_scores(model, self.inp, self.rx, catalogue_support=support)
            torch.testing.assert_close(p["mass"], q["mass"])

    def test_gram(self):
        x = torch.tensor([[[[1]], [[3]], [[4]]]], dtype=torch.uint8)
        k = covariance(x, [1])
        expected = torch.tensor([[[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]])
        torch.testing.assert_close(k, expected)
        u, v = weights_for_query(k, 0.25)
        torch.testing.assert_close(u, torch.tensor([[0.4, 0.0]]))
        torch.testing.assert_close(v, torch.tensor([0.8]))
        with self.assertRaises(ValueError):
            weights_for_query(k, -1)
