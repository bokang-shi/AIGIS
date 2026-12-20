"""Synthetic regression tests for chemical and protein-specific response heads."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch extension") from exc
from aigis.phase16.chemical_states import ChemicalStates, calibration_loss, integrate
from aigis.phase16.protein_routes import Facet, complementary_loss


class MolecularHeadTest(unittest.TestCase):
    def setUp(self):
        self.ctx = torch.random.fork_rng(devices=[])
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        torch.manual_seed(275)
        self.c = {
            "latent": 32,
            "graph": 32,
            "drop": 0.12,
            "contexts": 0,
            "factor": 8,
            "width": 32,
            "input": 0.1,
            "normalize": "perview",
            "joint": 0.16,
            "depth": 1,
            "view": 0.17,
            "mask": 0.07,
            "rank": 8,
            "bio": 0.76,
            "gate": "dynamic",
            "margin": 0.25,
            "temperature": 1.0,
            "readout": "multisite",
        }
        self.fp = torch.randint(256, (6, 5, 256), dtype=torch.uint8)
        self.g = torch.randn(6, 2048)
        self.avail = torch.tensor([True, False] * 3)
        self.y = torch.tensor(
            [
                [0, 0, 0, 1],
                [0, 1, 0, 0],
                [0, 1, 1, 1],
                [1, 1, 2, 1],
                [2, 2, 1, 0],
                [2, 3, 1, 1],
            ]
        )

    def test_marginal_odds(self):
        base = torch.randn(4, 6, 7)
        z = torch.randn(4, 2, 7, 3)
        out = integrate(base, z, 3, 0.7, "multisite")
        w = (z[:, 0] / 0.7).softmax(-1)
        expected = (w * torch.sigmoid(z[:, 1] + base[:, 2, :, None])).sum(-1)
        torch.testing.assert_close(out[:, 2].sigmoid(), expected)
        torch.testing.assert_close(out[:, 3:], base[:, 3:])

    def test_classifier(self):
        net = ChemicalStates(dict(self.c, contexts=3), 7)
        pred = net(self.fp, self.g, self.avail)
        self.assertEqual(tuple(pred.shape), (6, 6, 7))
        loss = calibration_loss(pred, self.y)
        loss.backward()
        self.assertTrue(loss.item() > 0)
        self.assertTrue(torch.isfinite(net.out.factors[-1].weight.grad).all())

    def test_protein_routes(self):
        net = Facet(self.c, 7, torch.randn(7, 16)).eval()
        out, rate, delta = net(self.fp, self.g, self.avail, explain=True)
        self.assertEqual(tuple(rate.shape), (6, 3, 7))
        self.assertEqual(tuple(delta.shape), (6, 3, 7))
        self.assertTrue((rate[~self.avail] == 0).all())
        self.assertGreater(rate[self.avail].std(2).min().item(), 0)
        alt = self.g.clone()
        alt[~self.avail] = 13
        torch.testing.assert_close(out, net(self.fp, alt, self.avail))
        primary, pair = complementary_loss(
            out, torch.ones(6), self.y, torch.ones(7), self.c
        )
        self.assertTrue(primary.item() > 0 and pair.item() > 0)
        (primary + pair).backward()
        self.assertGreater(net.keys[-1].weight.grad.abs().sum().item(), 0)

    def test_repeated_annotations(self):
        pred = torch.randn(6, 6, 7)
        first = complementary_loss(pred, torch.ones(6), self.y, torch.ones(7), self.c)
        repeat = complementary_loss(
            pred, torch.ones(6), self.y.repeat(2, 1), torch.ones(7), self.c
        )
        torch.testing.assert_close(first, repeat)
