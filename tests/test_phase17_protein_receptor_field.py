"""Synthetic tests, no data or models required."""

import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("torch") is not None:
    import torch

    from aigis.phase17.protein.neighbour_field import DonorField
    from aigis.phase17.protein.receptor_field import (
        VIEWS,
        fixed_weights,
        induced_weights,
        rank_scores,
    )


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch required")
class TestUnseenReceptor(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(819)
        self.g = np.random.default_rng(719)
        self.links = {
            k: self.g.uniform(0, 0.65, size=(3, 7)).astype("f") for k in VIEWS
        }
        self.a = np.array([0, 2, 7, 1, 4, 11, 9], "f")
        self.b = np.array([5, 1, 0, 4, 3, 8, 5], "f")

    def test_donors(self):
        net = DonorField(14).eval()
        a, b = self.a, self.b
        w, r = induced_weights(net, self.links, a + b, a, b)
        j = np.array([4, 3, 5, 0, 6, 1, 2])
        links = {k: z[:, j] for k, z in self.links.items()}
        x, t = induced_weights(net, links, (a + b)[j], a[j], b[j])
        np.testing.assert_allclose(w[:, j], x, atol=2e-6)
        np.testing.assert_allclose(r, t, atol=2e-6)
        y, s = induced_weights(
            net, {k: z[1:2] for k, z in self.links.items()}, a + b, a, b
        )
        np.testing.assert_allclose(w[1], y[0], atol=1e-6)
        np.testing.assert_allclose(r[1], s[0], atol=1e-6)

    def test_reference(self):
        r = fixed_weights(self.links, self.a + self.b, "relation", 3)
        self.assertEqual(r.shape, (3, 7))
        self.assertTrue(np.all((r > 0).sum(1) == 3))
        np.testing.assert_allclose(r.sum(1), np.ones(3), atol=1e-6)
        donor = self.g.normal(size=(7, 4))
        q = self.g.normal(size=(5, 4))
        actual = rank_scores(q, donor, r)
        np.testing.assert_allclose(actual, (q @ donor.T) @ r.T, atol=2e-6)
        self.assertRaises(ValueError, rank_scores, q, donor[:5], r)

    def test_all_ineligible(self):
        a, b = self.a, self.b
        net = DonorField(14).eval()
        links = self.links.copy()
        links["seq"] = np.ones_like(links["seq"])
        w, _ = induced_weights(net, links, a + b, a, b)
        self.assertFalse(np.any(w))
