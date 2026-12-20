"""Small synthetic receptor transfer tests."""

import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("torch") is not None:
    import torch

    from aigis.phase17.protein.neighbour_field import DonorField
    from aigis.phase17.protein.pair_space import PairSpace
    from aigis.phase17.protein.receptor_field import VIEWS
    from aigis.phase17.protein.unseen import (
        ReceptorTransfer,
        SharedFit,
        chemistry_projection,
    )


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch required")
class TestRecipientTransfer(unittest.TestCase):
    def test_inductive(self):
        torch.manual_seed(14)
        g = np.random.default_rng(102)
        graph, language = g.normal(size=(6, 2048)), g.normal(size=(6, 768))
        x = chemistry_projection(graph, language)
        fits = [
            SharedFit(
                PairSpace(384, 8, 16, r),
                np.zeros(384),
                np.ones(384),
                np.zeros(8),
                np.ones(8),
            )
            for r in [4, 7]
        ]
        a = g.integers(3, 12, size=15)
        b = g.integers(2, 16, size=15)
        network = ReceptorTransfer(
            fits, DonorField(14), g.normal(size=(15, 8)), a + b, a + b, a, b
        )
        esm = g.normal(size=(5, 8))
        links = {k: g.uniform(0, 0.6, size=(5, 15)) for k in VIEWS}
        overlap = np.array([True, True, False, False, True])
        t = network.recipients(esm, links, overlap)
        u = network.query(x)
        y = t.score(u)
        i = 2
        single = network.recipients(
            esm[i : i + 1],
            {k: v[i : i + 1] for k, v in links.items()},
            overlap[i : i + 1],
        )
        z = single.score(network.query(x[4:5]))
        self.assertEqual(y.shape, (6, 5))
        self.assertAlmostEqual(float(y[4, i]), float(z[0, 0]), places=4)
        self.assertRaises(ValueError, network.recipients, esm, links, overlap[:-1])
        self.assertRaises(
            ValueError, network.recipients, np.zeros_like(esm), links, overlap
        )
        self.assertRaises(ValueError, network.query, x[:, :382])
        self.assertRaises(ValueError, chemistry_projection, graph[:, :2047], language)
        np.testing.assert_allclose(
            y, u[:, 0] @ t.exposure.T + 0.30 * (u[:, 1] @ t.response.T), atol=2.0e-5
        )
