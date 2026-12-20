"""Gradient and projection checks for the optional signed donor layer."""

import importlib.util
import unittest

import numpy as np

available = all(importlib.util.find_spec(k) is not None for k in ("torch", "scipy"))
if available:
    import torch

    from aigis.phase17.protein.functional_attention import CrossField, propose


@unittest.skipUnless(available, "Requires PyTorch and SciPy")
class TestFunctionalAttention(unittest.TestCase):
    def test_shared_readout(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            model = CrossField()
            random = np.random.default_rng(9)
            edges = random.uniform(0.0, 0.2, (6, 30, 35))
            originals = edges.copy()
            context = (*propose(edges, limit=10), torch.randn(6, 80))
            np.testing.assert_array_equal(edges, originals)
            centroids, directions, queries = (
                torch.randn(30, 5),
                torch.randn(30, 8),
                torch.randn(4, 5),
            )
            p, b = model.predict(context, centroids, queries)
            loss = model.objective(p, b, torch.arange(4), torch.ones(4))
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())
            self.assertGreater(float(model.key[-1].weight.grad.norm()), 0.0)
            with self.assertRaises(ValueError):
                model.coefficients(context, centroids, directions, 1.0)
            model.eval()
            first, second, bias = model.coefficients(
                context, centroids, directions, 1.0
            )
            self.assertEqual(tuple(second.shape), (6, 8))
            prediction, offset = model.predict(context, centroids, queries)
            torch.testing.assert_close(queries @ first.T + bias, prediction + offset)
            single = tuple(z[2:3] for z in context)
            p1, p2, b1 = model.coefficients(single, centroids, directions, 1.0)
            for held, batch in ((p1, first), (p2, second), (b1, bias)):
                torch.testing.assert_close(held, batch[2:3], atol=3.0e-6, rtol=2.0e-6)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            propose(np.empty((0, 2, 35)))
