"""Finite-population and tie checks using small synthetic donors."""

from __future__ import annotations

import importlib.util
import unittest
from math import comb, log

import numpy as np

has_torch = importlib.util.find_spec("torch") is not None
if has_torch:
    import torch

    from aigis.phase17.protein.rank_null import (
        ActivityIndex,
        half_codes,
        logfactorial,
        rank_surprise,
        transport,
    )


@unittest.skipUnless(has_torch, "PyTorch required")
class TestNearestNull(unittest.TestCase):
    def test_tail(self):
        for n in (4, 17):
            m = torch.arange(n + 1)
            r = torch.arange(1, n + 1)[:, None]
            table = logfactorial(n, "cpu")
            actual = rank_surprise(r, m, table).numpy()
            expected = np.array(
                [
                    [
                        0.0 if j == 0 else -log(1.0 - comb(n - i, j) / comb(n, j))
                        for j in range(n + 1)
                    ]
                    for i in range(1, n + 1)
                ]
            )
            np.testing.assert_allclose(actual, expected, atol=1.0e-6)

    def test_order(self):
        a = torch.tensor(
            [[-1.0, -0.5, -0.001, -0.0, 0.0, 0.001, 0.1, 0.5, 1.0]], dtype=torch.float16
        )
        d = half_codes(a)
        self.assertTrue((d.diff(dim=1) >= 0).all())
        self.assertEqual((d.diff(dim=1) == 0).sum().item(), 1)

    def test_evidence(self):
        # Ligand 2 is both active and weak for donor 0. Active takes precedence.
        idx = ActivityIndex.create(
            5, 3, [0, 1, 2, 2, 3, 4], [0, 0, 0, 0, 1, 2], [0, 1, 0, 1, 0, 1]
        )
        np.testing.assert_array_equal(
            idx.support.numpy(), np.array([[2, 1], [0, 1], [1, 0]])
        )
        q = torch.tensor(
            [[0.4, 0.9, 0.9, 0.2, -0.3], [0.6, 0.3, 0.2, -0.2, -0.05]],
            dtype=torch.float16,
        )
        orig = idx.rank(q)
        expected = [[[2, 3], [5, 4], [5, 5]], [[2, 1], [5, 5], [4, 5]]]
        np.testing.assert_array_equal(orig.numpy(), expected)
        z = idx.evidence(q)
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue((z[:, 3, 1:] == 0).all())
        self.assertGreater(z[0, 3, 0].item(), 0.0)
        self.assertLess(z[1, 3, 0].item(), 0.0)
        data = transport(z, torch.eye(3))
        torch.testing.assert_close(data[:, :4], z)
        torch.testing.assert_close(data[:, 4:], z[:, :3])

    def test_reordered_catalogue(self):
        g = np.random.default_rng(818)
        ligand = g.integers(0, 60, 300)
        protein = g.integers(0, 5, len(ligand))
        y = g.integers(0, 2, len(ligand))
        new = g.permutation(60)
        a = ActivityIndex.create(60, 5, ligand, protein, y)
        b = ActivityIndex.create(60, 5, new[ligand], protein, y)
        x = torch.from_numpy(g.normal(size=(8, 60)).astype("f2"))
        torch.testing.assert_close(a.evidence(x), b.evidence(x[:, np.argsort(new)]))
