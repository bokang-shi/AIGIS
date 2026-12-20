"""Agreement of conditional null with exhaustive per-stratum enumeration."""

from __future__ import annotations

import importlib.util
import unittest
from math import comb, log

import numpy as np

has = torch_importable = importlib.util.find_spec("torch") is not None
if has:
    import torch

    from aigis.phase17.protein.conditional_index import ConditionalIndex
    from aigis.phase17.protein.rank_null import ActivityIndex
    from aigis.phase17.protein.rank_reference import NearestReference


@unittest.skipUnless(has, "PyTorch required")
class TestAssignment(unittest.TestCase):
    def test_partition(self):
        x = torch.tensor(
            [[0.7, 0.3, 0.9, 0.1, 0.2, 0.2], [0.8, 0.9, 0.7, 0.7, 0.4, 0.1]],
            dtype=torch.float16,
        )
        lib = ActivityIndex.create(
            6,
            3,
            [0, 2, 4, 1, 2, 3, 4, 5],
            [0, 0, 0, 1, 1, 1, 2, 2],
            [1, 1, 0, 1, 0, 0, 0, 0],
        )
        group = np.repeat(np.arange(2), 3)
        idx = ConditionalIndex(lib, group)
        adj, base = idx.evaluate(x)
        torch.testing.assert_close(base, lib.evidence(x)[:, :3])
        cpu = NearestReference(
            6,
            3,
            [0, 2, 4, 1, 2, 3, 4, 5],
            [0, 0, 0, 1, 1, 1, 2, 2],
            [1, 1, 0, 1, 0, 0, 0, 0],
            group,
        )
        np.testing.assert_allclose(adj.numpy(), cpu.score(x.numpy()), atol=1.0e-6)
        for j, query in enumerate(x.numpy()):
            for p in range(3):
                for g in range(3):
                    subset = lib.column.numpy() // 2 == p
                    if g:
                        subset &= lib.column.numpy() % 2 == g - 1
                    recorded = np.unique(lib.ligand.numpy()[subset])
                    if not len(recorded):
                        self.assertEqual(adj[j, g, p].item(), 0.0)
                        continue
                    cutoff = query[recorded].max()
                    nohit = 1.0
                    for z in range(2):
                        m = int(np.count_nonzero(group[recorded] == z))
                        hits = np.count_nonzero(query[group == z] >= cutoff)
                        nohit *= comb(3 - hits, m) / comb(3, m)
                    self.assertAlmostEqual(
                        adj[j, g, p].item(), -log(1.0 - nohit), places=6
                    )
        single = ConditionalIndex(lib, np.zeros(6, dtype=int))
        torch.testing.assert_close(single.evaluate(x, all=False), base)
