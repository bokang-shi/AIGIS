"""Synthetic candidate subset and full-catalogue path checks."""

import importlib.util
import unittest

import numpy as np

has_torch = importlib.util.find_spec("torch") is not None
if has_torch:
    import torch

    from aigis.phase17.protein.candidate_order import (
        available_groups,
        labelled_votes,
        observed_library,
        proposals,
        rerank,
    )
    from aigis.phase17.protein.inductive_order import preserve_slots


@unittest.skipUnless(has_torch, "PyTorch required")
class TestCandidateOrder(unittest.TestCase):
    def test_rank(self):
        gen = torch.Generator().manual_seed(513)
        rows = 32
        group = np.repeat(np.arange(3), 40)
        raw = torch.randn(rows, len(group), generator=gen)
        v = torch.rand(raw.shape, generator=gen)
        choices = proposals(raw, v, available_groups(group))
        self.assertEqual(choices.shape, (rows, 3, 20))
        base = raw.gather(1, choices.flatten(1)).reshape(choices.shape)
        ref = torch.randn(base.shape, generator=gen)
        wanted = preserve_slots(base, ref)
        idx = choices.flatten(1).gather(1, wanted[:, :10])
        observed = rerank(raw, choices, ref)
        torch.testing.assert_close(observed.topk(10, dim=1).indices, idx)
        torch.testing.assert_close(observed.sort(dim=1).values, raw.sort(dim=1).values)
        self.assertTrue(
            torch.equal(
                choices[0], proposals(raw[:1], v[:1], available_groups(group))[0]
            )
        )

    def test_counts(self):
        table = observed_library(
            4, 3, [0, 0, 1, 2, 3], [0, 1, 1, 2, 0], [1, 0, 1, 1, 0]
        )
        near = np.array([[1.0, 0.5, 0.4, 0.3], [0.77, 0.66, 0.5, 0.4]])
        ids = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
        data = {
            "chemical": near,
            "profile": near,
            "response": near,
            "chemical_ids": ids,
            "profile_ids": ids,
        }
        _, a = labelled_votes(table, data, np.eye(3, dtype="f"))
        np.testing.assert_allclose(a[0], a[1])
        self.assertGreater(a[4][0, 0], 0)
        self.assertLess(a[4][0, 1], 0)
        self.assertEqual(len(a), 6)
