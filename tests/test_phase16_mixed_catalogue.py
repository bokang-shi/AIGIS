"""Small synthetic checks, runnable with python test_mixed_catalogue.py."""

import unittest

import numpy as np
from aigis.phase16 import mixed_catalogue as model


class TestAlgorithm(unittest.TestCase):
    def test_noncompeting_pairs(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Install torch to check the training objective")
        x = torch.tensor([[1.0, 2.0, -2.0], [1.0, -0.2, 3.0]], requires_grad=True)
        i = torch.tensor([0, 0, 1])
        j = torch.tensor([0, 1, 2])
        d = torch.tensor([2, 1])
        spec = model.Noncompeting(
            degree_power=1.0, inverse_frequency=0.0, margin=0.0, reverse_weight=0.0
        )
        weights = model.target_weights(torch.ones(3), spec)
        loss = model.noncompeting_loss(x, i, j, d, weights, spec)
        expected = (
            np.log1p(np.exp(-3.0))
            + np.log1p(np.exp(-4.0))
            + np.log1p(np.exp(-2.0) + np.exp(-3.2))
        ) / 2.0
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertTrue(torch.all(x.grad[i, j] < 0.0))
        self.assertTrue(torch.all(torch.isfinite(x.grad)))

    def test_reward(self):
        p = model.reward([1, 2, 5, 10], 5000)
        self.assertAlmostEqual(float(p[0]), 1.0)
        self.assertTrue(np.all(np.diff(p) < 0))

    def test_two_stage_decision(self):
        ids = np.arange(16, dtype=int)[None, :]
        score = ids.astype(np.float32)
        a = model.combine((score, -score), (0.8, 0.2))
        b = model.combine((score, -score), (0.2, 0.8))
        out = model.choose(ids, a, b)
        np.testing.assert_array_equal(out, ids[:, 6:])
        np.testing.assert_array_equal(model.shortlist(score, k=10), ids[:, :5:-1])

    def test_profile(self):
        ids = np.arange(14)[None, :]
        value = ids.astype("f")
        raw = model.rank_catalogue(ids, value, value, value)
        extra = model.rank_catalogue(
            ids, value, value, value, -value, np.array([0.9]), 0.25
        )
        np.testing.assert_array_equal(raw, ids[:, :3:-1])
        # The fourth head admits the low identifiers. Ordering still favours high identifiers.
        np.testing.assert_array_equal(extra, ids[:, 9::-1])
        np.testing.assert_allclose(model.profile_balance(np.array([0.18]), 0.18), [0.5])

    def test_suppressed_self_edges(self):
        try:
            from scipy.sparse import csr_matrix
        except ImportError:
            self.skipTest("Install scipy for the conditional target map")
        y = csr_matrix(np.array([[1, 0, 1, 0], [1, 0, 1, 1], [0, 1, 0, 0]], dtype="f"))
        idx, beta, direct, marginal = model.partial_edges(y, donor_count=2)
        for mat in (beta, direct, marginal):
            np.testing.assert_array_equal(mat[idx, np.arange(4)], 0.0)
            self.assertGreater(mat[idx[0], 2], 0.0)
            np.testing.assert_array_equal(mat[-1], 0.0)

    def test_witness_pool(self):
        n = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5]], dtype="f")
        q = np.arange(3) + 2
        c = model.catalogue_vote(n, n, n, n, n, n, n, q)
        neural = dict.fromkeys(
            ["base", "refwide", "set", "wide"], model.normalize_rows(n)
        )
        votes = dict.fromkeys(
            [
                "joint_core",
                "joint_hot",
                "joint_first",
                "morgan_core",
                "joint_all",
                "joint_peak",
                "many_core",
                "many_hot",
                "many_all",
                "many_peak",
                "rare_core",
                "joint_tail",
                "rare_peak",
            ],
            n,
        )
        out = model.full_pool(neural, votes, c)
        np.testing.assert_array_equal(out.argmax(1), [0, 1])
        np.testing.assert_allclose(out.sum(1), 1.0, atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
