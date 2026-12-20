import itertools
import unittest

import numpy as np
from aigis.phase16.profile_ranking import moments, optimal_order
from aigis.phase16.profile_utility import decisions


class UtilityTests(unittest.TestCase):
    def test_joints(self):
        rng = np.random.default_rng(24918)
        x = rng.random((7, 8, 4))
        w = rng.dirichlet(np.ones(4), size=7)
        ids = np.broadcast_to(np.arange(8), (7, 8))
        a, b = moments(x, w, ids)
        marginal = np.sum(x * w[:, None, :], axis=2)
        out = decisions(a, b, marginal, 4)
        order, value = optimal_order(a, b, 4)
        np.testing.assert_array_equal(order, out[0.0][0])
        np.testing.assert_allclose(value, out[0.0][1])
        self.assertTrue((out[0.0][2] <= out[1.0][2] + 1.0e-12).all())

        def cost(sequence):
            q = np.arange(len(x))
            s = np.tile(sequence, (len(x), 1))
            v = b[q[:, None, None], s[:, :, None], s[:, None, :]]
            ap = ((a[:, sequence] + np.tril(v, -1).sum(2)) / np.arange(1, 5)).sum(1)
            return ap + marginal[:, sequence].mean(1)

        best = np.max(
            np.array([cost(list(ids)) for ids in itertools.permutations(range(8), 4)]),
            0,
        )
        np.testing.assert_allclose(
            best, out[1.0][1] + out[1.0][2], atol=1.0e-12, rtol=1.0e-12
        )
        mask = np.zeros((7, 8), dtype=bool)
        mask[:, [6, 7]] = True
        locked, expected, covered = decisions(a, b, marginal, 4, required=mask)[1.0]
        for k in (6, 7):
            self.assertTrue((locked == k).any(1).all())
        match = np.max(
            np.array(
                [
                    cost(list(ids))
                    for ids in itertools.permutations(range(8), 4)
                    if 6 in ids and 7 in ids
                ]
            ),
            0,
        )
        np.testing.assert_allclose(
            match, expected + covered, atol=1.0e-12, rtol=1.0e-12
        )


if __name__ == "__main__":
    unittest.main()
