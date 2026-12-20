import unittest
from itertools import permutations, product

import numpy as np
from aigis.phase16.profile_direct import direct
from scipy.special import expit


def test_integrated_cost_is_exact():
    rng = np.random.default_rng(1523)
    z = rng.normal(size=(2, 7, 3))
    p = expit(z)
    w = rng.dirichlet(np.ones(3), size=2)
    r = np.array([8.0, 0.06])
    b = direct(z, w, r, threshold=3, budget=4)
    profiles = np.array(list(product([0, 1], repeat=7)))
    d = profiles.sum(1)
    for i in range(2):
        probability = np.where(profiles[:, :, None], p[i], 1.0 - p[i]).prod(1) @ w[i]
        probability[d >= 3] *= r[i]
        probability /= probability.sum()
        np.testing.assert_allclose(
            probability @ profiles, b["posterior"][i], atol=1.0e-11
        )
        subset = tuple(b["marginal"][i])
        assert set(subset) == set(b["expected"][i]) == set(b["first"][i])

        def ap(seq, probability=probability):
            hits = profiles[:, seq]
            precision = hits.cumsum(1) / np.arange(1, 5)
            return probability @ ((hits * precision).sum(1) / np.maximum(d, 1))

        best = max(ap(seq) for seq in permutations(subset))
        first = max(ap(seq) for seq in permutations(subset) if seq[0] == subset[0])
        np.testing.assert_allclose([b["ap"][i], b["first_ap"][i]], [best, first])
        np.testing.assert_allclose(
            [ap(b["expected"][i]), ap(b["first"][i])], [best, first]
        )


class TestProfileDirect(unittest.TestCase):
    test_integrated_cost_is_exact = staticmethod(test_integrated_cost_is_exact)
