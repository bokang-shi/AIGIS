import unittest
from itertools import product

import numpy as np
from aigis.phase16.profile_cardinality import adjust_width, count_law, marginals
from aigis.phase16.profile_size_order import moments
from scipy.special import softmax


def test_mixture_count_ap():
    rng = np.random.default_rng(123)
    z = rng.normal(size=(2, 8, 3))
    f = np.stack([z, -0.5 * z], axis=3)
    law = adjust_width(count_law(z, rng.dirichlet([1, 1, 1], size=2)), [0.1, 1.9], 4)
    positions = np.array([[2, 1, 7, 4], [4, 0, 2, 3]])
    a, b, p = moments(f, law, positions, 4)
    np.testing.assert_allclose(p, marginals(f, law, 4))
    y = np.array(list(product([0, 1], repeat=8)))
    d = y.sum(1)
    for i, idx in enumerate(positions):
        weights = np.empty(len(d))
        for cnt in range(9):
            sl = d == cnt
            x = y[sl] @ f[i, :, :, int(cnt >= 4)]
            weights[sl] = softmax(x, axis=0) @ law[i, :, cnt]
        ad = weights / np.maximum(1, d)
        full = y[:, idx]
        pair = full.T @ (ad[:, None] * full)
        np.fill_diagonal(pair, 0.0)
        np.testing.assert_allclose(a[i], ad @ y, atol=1.0e-12)
        np.testing.assert_allclose(b[i], pair, atol=1.0e-12)
        np.testing.assert_allclose(p[i], weights @ y, atol=1.0e-12)


class TestProfileSizeOrder(unittest.TestCase):
    test_mixture_count_ap = staticmethod(test_mixture_count_ap)
