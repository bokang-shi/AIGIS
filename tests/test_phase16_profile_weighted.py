import unittest

"""Small exact controls for the shifted expected AP calculation."""
import itertools

import numpy as np
from aigis.phase16.profile_weighted import weighted_moments


def test_weighted_moments():
    rng = np.random.default_rng(8182)
    prob = rng.uniform(size=(4, 7, 5))
    prob[0, 1, :] = 1.0
    prob[1, 4, :] = 0.0
    w = rng.dirichlet(np.ones(5), size=4)
    ratios = np.array([1.0, 0.068, 3.0, 100.0])
    subset = np.stack([rng.choice(7, 4, replace=False) for _ in ratios])
    y = np.asarray(list(itertools.product([0, 1], repeat=7)))
    d = y.sum(1)
    for h in (2, 5, 7):
        a, b, m, z = weighted_moments(prob, w, subset, ratios, h)
        for i, r in enumerate(ratios):
            p = np.where(y[:, :, None], prob[i], 1.0 - prob[i]).prod(1) @ w[i]
            p *= np.where(d >= h, r, 1.0)
            np.testing.assert_allclose(z[i], p.sum(), atol=2.0e-13)
            p /= p.sum()
            t = y[:, subset[i]]
            np.testing.assert_allclose(m[i], p @ t, atol=2.0e-13)
            q = p / np.maximum(1, d)
            np.testing.assert_allclose(a[i], q @ t, atol=2.0e-13)
            pair = t.T @ (q[:, None] * t)
            np.fill_diagonal(pair, 0.0)
            np.testing.assert_allclose(b[i], pair, atol=2.0e-13)


if __name__ == "__main__":
    test_weighted_moments()
    print("enumerated moments agree")


class TestProfileWeighted(unittest.TestCase):
    test_weighted_moments = staticmethod(test_weighted_moments)
