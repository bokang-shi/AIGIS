import unittest

"""A brute-force check of the changed law for small, synthetic profiles."""
import itertools

import numpy as np
from aigis.phase16.profile_route import route
from aigis.phase16.profile_shift import broad_tilt, rate_ratio


def test_shift():
    rng = np.random.default_rng(818)
    p = rng.uniform(0.002, 0.98, (3, 6, 4))
    w = rng.dirichlet(np.ones(4), size=3)
    coarse, alpha, base = route(p, w, 4)
    r = rate_ratio(0.65, np.array([0.04, 0.65, 0.91]))
    m, c, a = broad_tilt(base, coarse, alpha, r)
    masks = np.array(list(itertools.product([0, 1], repeat=6)))
    broad = masks.sum(1) >= 4
    for i in range(len(p)):
        prob = np.where(masks[:, :, None], p[i], 1 - p[i]).prod(1) @ w[i]
        tilted = prob * np.where(broad, r[i], 1.0)
        tilted /= tilted.sum()
        np.testing.assert_allclose(m[i], tilted @ masks, atol=1.0e-13)
        np.testing.assert_allclose(c[i], tilted[broad].sum(), atol=1.0e-13)
        np.testing.assert_allclose(
            a[i], (tilted[broad] @ masks[broad]) / (tilted @ masks), atol=1.0e-13
        )
    np.testing.assert_allclose(m[1], base[1], atol=1.0e-13)


if __name__ == "__main__":
    test_shift()
    print("exact enumeration matched")


class TestProfileShift(unittest.TestCase):
    test_shift = staticmethod(test_shift)
