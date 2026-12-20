import itertools
import unittest

import numpy as np
from aigis.phase16.profile_tilt import recover


class TiltTest(unittest.TestCase):
    def test_distribution(self):
        rng = np.random.default_rng(84297)
        y = np.array(list(itertools.product((0, 1), repeat=7)))
        d = np.maximum(1, y.sum(1))
        p = rng.random((4, 7, 5))
        p[0] = 0.0
        p[1, 0] = 1.0
        w = rng.dirichlet(np.ones(5), size=4)
        mass = np.where(
            y[None, :, :, None], p[:, None, :, :], 1.0 - p[:, None, :, :]
        ).prod(2)
        tilted = (mass * w[:, None, :]).sum(2)
        orig = tilted * d
        denom = orig.sum(1)
        orig = orig / denom[:, None]
        a, b, m, c = recover(p, w)
        np.testing.assert_allclose(c, denom, atol=2.0e-14)
        np.testing.assert_allclose(m, orig @ y, atol=2.0e-14)
        np.testing.assert_allclose(a, (orig / d) @ y, atol=2.0e-14)
        pair = np.einsum("ij,jk,jl->ikl", orig / d, y, y)
        pair[:, np.arange(7), np.arange(7)] = 0
        np.testing.assert_allclose(b, pair, atol=2.0e-14)
        np.testing.assert_allclose(a + b.sum(2), m, atol=2.0e-14)
        u = np.array([[1, 4, 6], [0, 1, 3], [0, 4, 2], [3, 2, 1]])
        nr = np.arange(4)
        np.testing.assert_allclose(
            recover(p, w, u)[1],
            pair[nr[:, None, None], u[:, :, None], u[:, None, :]],
            atol=2.0e-14,
        )

    def test_known_law(self):
        # Tilt a known, arbitrary distribution, represented as deterministic
        # profiles. The transform must give back its original probabilities.
        rng = np.random.default_rng(2298)
        records = np.array(list(itertools.product((0, 1), repeat=6)))
        d = np.maximum(1, records.sum(1))
        original = rng.dirichlet(np.ones(len(d)))
        q = original / d
        q /= q.sum()
        a, _b, m, _c = recover(records.T[None], q[None])
        np.testing.assert_allclose(m[0], original @ records, atol=1.0e-13)
        np.testing.assert_allclose(a[0], (original / d) @ records, atol=1.0e-13)


if __name__ == "__main__":
    unittest.main()
