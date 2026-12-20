import unittest

import numpy as np
from aigis.phase16.masked_profiles import ProfileCounts
from scipy.sparse import csr_matrix


class TestStudyRemoval(unittest.TestCase):
    def setUp(self):
        self.fp = np.random.default_rng(13).integers(
            0, 256, size=(6, 2, 5), dtype=np.uint8
        )
        self.a = csr_matrix(
            [[1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 0], [1, 0, 0], [1, 0, 0]]
        )
        self.x = ProfileCounts.fit(
            self.a, [([0, 1, 2], self.fp[:3]), ([4, 3, 5], self.fp[[4, 3, 5]])]
        )

    def test_compatible_reduction(self):
        x = self.x
        n, z = x.masked(self.fp[3], [2, 0, 1], self.a[[1, 2]], self.fp[[1, 2]])
        np.testing.assert_array_equal(n, [0, 3, 0])
        np.testing.assert_array_equal(z[[0, 2]], np.zeros((2, 2)))
        bits = np.unpackbits(self.fp, axis=2).reshape(6, -1)
        active = bits[[0, 4, 5]]
        p = x.probability
        np.testing.assert_allclose(p, (bits[[0, 1, 2, 4, 5]].sum(0) + 0.5) / 6.0)
        m = active.mean(0) - p
        q = bits[3] - p
        dot = lambda u, v: np.dot(u * x.metric, v)
        angular = dot(m, q) / np.sqrt(dot(m, m) * dot(q, q))
        th = (active.sum(0) + 8.0 * p) / 11.0
        score = np.log(np.where(bits[3] > 0, th / p, (1 - th) / (1 - p))) @ x.scale
        np.testing.assert_allclose(z[1], [angular, score])
        np.testing.assert_array_equal(x.support, [4, 2, 1])

    def test_stream_integrity(self):
        for loc in [[0, 0, 1], [0, 1, 2], [-1], [6]]:
            with self.assertRaises(ValueError):
                ProfileCounts.fit(self.a, [(loc, self.fp[: len(loc)])])
        with self.assertRaises(ValueError):
            self.x.masked(self.fp[0], [0, 1], self.a[:3], self.fp[:2])

    def test_no_exclusion(self):
        n, z = self.x.masked(self.fp[0], [1, 0], self.a[:0], self.fp[:0])
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_array_equal(n, [2, 4])
        np.testing.assert_allclose(
            z, self.x.features(self.fp[0], n, self.x.counts[[1, 0]])
        )
