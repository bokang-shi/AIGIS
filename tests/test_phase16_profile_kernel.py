"""Small deterministic checks of global support, nomination and ordering."""

import unittest

import numpy as np
from aigis.phase16.profile_kernel import GlobalKernel
from scipy.sparse import csr_matrix


class TestGlobalKernel(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(818)
        self.x = rng.integers(0, 256, size=(19, 3, 2), dtype=np.uint8)
        self.q = rng.integers(0, 256, size=(5, 3, 2), dtype=np.uint8)
        self.y = np.zeros((19, 14), "f")
        self.y[np.arange(19), np.arange(19) % 12] = 1.0
        self.y[[0, 3, 6, 9], 5] = 1.0
        self.labels = csr_matrix(self.y)
        self.parts = [(p, self.x[p]) for p in np.array_split(rng.permutation(19), 3)]
        self.fit = GlobalKernel.learn(self.labels, self.parts)

    def test_formula(self):
        score = self.fit.score(self.q)
        self.assertEqual(score.shape, (5, 12, 2))
        a = np.unpackbits(self.x, axis=2).astype("d")
        x = np.unpackbits(self.q, axis=2).astype("d")
        p = (a.sum(0) + 0.5) / (len(a) + 1.0)
        v = p * (1.0 - p)
        w = 1.0 / np.sqrt(np.maximum(0.001, v))
        w /= (w * v).sum(1, keepdims=True)
        s = np.maximum(1.0, v.sum(1, keepdims=True))
        for j in range(12):
            g = a[self.y[:, j] == 1]
            c = g.mean(0) - p
            e = (g.sum(0) + 8.0 * p) / (len(g) + 8.0)
            ang = ((x - p) * w * c).sum((1, 2)) / np.sqrt(
                (((x - p) ** 2) * w).sum((1, 2)) * (w * c * c).sum()
            )
            bern = (x * np.log(e / p) + (1.0 - x) * np.log((1.0 - e) / (1.0 - p))) / s
            np.testing.assert_allclose(score[:, j, 0], ang, atol=2.0e-6)
            np.testing.assert_allclose(score[:, j, 1], bern.sum((1, 2)), atol=2.0e-6)
        second = GlobalKernel.learn(self.labels, [(np.arange(len(self.x)), self.x)])
        np.testing.assert_array_equal(second.weight, self.fit.weight)

    def test_admission(self):
        starts = np.tile([3, 2, 6, 9], (5, 1))
        ids, z, head = self.fit.extend(self.q, starts, per_head=3)
        self.assertEqual(ids.shape, (5, 10))
        self.assertEqual(z.shape, (5, 10, 8))
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_array_equal(ids[:, :4], starts)
        for i, values in enumerate(self.fit.score(self.q)):
            picked = list(starts[i])
            for j in range(2):
                seq = np.argsort(-values[:, j], kind="stable")
                np.testing.assert_array_equal(head[i, :, j], seq[:4])
                picked.extend([int(v) for v in seq if v not in picked][:3])
            np.testing.assert_array_equal(picked, ids[i])
            np.testing.assert_allclose(values[ids[i]], z[i, :, :2], atol=1.0e-6)

    def test_guard(self):
        with self.assertRaises(ValueError):
            GlobalKernel.learn(self.labels, self.parts[:1])
        with self.assertRaises(ValueError):
            GlobalKernel.learn(self.labels, self.parts * 2)
        with self.assertRaises(ValueError):
            self.fit.extend(self.q, np.tile([0, 1, 13], (5, 1)), per_head=1)


if __name__ == "__main__":
    unittest.main()
