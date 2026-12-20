import unittest
from importlib.util import find_spec

import numpy as np

from aigis.phase17.neighbours import retrieve
from aigis.phase17.studies import StudyCentres, advance


class StudyTests(unittest.TestCase):
    def test_contrasts(self):
        # First study reports two outcomes per ligand. The second has one constant outcome.
        d = np.array([70, 70, 70, 70, 10, 10])
        tx = np.array([0, 1, 0, 1, 1, 1])
        lig = np.array([2, 2, 3, 3, 0, 1])
        e = np.zeros_like(d)
        y = np.array([1, 0, 1, 0, 0, 0])
        p = np.array([9, 5, 8, 4, 4, 4.0])
        b = StudyCentres.build(d, lig, tx, e, y, p, 12, 3)
        self.assertEqual(b.links.nnz, 4)
        k = np.array([[2, 3, 4], [0, 1, 6]], "i4")
        sim = np.array([[0.83, 0.69, 0.5], [0.8, 0.75, 0.31]], "f")
        target = np.array([[0, 1, -1], [1, 0, -1]])
        h, v = b.contrasts(k, sim, target)
        self.assertGreater(h[0, 0], 0)
        self.assertLess(v[0, 1], 0)
        self.assertAlmostEqual(h[0, 0], -h[0, 1])
        self.assertTrue(np.all(h[1] == 0))
        self.assertEqual(h[0, 2], 0.0)
        a, t = b.contrasts(k[:1], sim[:1], target[:1])
        np.testing.assert_allclose(a, h[:1])
        np.testing.assert_allclose(t, v[:1])
        with self.assertRaises(ValueError):
            b.contrasts(k, sim[:, ::-1], target)
        bad = k.copy()
        bad[:, 1] = k[:, 0]
        with self.assertRaises(ValueError):
            b.contrasts(bad, sim, target)

    def test_priority(self):
        z = np.ones((2, 14))
        data = np.arange(14)[None, :] + z
        good = z > 0
        u = advance(z, z, np.array([0.1, 0.95]), data, data, good)
        self.assertTrue(np.all(u[0] > u[1]))
        u = advance(-z, -z, np.array([0.1, 0.95]), data, data, good)
        self.assertTrue(np.all(u == 0))
        with self.assertRaises(ValueError):
            advance(z, z, np.zeros(2), data, data, np.zeros_like(good))

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_reference_dice(self):
        rng = np.random.default_rng(85)
        q = rng.integers(0, 256, (11, 5, 256), dtype="u1")
        i, v = retrieve(q[:2], q, device="cpu", width=4, block=5)
        self.assertTrue(np.all(i != np.arange(2)[:, None]))
        y = np.unpackbits(q, axis=-1)
        u = y.sum(2)
        expected = (2.0 * (y[0] & y).sum(2) / (u[0] + u)).mean(1)
        np.testing.assert_array_equal(i[0], np.argsort(-expected)[1:5])
        np.testing.assert_allclose(v[0], expected[i[0]], atol=1.0e-6)
