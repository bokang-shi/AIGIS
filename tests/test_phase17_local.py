import unittest
from types import SimpleNamespace

import numpy as np

from aigis.phase17.local import TERMS, Local, design, inputs


class LocalTest(unittest.TestCase):
    def setUp(self):
        ids = np.tile(np.arange(46, dtype=np.int32), (3, 1))
        ids[1, -1] = -1
        z = {
            "ids": ids[:, :32].copy(),
            "leader": np.ones((3, 32)),
            "front": np.zeros((3, 32)),
            "src": np.broadcast_to([0.125, 0.375, 0.5], (3, 3)),
        }
        delta = {k: np.zeros((3, 32)) for k in TERMS[1:10]}
        delta["risk"][:] = -3.0
        self.args = [
            z,
            ids,
            np.zeros((3, 46, 2)),
            np.full((3, 46), 6.0),
            np.arange(46),
            delta,
        ]

    def test_axes(self):
        x = design(*self.args)
        self.assertEqual(x.shape, (3, 46, 14))
        self.assertTrue(np.all(x[1, -1] == 0))
        self.assertTrue(np.all(x[:, 32:, 1:10] == 0))
        np.testing.assert_allclose(x[:, :32, 13], 3.0 * 0.375)
        np.testing.assert_allclose(x[:, 32:, 13], 0.0)
        np.testing.assert_allclose(x[:, :32, 11], 1.0)
        np.testing.assert_allclose(x[0, :, 10], 4.0)
        self.args[1][0, 1] = 2
        with self.assertRaises(ValueError):
            design(*self.args)

    def test_permutation(self):
        x = design(*self.args)
        sub = [
            {k: v[::-1] for k, v in a.items()}
            if isinstance(a, dict)
            else a[::-1]
            if a.ndim > 1
            else a
            for a in self.args
        ]
        np.testing.assert_array_equal(x, design(*sub)[::-1])

    def test_broken_shape(self):
        self.args[2] = self.args[2][:, :32]
        with self.assertRaises(ValueError):
            design(*self.args)
        with self.assertRaises(ValueError):
            inputs(SimpleNamespace(core=np.zeros((3, 32))), np.zeros((3, 2)))

    def test_pretrained_folds(self):
        try:
            import lightgbm
        except ImportError:
            self.skipTest("Optional tree dependency")
        self.assertTrue(lightgbm)
        with self.assertRaises(ValueError):
            Local.load(None, None, fold=5)
