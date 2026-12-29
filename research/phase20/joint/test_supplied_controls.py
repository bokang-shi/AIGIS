"""Dense and ranked controls on deterministic synthetic input."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supplied_controls20 as controls


class Uniform:
    def num_feature(self):
        return self.width

    def predict(self, x, *, num_threads):
        return np.ones(len(x), dtype='f4')


class Votes(unittest.TestCase):
    def setUp(self):
        self.random = np.random.default_rng(2040)
        n = 14
        self.axis = np.arange(17, dtype='i2')
        self.raw = self.random.standard_normal((n, len(self.axis)))
        self.order = self.axis[np.argsort(-self.raw, axis=1)[:, :10]]
        self.fps = self.random.integers(0, 256, (n, 5, 256), dtype='u1')
        self.clear = np.arange(n) < 13
        self.bucket = np.zeros(n, dtype='i4')
        self.owner = np.arange(n)
        self.edge = np.full((n, 12), -1, 'i4')
        self.edge[:13] = (np.arange(13)[:, None] + np.arange(1, 13)) % 13

    def graph(self):
        return controls.links(self.clear, self.bucket, self.owner, self.edge)

    def test_dense_and_ranked(self):
        graph = self.graph()
        model = Uniform()
        model.width = controls.messages.molecular(self.fps, graph)[2].shape[1]
        before = self.order.copy()
        for basis in (self.raw, None):
            z = controls.compare(self.order, self.axis, graph, self.fps, model, dense=basis)
            np.testing.assert_array_equal(z['original'], before)
            np.testing.assert_array_equal(z['learned'], z['equal'])
            np.testing.assert_array_equal(z['equal'][-1], before[-1])
            if basis is not None:
                target = self.axis[np.argsort(-basis[:13].sum(0))[:10]]
                np.testing.assert_array_equal(z['equal'][:13], np.tile(target, (13, 1)))
        np.testing.assert_array_equal(self.order, before)

    def test_ties_and_eligibility(self):
        weights = (self.edge >= 0).astype('f4')
        ties = controls.combine(self.order, self.axis, self.graph(), weights, dense=np.zeros_like(self.raw))
        np.testing.assert_array_equal(ties, self.order)
        weights[-1, 0] = .1
        with self.assertRaises(ValueError):
            controls.combine(self.order, self.axis, self.graph(), weights)

    def test_bad_speakers(self):
        self.edge[0, 0] = 13
        with self.assertRaises(ValueError):
            self.graph()
        self.edge[0, 0] = 1
        self.owner[0] = 1
        with self.assertRaises(ValueError):
            self.graph()
        self.owner[0] = 0
        self.bucket[2] = 1
        with self.assertRaises(ValueError):
            self.graph()


if __name__ == '__main__':
    unittest.main()
