"""Small, private-data-free checks of query handling, scores and chemical peer transfer."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from aigis.phase16 import SeriesPredictor
from aigis.phase16.compile import build
from aigis.phase16.heads import pool_output
from aigis.phase16.series import SeriesKernel, donor, neighbours


class ScoreTests(unittest.TestCase):
    def test_budget_before_priority(self):
        target = np.arange(12, dtype=np.int16)[None]
        target[0, -1] = -1
        score = np.zeros((1, 12, 2), "f")
        score[0, :, 1] = np.arange(12)
        score[0, -1, 0] = 99.0
        ids, v = pool_output(target, score)
        np.testing.assert_array_equal(ids, np.arange(9, -1, -1)[None])
        np.testing.assert_array_equal(v[0, :, 1], ids[0])

    def test_duplicate_protection(self):
        with self.assertRaises(ValueError):
            pool_output(np.zeros((3, 12), "i4"), np.ones((3, 12, 2), "f"))

    def test_series_versus_chunking(self):
        examples = list(range(7))

        class Mock(SeriesPredictor):
            def __init__(self):
                pass

            def _predict(self, blocks, series):
                rows = [v for block in blocks for v in block]
                yield from [(v, len(rows) if series else 1) for v in rows]

        mock = Mock()
        self.assertEqual(
            list(mock.predict_many(examples, batch_size=2)), [(v, 1) for v in examples]
        )
        self.assertEqual(
            list(mock.predict_series(examples, batch_size=1)),
            [(v, 7) for v in examples],
        )
        with self.assertRaises(ValueError):
            list(mock.predict_series("CCO"))

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Optional torch research extra"
    )
    def test_duplicate_neighbours_excluded(self):
        rng = np.random.default_rng(104)
        h = rng.normal(size=(6, 26))
        fp = rng.integers(0, 255, size=(6, 5, 256), dtype="u1")
        fp[1, 0] = fp[0, 0]
        graph, sim = neighbours(fp, h, device="cpu", block=2, chunk=3)
        self.assertEqual(graph.shape, (6, 48))
        self.assertNotIn(1, graph[0])
        self.assertNotIn(0, graph[1])
        self.assertEqual(set(graph[0]), {-1, 2, 3, 4, 5})
        self.assertTrue(np.all(sim[:, 1:] <= sim[:, :-1]))
        for i, row in enumerate(graph):
            self.assertNotIn(i, row)


@unittest.skipUnless(
    shutil.which(os.getenv("CXX", "g++")), "g++ with OpenMP is required"
)
class NativeTests(unittest.TestCase):
    def test_aggregation_is_prediction_only(self):
        with tempfile.TemporaryDirectory() as output:
            build(output, compiler=os.getenv("CXX", "g++"))
            # Let the worker exit before removing the shared library on Windows.
            subprocess.run(
                [sys.executable, __file__, "--kernel-test", output], check=True
            )

    def _exercise(self, output):
        kernel = SeriesKernel(output, threads=1)
        ids = np.arange(32, dtype="i2")[None]
        candidates = np.asarray([[2, 32], [2, 33]], dtype="i2")
        ref = donor(candidates, np.zeros((2, 2, 2), "f"))
        ix = np.full((1, 48), -1, "i")
        ix[0, :2] = [0, 1]
        score = np.full((1, 48), -100.0, "f")
        score[0, :2] = 0.8
        extra, v, mass = kernel.propose(ids, ref, (ix, score), k=3)
        np.testing.assert_array_equal(extra[0, -3:], [32, 33, -1])
        np.testing.assert_allclose(v[0, 2], [0.5, 0.5, 0.5])
        np.testing.assert_allclose(v[0, 32], [0.25, 0.25, 0.25])
        np.testing.assert_allclose(mass[0], [0.8, 2, 2])
        ix[0, 0] = 3
        with self.assertRaises(ValueError):
            kernel.propose(ids, ref, (ix, score), k=3)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--kernel-test"]:
        NativeTests()._exercise(sys.argv[2])
    else:
        unittest.main()
