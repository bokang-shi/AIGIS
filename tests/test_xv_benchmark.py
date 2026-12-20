"""Benchmark score contracts on tiny synthetic rankings."""

import importlib.util
from pathlib import Path
import runpy
import unittest

import numpy as np

score = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "research"
        / "benchmark"
        / "score_top10.py"
    )
)["score"]


@unittest.skipUnless(
    importlib.util.find_spec("scipy"), "Sparse active labels require SciPy"
)
class BenchmarkScoreTests(unittest.TestCase):
    def test_precision_and_recall_include_actives_beyond_ten(self):
        from scipy import sparse

        labels = sparse.csr_matrix(([1, 1, 1], ([0, 0, 0], [0, 3, 15])), shape=(2, 16))
        ten = np.tile(np.arange(10), (2, 1))
        for ref in (labels, sparse.csr_array(labels)):
            result = score(ten, ref)
            self.assertEqual(result["queries"], 2)
            self.assertEqual(result["active_queries"], 1)
            self.assertEqual(result["associations"], 3)
            self.assertEqual(result["recovered"], 2)
            self.assertEqual(result["MAP10"], 0.5)
            self.assertEqual(result["Hit1"], 1.0)
            self.assertAlmostEqual(result["Recall10"], 2 / 3)

    def test_recall_is_mean_per_molecule(self):
        from scipy import sparse

        labels = sparse.csr_matrix(([1, 1, 1], ([0, 0, 1], [0, 15, 12])), shape=(2, 16))
        result = score(np.tile(np.arange(10), (2, 1)), labels)
        self.assertEqual(result["associations"], 3)
        self.assertEqual(result["recovered"], 1)
        self.assertEqual(result["Recall10"], 0.25)
        self.assertEqual(result["Hit1"], 0.5)

    def test_refuses_repeated_ids_and_missing_or_nonbinary_activity(self):
        from scipy import sparse

        ten = np.arange(10)[None, :]
        with self.assertRaises(ValueError):
            score(ten, sparse.csr_matrix((1, 10)))
        with self.assertRaises(ValueError):
            score(ten, sparse.csr_matrix(np.full((1, 10), -1)))
        with self.assertRaises(ValueError):
            score(np.zeros_like(ten), sparse.csr_matrix(np.ones((1, 10))))


if __name__ == "__main__":
    unittest.main()
