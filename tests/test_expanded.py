"""Small artificial arrays exercise the optional ranker without trained assets."""

import csv
import io
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from aigis._prediction_cli import csv_text
from aigis.expanded import ExpandedPredictor
from aigis.expanded.probes import select
from aigis.expanded.resources import registry
from aigis.predictor import TargetPredictor


class Selection(unittest.TestCase):
    def test_registry(self):
        entry = registry()["expanded-cbp23-01"]
        self.assertEqual(len(entry["files"]), 6)
        self.assertIn("pockets.npz", entry["files"])

    def test_legacy_keeps_priority(self):
        with patch("aigis.expanded.ExpandedPredictor") as new, patch("aigis.predictor.CompactPredictor") as old:
            p = TargetPredictor(compact_dir="legacy", expanded_dir="second")
            p.predict("one")
            old.return_value.predict.assert_called_once_with("one", top_k=10)
            p.predict_many(["two"], task="expanded-affinity", exclude=["A"])
            new.return_value.predict_many.assert_called_once_with(
                ["two"], task="affinity", top_k=10, exclude=["A"])
            with self.assertRaises(ValueError):
                p.predict("one", exclude=["A"])
            solo = TargetPredictor(expanded_dir="second")
            self.assertEqual(solo.tasks, ("general", "affinity", "inhibition"))
            solo.predict("three")
            new.return_value.predict.assert_called_once_with("three", top_k=10, task="general", exclude=())

    def test_known_target_filter(self):
        from types import SimpleNamespace
        p = object.__new__(ExpandedPredictor)
        p.info = dict(bundle="toy", reference_view="toy")
        counts = np.ones((2, 2, 4), dtype=int)
        axis = dict(global_index=np.arange(4), gene_symbol=list("ABCD"),
                    uniprot_accession=list("WXYZ"), chembl_target_id=list("1234"),
                    chembl=counts, patent=counts)
        p._engine = SimpleNamespace(
            masks={"general": np.array([True, True, True, False])}, counts=counts,
            axis=axis, broad=np.ones(4, dtype=int))
        masses = np.tile([0.2, 0.1, 0.1, 0.6], (3, 1))
        result = p._result(masses, "test", False, "general", 10, {0})
        self.assertEqual([r["symbol"] for r in result["targets"]], ["B", "C"])
        self.assertEqual(result["candidate_count"], 2)
        first = next(csv.DictReader(io.StringIO(csv_text([dict(id="test", **result)], False))))
        self.assertEqual(first["excluded_accessions"], "W")
        self.assertAlmostEqual(float(first["score"]), 0.1)
        self.assertEqual(first["patent_affinity_active"], "1")

    def test_pocket_restrictions(self):
        pockets = dict(targets=np.arange(5), family=np.array([0, 0, 1, 1, 1]),
                       shared=np.full((5, 5), 80), same=np.diag([80] * 5))
        pockets["same"][:2, 2:] = [[70, 10, 75], [20, 60, 0]]
        pockets["shared"][1, 4] = 64
        choices, n = select(pockets, [0, 1], None)
        self.assertEqual((n, [x[0] for x in choices]), (2, [2, 3]))
        with self.assertRaisesRegex(ValueError, "same family"):
            select(pockets, [0, 2], None)
        with self.assertRaisesRegex(ValueError, "two other"):
            select(pockets, [0, 1], [0, 1, 2, 4])
        pockets["same"][0, 3] = 72
        with self.assertRaisesRegex(ValueError, "opposite"):
            select(pockets, [0, 1], None)


@unittest.skipUnless(find_spec("scipy"), "requires expanded extra")
class Scoring(unittest.TestCase):
    def test_heads_and_masks(self):
        from aigis.expanded._engine import distributions
        counts = np.ones((2, 2, 3), int)
        counts[0, 0, 2] = 0
        z = np.zeros((1, 7, 3))
        z[0, 0, 0] = 1
        z[0, 1, 0] = 2
        z[0, 2, 0] = -1
        z[0, 4, 0] = np.log(3)
        scores = distributions(z, counts, np.array([0, 0, 2]))
        np.testing.assert_allclose(scores.sum(2), 1)
        self.assertAlmostEqual(scores[0, 0, 0] / scores[0, 0, 1], np.exp(0.2) * 1.5**0.4)
        self.assertAlmostEqual(scores[0, 1, 0] / scores[0, 1, 1], np.exp(1.2))
        self.assertLess(scores[0, 0, 2], 1e-20)
        self.assertAlmostEqual(scores[0, 2, 2], 1)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            distributions(z + np.nan, counts, np.ones(3))

    def test_parent_and_batch_features(self):
        from aigis.expanded._engine import inputs
        x, s, fragments = inputs("c1ccccc1.[Na+]")
        self.assertTrue(fragments)
        np.testing.assert_array_equal(x, inputs(s)[0])
        self.assertEqual(x.shape, (10240,))
        with self.assertRaises(ValueError):
            inputs("c1ccccc1.CC")
