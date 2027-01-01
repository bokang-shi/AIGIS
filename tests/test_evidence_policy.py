"""Assay history and weak-only retrieval without fitted or patient data."""
import unittest
from types import SimpleNamespace

import numpy as np

from aigis.release.discovery.engine.workspace.chemical import ChemicalEvidence
from aigis.release.discovery.engine.workspace.evidence import (
    annotate, classify, direction, index_reports, reviewed_route,
)


class HistoryPolicy(unittest.TestCase):
    def test_exact_and_bounded_values(self):
        for value, relation, outcome in (
            (1000, "=", "active"), (1000, "<=", "active"), (1000, "<", "active"),
            (1000, ">", "weak"), (1000, ">=", None), (1001, ">=", "weak"),
            (1001, "=", "weak"), (1001, "<", None), (999, ">", None),
            (0.5, "=", "active"), (0, "=", None), (-1, ">", None),
            (float("nan"), "<", None), (float("inf"), ">", None), (5, "~", None),
        ):
            with self.subTest(value=value, relation=relation):
                self.assertEqual(direction(value, relation), outcome)

    def test_scope_and_endpoint(self):
        def observed(sign, endpoint, form="parent"):
            return dict(reason="eligible", side=sign, endpoint=endpoint, form=form)
        a = observed("active", "IC50")
        b = observed("weak", "Ki")
        self.assertEqual(classify([a, b], 1), ("conflict", "between_endpoints"))
        self.assertEqual(classify([a, b, observed("weak", "IC50")], 1), ("conflict", "within_endpoint"))
        self.assertEqual(classify([a, dict(b, form="related")], 1), ("conflict", "identity_group"))
        self.assertEqual(classify([a, dict(b, reason="nonhuman_assay")], 1), ("active", "concordant"))
        self.assertEqual(classify([dict(a, reason="origin_unverified")], 33)[0], "withheld")
        self.assertEqual(classify([], 32), ("mechanism", "curated_exclusion"))
        self.assertEqual(classify([], 16), ("unsigned", "registration"))
        self.assertEqual(classify([], 4), ("unsigned", "reference_only"))
        self.assertEqual(classify([a], 33), ("active", "concordant"))

    def test_form_and_group_gate(self):
        self.assertEqual(reviewed_route([0], [1], [0]), "signed_mix")
        self.assertEqual(reviewed_route([], [2], []), "chemical_neighbours")
        self.assertIsNone(reviewed_route([], [2], [1]))
        self.assertIsNone(reviewed_route([], [], [1]))
        self.assertIsNone(reviewed_route([], [], []))
        with self.assertRaises(ValueError):
            reviewed_route([1], [], [])

    def test_withheld_values_are_visible_without_a_sign(self):
        x = dict(g=[4, 4, 4], row=[8, 8, 8], reason=[4, 5, 2], i=[1, 1, 2],
                 ep=[0, 2, 1], year=[2010, 2012, 0], doc=[0, 1, -1], source=[0, 0, 0],
                 ref=[3, 4, 0], assay=[5, 6, 0], rel=[1, 1, 0],
                 value=[8000., 500., np.nan], y=[0, 1, -1], uncertain_origin=[False, True, False])
        docs = SimpleNamespace(iloc=[SimpleNamespace(publication_id="a", doc="A"),
                                     SimpleNamespace(publication_id="", doc="B")])
        free = {"status": "unsigned", "flags": 3}
        annotate(free, x, index_reports(x)[4, 8], "CCC", {1: "CCC"}, docs)
        self.assertEqual(free["status"], "withheld")
        self.assertEqual(free["parent_observations"], 2)
        self.assertEqual(free["counts"]["date_or_source"], 1)
        self.assertEqual([o["reference"] for o in free["observations"]], ["a", "B"])
        self.assertTrue(all("side" not in obs for obs in free["observations"]))
        x["reason"] = [0, 0, 2]
        conflict = {"status": "unsigned", "flags": 3}
        annotate(conflict, x, range(3), "CCC", {1: "CCC"}, docs)
        self.assertEqual(conflict["status"], "conflict")
        self.assertEqual(conflict["basis"], "between_endpoints")
        self.assertEqual({o["side"] for o in conflict["observations"]}, {"active", "weak"})


class ChemistryFallback(unittest.TestCase):
    def setUp(self):
        self.h = dict(h_g=np.array([1, 2, 2, 3, 4, 5]), h_row=np.array([0, 1, 2, 0, 3, 4]),
                      h_y=np.array([0, 1, 0, 1, 1, 1]))
        self.ce = ChemicalEvidence(self.h, np.arange(1, 6), 6)
        self.ids = np.array([[1, 2, 3], [1, 2, 3]])
        self.sim = np.array([[0.8, 0.7, 0.6], [0.8, 0.7, 0.6]])

    def test_mask_before_selection_and_no_popularity_padding(self):
        score, _ = self.ce.score(1, [0, 3], self.ids, self.sim)
        self.assertEqual(self.ce.order(score["chemical"]).tolist(), [1])
        score, _ = self.ce.score(1, [0, 1, 3], self.ids, self.sim)
        self.assertEqual(self.ce.order(score["chemical"]).tolist(), [])
        score, _ = self.ce.score(1, [0], self.ids, np.zeros_like(self.sim))
        self.assertEqual(self.ce.order(score["chemical"]).tolist(), [])

    def test_reject_active_group_partial_mask_and_self_or_duplicate_votes(self):
        for g, mask, ids, sim in [
            (1, [], self.ids, self.sim), (1, [0], self.ids - 1, self.sim),
            (1, [0], np.ones_like(self.ids), self.sim), (1, [0], self.ids, self.sim[:, ::-1]),
            (1, [0], self.ids, self.sim * np.nan), (5, [4], self.ids, self.sim),
        ]:
            with self.subTest(group=g, mask=mask):
                with self.assertRaises(ValueError):
                    self.ce.score(g, mask, ids, sim)

    def test_stable_tie_break(self):
        self.assertEqual(self.ce.order(np.array([0., 1., 1., 0., 2.])).tolist(), [4, 1, 2])
