"""Synthetic tests for optional lead priority and protection of the underlying order."""
from types import SimpleNamespace
import math
import unittest

import numpy as np

from . import priority
from .__main__ import parser
from .interface import INDEPENDENT, JOINT


class PriorityTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.tile(np.arange(72), (5, 1))
        self.value = np.arange(360, dtype="d").reshape(5, 72) - 50
        self.order = self.ids[:, 71:61:-1].copy()
        self.blocked = np.array([False, True, False, False, False])
        self.ids[3, 71] = -1
        self.value[3, 71] = np.nan

    def test_share(self):
        c = priority.scores(self.ids, self.value, self.order, self.blocked)
        self.assertEqual(c[0][0], "available")
        self.assertAlmostEqual(c[0][1], 1 - math.exp(-1))
        self.assertEqual(c[0], c[4])
        self.assertEqual(c[1], ("identity_alert", None))
        self.assertEqual(c[3], ("outside_nomination", None))
        for ix in ([1, 0, 0, 4, 3], [0], [3]):
            self.assertEqual(priority.scores(self.ids[ix], self.value[ix], self.order[ix], self.blocked[ix]),
                             [c[i] for i in ix])

    def test_unsafe(self):
        for field, at, replacement in ((0, (0, 2), 8), (0, (0, 0), 2637),
                                       (1, (0, 3), np.nan), (2, (2, 2), 71), (2, (4, 0), -1)):
            a = [x.copy() for x in (self.ids, self.value, self.order, self.blocked)]
            a[field][at] = replacement
            with self.assertRaises(ValueError):
                priority.scores(*a)

    def test_attachment(self):
        rows = [dict(identity_alert=j == 2, targets=[dict(rank=i + 1, evidence={}) for i in range(10)])
                for j in range(5)]
        provenance = {}
        pkt = SimpleNamespace(native=self.ids, blocked=self.blocked, components={"registered": (None, self.value)})
        before = self.order.copy()
        priority.attach(rows, pkt, self.order, provenance)
        np.testing.assert_array_equal(before, self.order)
        self.assertEqual(provenance["lead_priority"]["algorithm"], priority.ALGORITHM)
        for j, row in enumerate(rows):
            self.assertEqual(row["targets"][0]["evidence"]["lead_priority"] is None, j in [1, 2, 3])
            self.assertEqual([e["rank"] for e in row["targets"]], list(range(1, 11)))
            self.assertTrue(all(not k["evidence"] for k in row["targets"][1:]))

    def test_scope(self):
        a = parser()
        self.assertFalse(a.parse_args(["predict", "req", "out"]).lead_priority)
        self.assertTrue(a.parse_args(["predict", "req", "out", "--lead-priority"]).lead_priority)
        r = dict(mode=INDEPENDENT, route="recovery", coverage="established")
        priority.available(SimpleNamespace(**r))
        for key, v in [("coverage", "reviewed"), ("mode", JOINT), ("route", "balanced")]:
            with self.assertRaises(ValueError):
                priority.available(SimpleNamespace(**{**r, key: v}))

    def test_extended_gallery_overlap(self):
        from .extensions import describe_individual, REGISTERED
        examples = [dict(identity_alert=False, applied="agreement", evidence={},
                         targets=[dict(evidence={})]) for _ in range(5)]
        choice = SimpleNamespace(eligible=[True, False, False, True, True])
        describe_individual(examples, choice)
        self.assertEqual(examples[2]["applied"], REGISTERED)
        self.assertTrue(examples[2]["identity_alert"])
        self.assertFalse(examples[2]["evidence"]["extra_ranking_eligible"])
        self.assertFalse(examples[0]["identity_alert"])
        self.assertEqual(examples[0]["applied"], "agreement")
        pkt = SimpleNamespace(native=self.ids, blocked=self.blocked, components={"registered": (None, self.value)})
        priority.attach(examples, pkt, self.order, {})
        self.assertIsNone(examples[2]["targets"][0]["evidence"]["lead_priority"])
        examples[0]["identity_alert"] = True
        with self.assertRaises(ValueError):
            describe_individual(examples, choice)
