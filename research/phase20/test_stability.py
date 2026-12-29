"""Stability integration, parameter boundaries and exported first-rank evidence."""
import copy
import csv
import io
import json
import unittest
from dataclasses import replace
from importlib.util import find_spec

from . import extensions
from .__main__ import parser
from .interface import download, ranked, JOINT
from .test_interface import example, result


def trial():
    req = replace(example(False), mode=JOINT)
    rows = result(req)
    messages = [
        dict(status="changed", retained=8, leader_changes=2, membership_changes=1,
             order_changes=4, message="The first target changed in 2 of 8 partial libraries."),
        dict(status="blocked", retained=0, leader_changes=None, membership_changes=None,
             order_changes=None, message="Identity alert. Excluded from the library check."),
    ]
    return req, rows, messages


class LibrarySensitivity(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy") and find_spec("threadpoolctl"), "Requires numerical libraries")
    def test_partial_library_rechecks_molecular_identities(self):
        from .joint.stability_engine_test20 import check
        self.assertEqual(check(), 136)

    def test_argument_is_opt_in(self):
        a = parser().parse_args(["predict", "in", "out"])
        self.assertFalse(a.library_stability)
        b = parser().parse_args(["predict", "in", "out", "--ranking-build", "adaptive",
                                 "--library-stability"])
        self.assertTrue(b.library_stability)

    def test_first_target_only(self):
        req, rows, messages = trial()
        orig = copy.deepcopy(rows)
        extensions.describe_stability(rows, messages)
        data = ranked(req, rows, {})
        tab = list(csv.DictReader(io.StringIO(download(data).decode()), delimiter="\t"))
        self.assertEqual(len(tab), 20)
        for i, row in enumerate(tab):
            query, rank = divmod(i, 10)
            self.assertEqual(row["accession"], orig[query]["targets"][rank]["accession"])
            evidence = json.loads(row["evidence_json"])
            if rank == 0:
                self.assertEqual(evidence["library_stability"], messages[query])
            else:
                self.assertNotIn("library_stability", evidence)
        self.assertEqual(data["results"][0]["evidence"]["library_stability"], messages[0])

    def test_inconsistent_counts(self):
        for change in (dict(leader_changes=0), dict(order_changes=1), dict(retained=7),
                       dict(status="blocked"), dict(status="unchanged"), dict(message=""),
                       dict(membership_changes=-1), dict(order_changes=9)):
            _, rows, messages = trial()
            messages[0].update(change)
            with self.assertRaises(ValueError):
                extensions.describe_stability(rows, messages)
        _, rows, messages = trial()
        messages[1]["leader_changes"] = 0
        with self.assertRaises(ValueError):
            extensions.describe_stability(rows, messages)

    @unittest.skipUnless(find_spec("numpy"), "NumPy unavailable")
    def test_voter_reconstruction(self):
        from .joint.stability_test20 import exercise
        from .joint.stability20 import REPEATS
        # One pass on the supplied order and one after permutation.
        self.assertEqual(exercise()["comparisons"], 2 * REPEATS)
