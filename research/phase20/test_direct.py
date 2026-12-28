"""Test the direct inference interface without private models or records."""
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from .direct import (SCHEMA, ResponseWorker, axis, check_profile, clearance,
                     deliver_rows)
from .interface import INDEPENDENT, JOINT, Request, digest, download, encode


def request(mode=INDEPENDENT):
    return Request(mode, "established", "balanced", False, ("a", "b", "c"),
                   ("C", "CC", "CCC"), digest(encode({"example": True})))


AXIS = {i: f"Q{i:05d}" for i in range(10)}


class Direct(unittest.TestCase):
    def test_receptor_mapping_authentication(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "targets.tsv"
            path.write_text("t\taccession\tboth\n0\tP12345\tTrue\n", encoding="ascii")
            with self.assertRaises(ValueError):
                axis(path, [0])

    def test_experimental_modes_are_deliberate(self):
        check_profile(request())
        check_profile(request(JOINT))
        for req in (replace(request(), coverage="reviewed"), replace(request(), objective="recovery")):
            with self.assertRaises(ValueError):
                check_profile(req)
        with self.assertRaises(ValueError):
            ResponseWorker(None, None)

    def test_alert_withholds_ranks_and_keeps_input_hash(self):
        req = request()
        order = list(AXIS)
        out = deliver_rows(req, [0, 2], [order, order[::-1]], AXIS, {"voters": None})
        self.assertEqual(out["schema"], SCHEMA)
        self.assertEqual(out["canonical_input_sha256"], digest(req.tsv()))
        self.assertNotEqual(out["issued_input_sha256"], digest(req.tsv()))
        self.assertEqual(out["status"][1], dict(query_id="b", state="overlap_guard"))
        self.assertEqual([r["query_id"] for r in out["results"]], ["a", "c"])
        self.assertEqual(len(download(out).splitlines()), 21)
        self.assertFalse(any(line.startswith(b"b\t") for line in download(out).splitlines()))
        with self.assertRaises(ValueError):
            deliver_rows(req, [0, 0], [order, order], AXIS, {"voters": None})

    def test_empty_and_single_voter(self):
        empty = deliver_rows(request(JOINT), [], [], AXIS, {"voters": 0})
        self.assertFalse(empty["results"])
        self.assertEqual(len(download(empty).splitlines()), 1)
        self.assertEqual(len(empty["status"]), 3)
        out = deliver_rows(request(JOINT), [1], [list(AXIS)], AXIS, {"voters": 1})
        self.assertEqual(out["results"][0]["applied"], "individual_protein")

    def test_complete_joint_and_response_coverage(self):
        class Fake:
            def annotate(self, words, targets):
                if tuple(words) != ("C", "CCC") or len(targets) != 2:
                    raise ValueError("Only approved molecules.")
                return [[None] + [1.5] * 9 for _ in words]

        req = replace(request(JOINT), response=True)
        out = deliver_rows(req, [0, 2], [list(AXIS)] * 2, AXIS, {"voters": 2}, Fake())
        for row in out["results"]:
            self.assertEqual(row["applied"], "shared_reports")
            self.assertEqual(row["targets"][0]["response_status"], "outside_response_axis")
            self.assertEqual(row["targets"][1]["response_margin"], 1.5)

    @unittest.skipUnless(find_spec("numpy"), "Requires numpy")
    def test_three_independent_reasons_to_withhold(self):
        import numpy as np

        fp = np.zeros((4, 5, 256), dtype="u1")
        fp[:, 0, 1] = np.arange(4)
        raw = np.array([b"A", b"B", b"C", b"D"], dtype="S14")
        neutral = np.array([b"E", b"F", b"G", b"H"], dtype="S14")
        bank = dict(key=np.array([b"A", b"F"], dtype="S14"),
                    fingerprint=np.array([digest(fp[2, 0].tobytes())], dtype="S64"))
        np.testing.assert_array_equal(clearance(raw, neutral, fp, bank), [False, False, False, True])
        with self.assertRaises(ValueError):
            clearance(raw, neutral, fp[:2], bank)
