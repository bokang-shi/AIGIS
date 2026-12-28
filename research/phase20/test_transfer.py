"""Verification of release provenance and aggregate pharmacology comparisons."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().with_name("response")


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = json.loads((ROOT / "transfer_checks.json").read_bytes())
        cls.manifest = json.loads((ROOT / "transfer.json").read_bytes())

    def test_chemistry_and_forecasts(self):
        self.assertEqual(self.manifest["base_index_sha256"], sha(ROOT.parents[1] / "phase19/response/weights.json"))
        self.assertEqual(len(self.manifest["heads"]), 6)
        self.assertEqual(len(self.manifest["backbones"]), 6)
        for label in ("choice", "paired"):
            note = self.stats["replay"][label]
            self.assertEqual(note["archive"], self.manifest["review"])
            self.assertEqual(note["samples"], 573 * 2607)
            self.assertLess(note["max_abs"], .00030)
            self.assertEqual(note["fingerprint_differences"], [0] * 5)
            for file, digest in note["programs"].items():
                self.assertEqual(sha(ROOT / file), digest)
            self.assertEqual(len(note["metrics"]), 4)
            for row in note["metrics"].values():
                self.assertEqual(row["native"], row["archive"])

    def test_matched_pairs(self):
        rows = {(r["task"], r["method"]): r for r in self.stats["measures"]}
        self.assertEqual(len(rows), 81)
        for d in self.stats["differences"]:
            method, control = [rows[d["test"], d[key]] for key in ("model", "ref")]
            self.assertEqual(method["order"], control["order"])
            self.assertEqual(method["n"], control["n"])
            self.assertEqual(method["n"], d["rows"])
            self.assertAlmostEqual(float(method["auc"]) - float(control["auc"]), float(d["delta"]), places=8)
            self.assertLessEqual(float(d["lo"]), float(d["delta"]))
            self.assertGreaterEqual(float(d["hi"]), float(d["delta"]))

    def test_reversal_cohort(self):
        rows = self.stats["reversals"]
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertEqual(int(row["drug_pairs"]), 480)
            self.assertEqual(int(row["n"]), 47595)
            self.assertEqual(int(row["drugs"]), 46)
