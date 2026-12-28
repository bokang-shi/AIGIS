"""Reproduce historical and focused counts using aggregate evidence only."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent / "evidence"


def read(name, pin):
    data = (ROOT / name).read_bytes()
    # Preserve source provenance even on a checkout with CRLF conversion.
    content = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != pin:
        raise ValueError(name)
    return list(csv.DictReader(content.decode("utf8").splitlines(), delimiter="\t"))


def value(a, b, sign):
    delta = float(a) - float(b)
    return -delta if sign == "lower" else delta


class HistoricalRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = json.loads((ROOT / "archive.json").read_bytes())
        cls.meta = json.loads((ROOT / "revisited.json").read_bytes())
        cls.old = read("archived_direct.tsv", old["tables"]["direct"]["export_sha256"])
        cls.printed = read("archived_literature.tsv", old["tables"]["literature"]["export_sha256"])
        cls.updated = read("revisited.tsv", cls.meta["sha256"])

    def test_archived_count(self):
        self.assertEqual(len(set(x["id"] for x in self.old)), 480)
        self.assertEqual(len(self.printed), 12)
        self.assertEqual(Counter(r["verdict"] for r in self.old), self.meta["historical"])
        for r in self.old:
            v = value(r["aigis_best"], r["competitor_score"], r["better"])
            self.assertEqual("Tie" if abs(v) < 1.e-10 else "Win" if v > 0 else "Loss", r["verdict"])

    def test_all_and_only_historical_losses(self):
        data = {r["id"]: r for r in self.old if r["verdict"] == "Loss"}
        self.assertEqual(len(self.updated), len(data))
        self.assertEqual({r["key"] for r in self.updated}, set(data))
        for r in self.updated:
            past = data[r["key"]]
            for old, new in (("metric", "metric"), ("competitor", "competitor"),
                             ("n", "n"), ("panel", "panel"), ("better", "favourable")):
                self.assertEqual(past[old], r[new])
            if r["panel"] == "H6":
                self.assertEqual(past["competitor_score"], format(float(r["opponent"]), ".8f"))
            else:
                self.assertAlmostEqual(float(past["competitor_score"]), float(r["opponent"]), places=9)
            self.assertAlmostEqual(float(past["aigis_best"]), float(r["historical"]), places=9)

    def test_advantages_and_intervals(self):
        totals = Counter()
        for r in self.updated:
            if r["origin"] == "closed":
                self.assertEqual(r["panel"], "I4")
                self.assertFalse(r["current"] or r["advantage"] or r["percent"])
                totals["unscored"] += 1
                continue
            a = value(r["current"], r["opponent"], r["favourable"])
            self.assertAlmostEqual(a, float(r["advantage"]), places=9)
            self.assertAlmostEqual(100 * a / float(r["opponent"]), float(r["percent"]), places=7)
            lo, hi = float(r["low"]), float(r["high"])
            self.assertTrue(lo <= a <= hi)
            verdict = "level" if abs(a) < 1.e-10 else "ahead" if a > 0 else "behind"
            totals[verdict] += 1
            self.assertEqual(verdict, r["result"])
            interval = "positive" if lo > 0 else "negative" if hi < 0 else "unresolved"
            self.assertEqual(interval, r["interval"])
        self.assertEqual(totals, self.meta["current"])
        self.assertEqual(totals, dict(ahead=10, behind=10, level=1, unscored=2))

    def test_validation_rule(self):
        details = read("comparison.tsv", self.meta["sources"]["binary/comparison"])
        for r in self.updated:
            if r["evidence"] != "binary":
                continue
            row = [e for e in details if (e["n"], e["study"], e["method"], e["rule"]) ==
                   (r["n"], "history_sets", r["method"], "archive")]
            self.assertEqual(len(row), 1)
            self.assertEqual(row[0][r["metric"].lower()], r["current"])


if __name__ == "__main__":
    unittest.main()
