"""Integrity, denominators, control arms and net recovery for the supported time split."""
import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
INDEX = json.loads((EVIDENCE / "index.json").read_bytes())


def table(directory, name):
    with (directory / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class Calendar(unittest.TestCase):
    def test_sources_and_summaries(self):
        for name, want in INDEX["components"].items():
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), want, name)
        for study, spec in INDEX["studies"].items():
            for name, want in spec["files"].items():
                data = (EVIDENCE / study / name).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(hashlib.sha256(data).hexdigest(), want, name)

    def test_matched_arms_and_frozen_review(self):
        count = 0
        for study in ("dense_a", "anchored_a", "repeat_a", "opposed_a"):
            path = EVIDENCE / study
            protocol = json.loads((path / "protocol.json").read_bytes())
            self.assertFalse(protocol["reserved_used"])
            self.assertEqual((protocol["queries"], protocol["alerts"]), (21470, 75))
            for key in (protocol["review"], protocol["terms"]["model"]):
                self.assertIn(key, INDEX["components"].values())
            expected = {(str(seed), arm) for seed in protocol["terms"]["seeds"]
                        for arm in protocol["arms"]}
            fits = table(path, "training.tsv")
            self.assertEqual(len(fits), len(expected))
            self.assertEqual({(r["seed"], r["arm"]) for r in fits}, expected)
            count += len(fits)
        self.assertEqual(count, 192)

    def test_contrasts(self):
        count = 0
        for study in INDEX["studies"]:
            path = EVIDENCE / study
            scores = table(path, "summary.tsv")
            data = {(r["scope"], r["method"]): r for r in scores}
            self.assertEqual(len(data), len(scores))
            for row in scores:
                sizes = (int(row["molecules"]), int(row["positive"]), int(row["groups"]))
                self.assertEqual(sizes, {"full": (21470, 17884, 258),
                                         "eligible": (21395, 17810, 258)}[row["scope"]])
            for r in table(path, "effects.tsv"):
                a, b = (data[r["scope"], r[k]] for k in ("method", "base"))
                self.assertAlmostEqual(float(a["map10"]) - float(b["map10"]), float(r["delta"]), places=10)
                for label in ("active", "weak"):
                    net = int(r["new_" + label]) - int(r["lost_" + label])
                    self.assertEqual(net, int(a[label]) - int(b[label]))
                count += 1
        self.assertEqual(count, 928)


if __name__ == "__main__":
    unittest.main()
