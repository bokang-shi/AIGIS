"""Cross-check counts, provenance and protected ranks from public summaries."""
import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "evidence"


def rows(name):
    with (FOLDER / name).open("r", encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class CandidateTests(unittest.TestCase):
    def test_provenance(self):
        checks = json.loads((FOLDER / "signed.json").read_bytes())
        self.assertEqual(set(checks), {"sealed.json", "fits.tsv", "whole.tsv", "late.tsv", "splits.tsv"})
        for name, digest in checks.items():
            self.assertEqual(hashlib.sha256((FOLDER / name).read_bytes()).hexdigest(), digest)
        seal = json.loads((FOLDER / "sealed.json").read_bytes())
        self.assertFalse(seal["labels"])
        self.assertEqual(seal["study"], hashlib.sha256((ROOT / "tournament20.py").read_bytes()).hexdigest())
        fits = rows("fits.tsv")
        self.assertEqual(len(fits), 72)
        self.assertEqual(len({r["model"] for r in fits}), 72)
        self.assertEqual({(x["name"], int(x["seed"]), int(x["k"])) for x in fits},
                         {(name, seed, k) for name in ("slate", "local", "ap", "geometry", "mapped", "sham")
                          for seed in seal["seeds"] for k in range(4)})
        self.assertEqual({r["name"] for r in rows("whole.tsv")}, set(seal["arms"]))

    def test_changes(self):
        values = {r["name"]: r for r in rows("whole.tsv")}
        base = values["start"]
        arm = values["union__late"]
        self.assertEqual((arm["queries"], arm["positive"], arm["first_changed"]), ("21856", "18164", "0"))
        for kind in ("active", "weak"):
            delta = int(arm[kind + "_added"]) - int(arm[kind + "_lost"])
            self.assertEqual(delta, 19)
            self.assertEqual(float(arm[kind]) - float(base[kind]), delta)
        self.assertAlmostEqual(float(arm["ap"]), .771434942, places=8)
        self.assertLess(float(arm["ap_low"]), 0)
        self.assertGreater(float(arm["ap_high"]), 0)
        self.assertLess(float(values["union"]["ap"]), float(values["registered"]["ap"]))


if __name__ == "__main__":
    unittest.main()
