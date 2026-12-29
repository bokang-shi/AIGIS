"""Confirm public training receipts, paired changes and provenance."""
from pathlib import Path
import csv
import hashlib
import json
import unittest

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class DualGraph(unittest.TestCase):
    def test_fits_and_results(self):
        for label, n, sign in (("bindingdb", 14928, -1), ("biosnap", 9766, 1)):
            root = HERE / "evidence" / "dual_graph" / label
            doc = json.loads((root / "index.json").read_bytes())
            for name, pin in doc["files"].items():
                if name.endswith(".tsv"):
                    self.assertEqual(sha(root / name), pin)
            for name, pin in doc["protocol"]["implementation"].items():
                folder = HERE.parent / "competition" if name == "history_sets20.py" else HERE
                self.assertEqual(sha(folder / name), pin)
            jobs = doc["models"]
            self.assertEqual(len({(x["seed"], x["cell"]) for x in jobs}), 96)
            self.assertEqual(sum(x["fits"] for x in jobs), 768)
            table = {r["method"]: r for r in read(root / "summary.tsv")}
            self.assertTrue(all(int(x["n"]) == n for x in table.values()))
            for delta in read(root / "comparisons.tsv"):
                a, b = [table[delta[k]] for k in ("method", "reference")]
                for key in ("auroc", "ap", "within_drug", "within_protein"):
                    self.assertAlmostEqual(float(a[key]) - float(b[key]), float(delta[key]))
            self.assertGreater(sign * (float(table["relation"]["auroc"]) -
                                       float(table["direct"]["auroc"])), 0)


if __name__ == "__main__":
    unittest.main()
