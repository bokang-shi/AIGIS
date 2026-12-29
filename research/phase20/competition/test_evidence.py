"""Public arithmetic checks. No scientific dependencies, private data or GPU."""
from pathlib import Path
import csv
import json
import unittest

ROOT = Path(__file__).resolve().parent / "evidence"


def rows(name):
    with (ROOT / (name + ".tsv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class PairArchive(unittest.TestCase):
    def test_model_index(self):
        models = json.loads((ROOT / "models.json").read_text())
        panels = json.loads((ROOT / "panels.json").read_text())
        self.assertEqual(len(models), 154)
        self.assertEqual(len(panels), 6)
        for tag, value in panels.items():
            self.assertEqual(sum(key.startswith(tag + "/") for key in models), value["models"])
        for entry in models.values():
            self.assertEqual(set(entry), {"weights", "predictions", "card", "neighbours"})
            for digest in entry.values():
                self.assertRegex(digest, r"^[a-f0-9]{64}$")

    def test_comparisons(self):
        archive = {}
        observations = rows("comparison")
        self.assertEqual(len(observations), 408)
        for row in observations:
            pred = float(row["predicted"])
            truth = int(row["truth"])
            tp = float(row["tp"])
            self.assertAlmostEqual(tp + float(row["fp"]), pred)
            self.assertAlmostEqual(tp + float(row["fn"]), truth)
            self.assertAlmostEqual(tp / pred if pred else 0., float(row["precision"]))
            self.assertAlmostEqual(tp / truth, float(row["recall"]))
            self.assertLessEqual(pred, int(row["n"]))
            if row["rule"] == "archive":
                key = (row["study"], row["cohort"], row["method"])
                self.assertNotIn(key, archive)
                archive[key] = row
        effects = rows("effects")
        self.assertEqual(len(effects), 2880)
        for effect in effects:
            key = (effect["study"], effect["cohort"])
            name = effect["metric"]
            ref = float(archive[key + (effect["base"],)][name])
            result = float(archive[key + (effect["method"],)][name])
            self.assertAlmostEqual(result - ref, float(effect["delta"]))
            self.assertLessEqual(float(effect["lo"]), float(effect["hi"]))

    def test_fixed_budget(self):
        bank = {}
        for item in rows("budget"):
            key = (item["tag"], item["budget"], item["method"])
            self.assertNotIn(key, bank)
            picked, found = int(item["count"]), float(item["recovered"])
            bank[key] = picked, found
            self.assertAlmostEqual(found / picked, float(item["precision"]))
            self.assertAlmostEqual(found / int(item["positive"]), float(item["recall"]))
        self.assertEqual(len(bank), 144)
        comparisons = rows("yield")
        self.assertEqual(len(comparisons), 1512)
        for row in comparisons:
            loc = (row["tag"], row["budget"])
            n, a = bank[loc + (row["method"],)]
            m, b = bank[loc + (row["base"],)]
            self.assertEqual(n, m)
            self.assertEqual(n, int(row["count"]))
            self.assertAlmostEqual(a - b, float(row["change"]))
            self.assertLessEqual(float(row["lo"]), float(row["hi"]))
        for cohort, count, baseline, restored in (("drug", 2296, 2115, 2203),
                                                   ("protein", 1629, 1540, 1590)):
            key = (cohort, "count_Komet")
            for method, hits in (("Komet", baseline), ("with_relation", restored)):
                n, found = bank[key + (method,)]
                self.assertEqual(n, count)
                self.assertAlmostEqual(found, hits)
        self.assertEqual(len(rows("sensitivity")), 384)


if __name__ == "__main__":
    unittest.main()
