"""Check the published aggregate accounting without access to research records."""

import json
import unittest
from pathlib import Path


class DevelopmentAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "docs" / "pre-proteome-results.json"
        cls.data = json.loads(path.read_text(encoding="utf8"))
        cls.counts = cls.data["units"]

    def check_comparison(self, original, reviewed, record):
        # Only later predictions change. A pooled rate delta has a larger denominator.
        raw = record["later_reference"]
        new = record["later_review"]
        fold = record["changes_by_fold"]
        ratio = self.counts["later_positive_queries"] / self.counts["pooled_positive_queries"]
        for key in ("map10", "recall10", "hit1"):
            self.assertAlmostEqual(reviewed[key] - original[key], (new[key] - raw[key]) * ratio)
        for key in ("active_entries", "weak_entries", "support_6_25_hits"):
            self.assertEqual(reviewed[key] - original[key], new[key] - raw[key])
            self.assertEqual(sum(fold[key]), new[key] - raw[key])
        for summary in (raw, new):
            self.assertEqual(summary["active_entries"], summary["active_1_5"] + summary["active_6_10"])
        flow = record["entry_flow"]
        active = flow["gain"] - flow["lost"]
        weak = flow["weak_added"] - flow["weak_removed"]
        self.assertEqual(active, reviewed["active_entries"] - original["active_entries"])
        self.assertEqual(weak, reviewed["weak_entries"] - original["weak_entries"])
        self.assertEqual(active + weak + flow["unknown_delta"], 0)
        self.assertEqual(sum(fold["first_hits"]), flow["improved_first"] - flow["lost_first"])

    def test_independent_accounting(self):
        cfg = self.data["pooled"]["Independent Prediction"]
        self.check_comparison(cfg["adapted_reference"], cfg["selected_review"], cfg["comparison"])
        for name, support in cfg["pooled_support"].items():
            for key in ("hits", "weak", "positives", "measured_positive_targets", "recovered_targets"):
                counts = [group[key] for label, group in support.items() if label != "total"]
                self.assertEqual(sum(counts), support["total"][key])
            self.assertEqual(support["total"]["hits"], cfg[name]["active_entries"])

    def test_joint_accounting(self):
        compositions = self.data["pooled"]["Joint Prediction"]
        self.assertEqual(len(compositions), 8)
        for label, library in compositions.items():
            with self.subTest(library=label):
                pairs = library["matched"]
                self.assertEqual(len(pairs), 6)
                primary = library["highest_reference_map10"]
                self.assertEqual(primary, max(pairs, key=lambda k: pairs[k]["reference"]["map10"]))
                pair = pairs[primary]
                self.check_comparison(pair["reference"], pair["review"], library["comparison"])
                for row in pairs.values():
                    self.assertEqual(
                        row["change_1_5"] + row["change_6_10"],
                        row["review"]["active_entries"] - row["reference"]["active_entries"],
                    )
