"""Small synthetic regression cases and public aggregate checks. No private data."""
import csv
import json
import os
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

with patch.dict(os.environ, XX=".", SCR="."):
    import base20
    import coldmetric
    import contrast_panels20
    import regime20
    import shape20
    import dependence20
    import cluster19
    import preference_set20 as pairs
    from series20 import calibrate

ROOT = Path(__file__).resolve().parent / "evidence"


class TestGeometry(TestCase):
    def test_average_over_only_the_historical_side(self):
        rng = np.random.default_rng(2047)
        a = rng.normal(size=(9, 7))
        b = rng.normal(size=(4, 7))
        b[1] = 0.
        beta = rng.normal(size=(21, 3))
        mu = rng.normal(size=(21,))
        grid = shape20.design(np.repeat(a, len(b), axis=0), np.tile(b, (len(a), 1)))
        reference = ((grid - mu) @ beta).reshape(len(a), len(b), -1)
        for axis in (0, 1):
            got = dependence20.project(a, b, beta, mu, axis == 0)
            np.testing.assert_allclose(got, reference.mean(axis), rtol=1.e-9, atol=1.e-9)

    def test_historical_scaling_and_missing_view(self):
        x = np.random.default_rng(513).normal(size=(80, 11))
        keep = np.arange(70)
        present = np.ones(len(x), bool)
        present[[5, 75]] = False
        a = shape20.features(x, keep, present)
        x[73:] *= 100.
        x[5] = 40.
        b = shape20.features(x, keep, present)
        np.testing.assert_array_equal(a[:73], b[:73])
        np.testing.assert_array_equal(a[~present], np.zeros((2, 11)))

    def test_receptor_shift_leaves_ligand_preference_fixed(self):
        with (ROOT / "estimates.tsv").open() as handle:
            rows = {r["method"]: r for r in csv.DictReader(handle, delimiter="\t")
                    if r["study"] == "repeat_profiles_a"}
        for name in ("replicated", "no_t5", "concordant", "double_reduction"):
            self.assertEqual(rows[name]["role"], "primary" if name == "replicated" else "exploratory")
            self.assertAlmostEqual(float(rows[name]["within_protein"]),
                                   float(rows["wide"]["within_protein"]), places=8)


class TestPanelControls(TestCase):
    def test_historical_groups_only(self):
        z = dict(drug=np.array([1, 2, 2, 3, 3, 3, 3, 7]),
                 dc=np.array([0, 1, 1, 2, 2, 2, 2, 8]),
                 t=np.array([0, 2, 3, 7, 8, 9, 10, 1]),
                 tc=np.array([0, 2, 2, 7, 7, 8, 8, 0]))
        fit = np.arange(7)
        groups = regime20.strata(z, fit, 1)
        np.testing.assert_array_equal(groups["breadth"], [0, 1, 1, 2, 2, 2, 2])
        np.testing.assert_array_equal(groups["scope"], [0, 1, 1, 2, 2, 2, 2])
        for array in z.values():
            array[7] = array[0]
        for name, again in regime20.strata(z, fit, 1).items():
            np.testing.assert_array_equal(again, groups[name])

    def test_matched_number_of_draws(self):
        score = {}
        for k in range(6):
            for m in regime20.GAMMA:
                for suffix in ("", "_swap", "_add", "_mixed", "_chem"):
                    score[f"{k}_{m}{suffix}"] = np.array([k, k + 1.])
                if k < 3:
                    score[f"{k}_{m}_shuf"] = score[f"{k}_{m}"]
        result = contrast_panels20.build(score)
        np.testing.assert_allclose(result["three_real"], [.5, 1.0])
        np.testing.assert_allclose(result["six_real"], [1.25, 1.75])
        for name in ("difference_receptor", "difference_stratum", "difference_interaction"):
            np.testing.assert_array_equal(result[name], np.zeros(2))


class TestSplit(TestCase):
    def test_exclude_both_partitions(self):
        row, col = np.indices((4, 4)).reshape(2, -1)
        z = dict(drug=row, t=col, dc=row, tc=col)
        for cell in range(16):
            train, test = base20.cut(4 * row + col, cell)
            self.assertEqual(len(train), 9)
            np.testing.assert_array_equal(test, [cell])
            base20.disjoint(z, train, test)
            with self.assertRaises(AssertionError):
                base20.disjoint(z, np.setdiff1d(np.arange(16), test), test)

    def test_no_receiving_labels_in_memory(self):
        rng = np.random.default_rng(9274)
        features = {k: rng.normal(size=(144, 144)).astype("f")
                    for k in pairs.DCH + pairs.PCH}
        ids = np.arange(96)
        held = np.arange(96, 130)
        drugs = np.r_[ids, ids, held]
        proteins = np.r_[ids, np.roll(ids, -3), held]
        z = dict(drug=drugs, t=proteins, dc=drugs, tc=proteins,
                 y=np.r_[np.ones(96), np.zeros(96 + len(held))])
        train, test = np.arange(192), np.arange(192, 226)
        values, _ = pairs.local(features, z, train, test, 45774)
        z["y"][test] = 1
        repeated, _ = pairs.local(features, z, train, test, 45774)
        self.assertIn("aligned", values)
        self.assertIn("reassigned", values)
        for name, pair in values.items():
            for x, y in zip(pair, repeated[name], strict=True):
                self.assertEqual(len(x), len(held))
                self.assertTrue(np.isfinite(x).all())
                np.testing.assert_array_equal(x, y)


class TestMetrics(TestCase):
    def test_ties(self):
        y = np.array([0, 1, 1, 0])
        x = np.column_stack([y, np.ones(4), 1 - y]).astype(float)
        auc, ap = coldmetric.curves(y, x)
        np.testing.assert_allclose(auc, [1, .5, 0])
        np.testing.assert_allclose(ap, [1, .5, .5])
        np.testing.assert_allclose(cluster19.influence(y, x).sum(0), 0, atol=1e-9)

    def test_macro_and_micro(self):
        y = np.array([1, 0, 1, 0, 0, 0])
        x = np.array([3, 1, 0, 1, 1, 1], float)[:, None]
        ids = np.array([0, 0, 1, 1, 1, 1])
        np.testing.assert_allclose(coldmetric.axis_pairs(y, x, ids).ravel(), [.5, .25])
        shifted = x + np.where(ids == 1, 10., 0.)[:, None]
        np.testing.assert_array_equal(coldmetric.axis_pairs(y, x, ids),
                                      coldmetric.axis_pairs(y, shifted, ids))

    def test_weighted_solve(self):
        w = np.array([[9., 8.], [6., 10.], [4., 12.]])
        b = np.array([[7., 3.], [2., 3.], [1., 6.]])
        coef, loc, gap = calibrate(np.eye(3), w, b)
        self.assertLess(gap, 1.e-4)
        residual = 3 * coef + w / (1 + np.exp(-(coef + loc))) - b
        np.testing.assert_allclose(residual, 0, atol=1.e-4)


class TestEvidence(TestCase):
    def test_aggregates(self):
        with (ROOT / "estimates.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        values = {(x["study"], x["cohort"], x["method"]): x for x in rows}
        self.assertEqual(len(rows), len(values))
        anchors = {"bindingdb": (14928, .693958), "biosnap": (9766, .840591)}
        receipts = json.loads((ROOT / "receipts.json").read_text())
        for key, entries in receipts.items():
            study, _, dataset = key.split("/")
            value = values[study, dataset, "midpoint"]
            n, point = anchors[dataset]
            self.assertEqual(int(value["n"]), n)
            self.assertAlmostEqual(float(value["auroc"]), point, places=6)
            for k in ("receipt", "parent", "forecasts", "paired", "summary"):
                self.assertRegex(entries[k], r"^[0-9a-f]{64}$")
        comparisons = []
        for path in ("paired.tsv", "paired_extensions.tsv"):
            with (ROOT / path).open() as handle:
                parsed = list(csv.DictReader(handle, delimiter="\t"))
                self.assertTrue(parsed)
                comparisons.extend(parsed)
        for r in comparisons:
            left = values[r["study"], r["cohort"], r["method"]]
            ref = values.get((r["study"], r["cohort"], r["reference"]))
            if ref is None:
                ref = values["compromise_a", r["cohort"], r["reference"]]
            metric = r["metric"]
            diff = float(left[metric]) - float(ref[metric])
            self.assertAlmostEqual(diff, float(r["delta"]), places=8)
            self.assertLessEqual(float(r["low"]), diff + 1.e-8)
            self.assertGreaterEqual(float(r["high"]), diff - 1.e-8)


if __name__ == "__main__":
    main()
