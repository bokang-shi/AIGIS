"""Data-free checks for the direct molecular response components."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ("numpy", "scipy")):
    raise unittest.SkipTest("NumPy and SciPy are required for response tests.")
import os

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.ligands.assay.blocked_dose import BlockedDoses, blocked_sources
from aigis.phase17.ligands.assay.comparison import ProfileScore, evaluate, panels
from aigis.phase17.ligands.assay.dose_law import (
    DoseLaw,
    donor_tags,
    dose_features,
    terms,
)
from aigis.phase17.ligands.assay.dose_profile import DoseProfile, collapse
from aigis.phase17.ligands.assay.dose_ranking import reordered, tournament
from aigis.phase17.ligands.assay.opposed import (
    balanced,
    opposed,
    paired_fit,
    reversal_score,
)
from aigis.phase17.ligands.assay.paired_response import learn, weights
from aigis.phase17.ligands.assay.whole_dose import SELECT, AllDoses, rescue


def toy():
    data = np.array(
        [
            [1, 1, 0, 0, 3, 0, -0.2],
            [1, 1, 0, 0, 3, 0, 0.0],
            [1, 1, 0, 0, 6, 0, 4.0],
            [1, 2, 0, 0, 3, 0, 4.2],
            [2, 4, 0, 2, 3, 0, 1.0],
            [2, 4, 0, 2, 6, 0, 3.0],
            [4, 7, 0, 1, 3, 0, 1.3],
            [4, 7, 0, 1, 4, 2, 3.0],
            [4, 7, 0, 1, 6, 3, 4.0],
        ]
    )
    fields = ("donor", "doc", "kind", "endpoint", "target", "bound", "activity")
    return {k: x.astype("i4" if k != "activity" else "d") for k, x in zip(fields, data.T)}


def native_reference(reference, query, input_masks, targets, sources, rows, ids):
    x = np.zeros((len(rows), 6, input_masks.shape[1], 3))
    q = np.unpackbits(query, axis=2)
    r = np.unpackbits(reference, axis=2)
    for j, (i, t) in enumerate(zip(rows, ids)):
        for e in np.nonzero(targets == t)[0]:
            y = r[sources[e]]
            z = q[i]
            denom = (y.sum(1) + z.sum(1)).clip(1)
            s = 2.0 * (y & z).sum(1) / denom
            h = np.r_[s, s.mean()]
            for tag in np.nonzero(input_masks[e])[0]:
                x[j, :, tag, 0] = np.maximum(x[j, :, tag, 0], h)
                x[j, :, tag, 1] += h**8
                x[j, :, tag, 2] += h**24
    return x


class TestAssay(unittest.TestCase):
    def test_censor_and_windows(self):
        _cells, c = collapse(toy())
        self.assertEqual(len(c), 8)
        self.assertEqual(list(c[0, :5]), [1, 0, 1, 1, 0])
        self.assertEqual(list(c[1, :5]), [1, 1, 1, 0, 1])
        self.assertEqual(list(c[3, :5]), [1, 1, 1, 1, 0])
        self.assertEqual(list(c[5, :5]), [1, 0, 0, 1, 0])
        self.assertEqual(list(c[6, :5]), [1, 0, 0, 1, 0])
        self.assertEqual(list(c[7, :5]), [1, 0, 0, 0, 1])
        self.assertEqual(list(c[7, 13:]), [0, 1])
        t, d, a = donor_tags(toy(), np.array([1, 2, 4]))
        first = (t == 3) & (d == 0)
        self.assertTrue(np.all(a[first, 1:11] == 0))
        np.testing.assert_array_equal(a[first, 11:], [[1, 0]])

    def test_no_unmeasured_vote(self):
        z = DoseProfile(toy(), 6, 8)
        r = z.project(
            np.array([[1, 2, 4]]), np.ones((1, 3)), np.array([0, 0]), np.array([1, 4])
        )
        self.assertEqual(r["local_signed"][0], 0.0)
        self.assertGreater(r["local_signed"][1], 0.0)
        with self.assertRaises(ValueError):
            z.project(
                np.array([[1, 1, 4]]), np.ones((1, 3)), np.array([0, 0]), np.array([1, 4])
            )

    def test_balance(self):
        w = weights(np.array([7, 7, 7, 8]), np.array([1, 1, 2, 3]))
        np.testing.assert_allclose(w, [0.125, 0.125, 0.25, 0.50])
        np.testing.assert_allclose(balanced(np.array([2, 2, 3, 3])), 0.25)
        with self.assertRaises(ValueError):
            weights(np.array([1, 2]), np.array([3, 3]))

    def test_opposed(self):
        pair = {
            "left": np.array([0, 2, 4]),
            "right": np.array([1, 3, 5]),
            "query": np.arange(3),
            "endpoint": np.zeros(3, int),
            "doc": np.array([7, 7, 8]),
        }
        t = np.array([0, 1, 1, 0, 1, 0])
        g = opposed(t, pair)
        self.assertEqual(g.shape, (3, 2))
        self.assertEqual(opposed(t, pair, same_study=True).shape, (3, 1))
        score = np.array([1.0, 0.0, 0.0, 0.5, 0.5, 0.0])
        a = reversal_score(pair, g, score)
        self.assertAlmostEqual(a["direction"], 0.75)
        self.assertAlmostEqual(a["switch"], 1.0)
        self.assertAlmostEqual(a["joint"], 0.50)
        self.assertAlmostEqual(reversal_score(pair, g, score + 10 * t)["switch"], 1.0)
        x = np.column_stack([score] * 6)
        orig = learn(
            x, pair["left"], pair["right"], weights(pair["doc"], pair["query"]), ridge=0.015
        )
        np.testing.assert_allclose(paired_fit(x, t, {"role": pair}), orig, rtol=1.0e-7)
        y = paired_fit(x, t, {"role": pair}, coef=0.5, representation="shared")
        self.assertGreater(y.sum(), 0.0)

    @unittest.skipUnless(
        os.environ.get("LIGAND_DOSE_LIBRARY"),
        "set LIGAND_DOSE_LIBRARY to the built shared library",
    )
    def test_compiled(self):
        rng = np.random.default_rng(14)
        r = rng.integers(0, 256, (3, 5, 256), dtype="u1")
        q = rng.integers(0, 256, (2, 5, 256), dtype="u1")
        donors = np.array([1, 2, 4])
        query = np.array([0, 0, 1, 1])
        targets = np.array([3, 6, 1, 3])
        cells, c = collapse(toy())
        masks = c[:, SELECT]
        # Merge repeated support when computing the categorical reference by hand.
        masks[0] = np.maximum(masks[0], masks[2])
        masks[2] = 0
        for cls in (AllDoses, DoseLaw):
            model = cls(os.environ["LIGAND_DOSE_LIBRARY"], toy(), 8, r, donors)
            h = model(q, query, targets)
            if cls is AllDoses:
                labels = (cells["target"], np.searchsorted(donors, cells["donor"]), masks)
                bank = rescue(h)
            else:
                labels = donor_tags(toy(), donors)
                bank = dose_features(h, model.totals, targets)
                zero = terms(h, model.totals, targets)["increment"][2]
                np.testing.assert_allclose(zero, 0.0, atol=1.0e-12)
            self.assertTrue(all(np.isfinite(v).all() for v in bank.values()))
            expected = native_reference(r, q, labels[2], labels[0], labels[1], query, targets)
            np.testing.assert_allclose(h, expected, rtol=1.0e-6, atol=1.0e-10)
            with self.assertRaises(ValueError):
                model(q, query, targets + 99)


class TestMasks(unittest.TestCase):
    def test_overlap(self):
        common = blocked_sources(
            csr_matrix([[1, 0, 1], [0, 1, 0]]), csr_matrix([[1, 0, 0], [0, 1, 1], [0, 0, 1]])
        )
        np.testing.assert_array_equal(common.toarray(), [[1, 1, 1], [0, 1, 0]])

    def test_response_balance(self):
        p = np.array([[2.0, 1.0, 7.0], [-8.0, 0.4, 3.0]])
        m = np.array([[1.0, 1.0, 0.0], [0.5, 0.1, 0.2]])
        v = tournament(p, m)
        np.testing.assert_allclose(v.sum(1), 0.0, atol=1e-12)
        self.assertEqual(v[0, 2], 0.0)
        self.assertGreater(v[0, 0], 0.0)
        np.testing.assert_allclose(v, tournament(p + 13, m))
        z = reordered(np.array([[5, 7, 9], [2, 4, 6]]), np.zeros_like(p), v, 1.0)
        np.testing.assert_array_equal(z, [[5, 9, 7], [6, 4, 2]])

    @unittest.skipUnless(
        os.environ.get("LIGAND_DOSE_LIBRARY"), "set LIGAND_DOSE_LIBRARY to compiled library"
    )
    def test_source_deletion(self):
        lib = os.environ["LIGAND_DOSE_LIBRARY"]
        r = np.random.default_rng(45)
        inputs = r.integers(0, 256, (3, 5, 256), "u1")
        query = r.integers(0, 256, (10, 5, 256), "u1")
        ids = np.array([1, 2, 4])
        m = BlockedDoses(lib, toy(), 8, inputs, ids)
        row = r.integers(0, 10, 500)
        t = r.integers(0, 8, 500)
        blocked = r.integers(0, 2, (10, 3)) == 0
        blocked[0] = False
        blocked[1] = True
        result = m(query, row, t, exclude=csr_matrix(blocked), threads=2)
        for j in range(len(query)):
            q = row == j
            if np.all(blocked[j]):
                self.assertEqual(np.abs(result[q]).sum(), 0.0)
                continue
            ok = ~blocked[j]
            allowed = ids[ok]
            data = toy()
            use = np.isin(data["donor"], allowed)
            model = BlockedDoses(
                lib, {k: v[use] for k, v in data.items()}, 8, inputs[ok], allowed
            )
            np.testing.assert_array_equal(result[q], model(query, row[q], t[q]))
        with self.assertRaises(ValueError):
            m(query, row, t, exclude=csr_matrix(blocked.T))


class TestComparison(unittest.TestCase):
    def test_calibration(self):
        events = toy()
        keep = events["doc"] != 2
        filtered = {k: v[keep] for k, v in events.items()}
        q, t, roles = panels(filtered)
        self.assertEqual(len(roles["binary"]["left"]), 3)
        self.assertEqual(len(roles["tenfold"]["left"]), 2)
        profile = np.zeros((len(q), 6, 9, 3))
        profile[:, :, 5, 0] = (t == 3)[:, None]
        profile[:, :, 3, 1] = (t == 4)[:, None]
        fit = ProfileScore.fit(profile, roles)
        self.assertEqual(fit.coefficients.shape, (126,))
        result = evaluate(fit.predict(profile), roles)
        self.assertEqual(result, {"binary": 1.0, "tenfold": 1.0})
        tied = evaluate(np.zeros(len(q)), roles)
        self.assertEqual(tied, {"binary": 0.5, "tenfold": 0.5})
        with self.assertRaises(ValueError):
            panels(events)
        with self.assertRaises(ValueError):
            panels({k: v[::-1] for k, v in filtered.items()})

    @unittest.skipUnless(
        os.environ.get("LIGAND_DOSE_LIBRARY"), "set LIGAND_DOSE_LIBRARY to compiled library"
    )
    def test_molecule_only_inference(self):
        events = toy()
        keep = events["doc"] != 2
        calibration = {k: v[keep] for k, v in events.items()}
        q, t, roles = panels(calibration)
        rng = np.random.default_rng(361)
        reference = rng.integers(0, 256, (3, 5, 256), dtype="u1")
        probes = rng.integers(0, 256, (5, 5, 256), dtype="u1")
        masked = BlockedDoses(
            os.environ["LIGAND_DOSE_LIBRARY"], events, 8, reference, np.array([1, 2, 4])
        )
        profiles = masked(probes, q, t)
        model = ProfileScore.fit(profiles, roles)
        unseen = rng.integers(0, 256, (1, 5, 256), dtype="u1")
        vals = model.predict(masked(unseen, np.zeros(8, int), np.arange(8)))
        # A single target gets the same score without the rest of the candidate set.
        one = model.predict(masked(unseen, np.zeros(1, int), np.array([3])))
        self.assertAlmostEqual(one[0], vals[3])
        self.assertEqual(vals[7], 0.0)


if __name__ == "__main__":
    unittest.main()
