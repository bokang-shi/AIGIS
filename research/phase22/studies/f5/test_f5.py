"""Small synthetic checks. No private bindings or reviewed labels are required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

import f5
import f5_channel
import f5_project
import f5_witness as witness
from f5_data import MATERIALS
from f5_models import SUPPORT, WITNESS, columns, conditional
from f5_review import allocation, fixed_calls, influence, rank


class TestPolicies(unittest.TestCase):
    def test_mcc_includes_boundary_ties(self):
        y = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        p = np.array([0.8, 0.6, 0.6, 0.4, 0.4, 0.1])
        cut = f5.threshold(y, p)
        candidates = np.unique(p)[::-1]
        brute = np.argmax([matthews_corrcoef(y, p >= c) for c in candidates])
        self.assertEqual(cut, candidates[brute])
        self.assertEqual(f5.threshold(y, np.ones_like(y)), 1.0)

    def test_equal_work_tie(self):
        y = np.array([1.0, 1.0, 0.0, 0.0, 1.0])
        s = np.array([4.0, 3.0, 3.0, 3.0, 2.0])
        p = fixed_calls(s, 2)
        np.testing.assert_allclose(p, [1.0, 1 / 3, 1 / 3, 1 / 3, 0.0])
        expected = allocation(rank(s), np.ones((1, 5)), y, np.array([0.4]))[0, 0]
        np.testing.assert_allclose(expected, [2 / 3, 4 / 9, 4 / 3])
        # Resampling must re-rank instead of counting the old fixed calls.
        w = np.array([[0, 2, 1, 1, 1]])
        z = allocation(rank(s), w, y, np.array([0.4]))[0, 0]
        np.testing.assert_allclose(z, [0.5, 1 / 3, 1.0])

    def test_tied_influence_matches_finite_difference(self):
        y = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
        x = np.array([0.8, 0.4, 0.4, 0.1, 0.1, 0.1])
        derivative = influence(y, x[:, None])[:, 0, :]
        for j in range(len(y)):
            for k, measure in enumerate((roc_auc_score, average_precision_score)):
                vals = []
                for sign in (-1.0, 1.0):
                    w = np.ones(len(y))
                    w[j] += sign * 1.0e-5
                    vals.append(measure(y, x, sample_weight=w))
                self.assertAlmostEqual(derivative[j, k], (vals[1] - vals[0]) / 2.0e-5, places=8)

    def test_seal_rejects_before_bindings(self):
        with TemporaryDirectory() as directory:
            f = Path(directory)
            (f / 'seal.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'recorded SHA-256'):
                f5.restore(f, '0' * 64)

    def test_exact_rejects_missing_score(self):
        with self.assertRaisesRegex(ValueError, 'score array drift'):
            f5.check_exact({'policy': {'score_array_sha256': {}}})

    def test_pairwise_gradient(self):
        d = np.array([0, 0, 1, 1])
        t = np.array([0, 1, 0, 1])
        y = np.array([1.0, 0.0, 0.0, 1.0])
        scores = np.array([0.7, 0.1, -0.1, -0.4])
        g, h = conditional(d, t, y)(scores, None)

        def loss(s):
            logistic = np.logaddexp(s, 0.0).sum() - s @ y
            # Four equally weighted pairs with sum of weights n/2 and coefficient 0.8.
            pairs = sum(np.logaddexp(0.0, s[j] - s[i]) for i in (0, 3) for j in (1, 2))
            return logistic + 0.4 * pairs

        for i in range(4):
            eps = np.eye(4)[i] * 1.0e-4
            a, b = loss(scores - eps), loss(scores + eps)
            self.assertAlmostEqual(g[i], (b - a) / (2.0e-4), places=7)
            self.assertAlmostEqual(h[i], (a + b - 2 * loss(scores)) / 1.0e-8, places=5)


class TestExclusions(unittest.TestCase):
    def setUp(self):
        # Two rows per molecule, one reported and one sampled on another protein.
        # The final two queries have the same molecule but distinct unseen proteins.
        ids = np.arange(100)
        self.d = np.r_[ids, ids, 0, 0]
        self.t = np.r_[ids % 4, (ids + 1) % 4, 4, 5]
        self.y = np.r_[np.ones(100), np.zeros(100)].astype('f')
        self.C = (0.6 * np.eye(100) + 0.4).astype('f')
        self.H = (0.8 * np.eye(6) + 0.2).astype('f')
        self.P = dict.fromkeys(
            ('sw', 'domain', 'lang', 'bert', 'seq', 'local', 'tetra', 'blend', 'residue', 'context'), self.H
        )
        self.args = self.d, self.t, self.d, self.y

    def test_support_and_frequency_control(self):
        with TemporaryDirectory() as directory, patch.object(witness, 'SIZES', (6, 100)):
            seq = Path(directory) / 'synthetic.npz'
            np.savez(seq, seq=np.array(['p' + str(i) for i in range(6)]))
            with patch.object(witness, 'check', return_value=seq):
                rotation, present, report = witness.matching(self.d, self.t, self.y)
            self.assertEqual(report['changed'], report['total'])
            for q in range(6):
                known = present[present != q]
                np.testing.assert_array_equal(np.sort(rotation[q, known]), known)
                self.assertEqual(rotation[q, q], q)
            records, counts = witness.support(self.d, self.t, self.y)
            self.assertEqual(counts[0][0, 0], 0)
            self.assertEqual(counts[1][0, 0], 1)
            checks = [0, 100, 200, 201]
            banks = [
                witness.neighbours(self.C, self.d, self.t, h, c, checks) for h, c in zip(records, counts, strict=True)
            ]
            for (ligands, _), count in zip(banks, counts, strict=True):
                self.assertTrue((count[self.t[:, None], ligands] > 0).all())
                self.assertTrue((ligands != self.d[:, None]).all())
                self.assertTrue(all(len(np.unique(row)) == 64 for row in ligands))
            views = [banks] * 5
            chemical = witness.chemistry(views, counts, *self.args)
            self.assertEqual(len(chemical), 74)
            self.assertTrue(all(v[-1] == v[-2] for v in chemical.values()))
            panel = self.H.copy()
            np.fill_diagonal(panel, -1.0)
            descriptors, counter = witness.measurement(
                self.d, self.t, self.y, views, counts, records, panel, present, checks
            )
            self.assertEqual(counter, 4 * 2 * 5 * 4)
            names = list(chemical) + [
                f'{mode}_{source}_{key}'
                for mode in witness.REGIMES
                for source in witness.CHANNELS
                for key in descriptors
            ]
            self.check_fields(names, WITNESS, 'witness/witness_r5.npz')

    def check_fields(self, names, variants, cache):
        from f5_data import array_digest

        self.assertEqual(array_digest(np.array(names)), MATERIALS['optional']['cache'][cache]['names_sha256'])
        for arm in variants:
            self.assertEqual(len(columns(arm, names)), MATERIALS['original_fits'][arm + '_14711']['width'])

    def test_transport_and_channels(self):
        W, _ = f5_project.delete_one(self.H, np.arange(4), 0.2)
        self.assertFalse(np.any(W[:4].diagonal()))
        banks = []
        for mod, label in ((f5_project, 'project'), (f5_channel, 'channel')):
            with patch.multiple(
                mod, TR=200, packet=lambda: self.args, mats=lambda: (self.C, self.P), log=lambda *a: None
            ):
                x, names = mod.construct()
            self.assertTrue(np.isfinite(x).all())
            self.check_fields(names, (), f'fields/{label}.npz')
            if label == 'channel':
                # An own-protein positive must be removed. Its sampled counterpart remains.
                self.assertEqual(x[0, names.tolist().index('direct_pos')], 0.0)
                self.assertEqual(x[0, names.tolist().index('direct_neg')], 1.0)
            banks.extend(names.tolist())
        for arm in SUPPORT:
            self.assertEqual(len(columns(arm, banks)), MATERIALS['original_fits'][arm + '_14711']['width'])


if __name__ == '__main__':
    unittest.main()
