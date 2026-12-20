"""Synthetic tests of specific_witness. No historical data, weights or credentials."""

from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np


SCIPY = find_spec("scipy") is not None
TORCH = find_spec("torch") is not None
if SCIPY:
    from scipy.sparse import csr_matrix

    from aigis.phase15.witness import inventory, top14
    from aigis.phase15.witness.features import candidates, families
    from aigis.phase15.witness.history import Candidates, History, TARGETS, BASE
    from aigis.phase15.witness.policy import accept, nominate
    from aigis.phase15.witness.predict import finish
    from aigis.phase15.witness.retrieval import search


def inputs(n, seed=806):
    """Invented ranks and bits. These rows do not represent chemicals or real proteins."""
    rng = np.random.default_rng(seed)
    q = np.repeat(np.arange(n, dtype=np.int32), 39)
    t = np.tile(np.arange(39, dtype=np.int16), n)
    data = dict(
        q=q,
        t=t,
        source=np.ones(len(q), np.int16),
        broad=np.tile(np.arange(10), (n, 1)),
        general=np.tile(np.arange(2, 12), (n, 1)),
        fp=rng.integers(0, 256, (n, 5, 256), dtype=np.uint8),
        article=np.full(n, 0.7, np.float32),
    )
    for name in ("distB", "distP23", "distW", "distC"):
        data[name] = np.full(n, 0.55, np.float32)
    for name in BASE:
        data[name] = rng.normal(size=len(q)).astype(np.float32)
    data["leader"] = -t.astype(np.float32)
    data["prior"] = -t.astype(np.float32)
    return data


@unittest.skipUnless(SCIPY, "Phase XV needs scipy")
class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = 270
        split = (np.arange(n) >= n // 2).astype(np.int32)
        donors = Candidates.build(
            inputs(n), cohort=split, fold=np.arange(n), groups=np.arange(n)
        )
        rows = np.arange(n)
        shape = (n, TARGETS)
        pos = csr_matrix((np.ones(n), (rows, 41 + rows % 18)), shape=shape)
        # Conflicts are explicitly assigned to active before any vote is counted.
        neg = pos + csr_matrix((np.ones(n), (rows, rows % 4)), shape=shape)
        eligible = np.ones(TARGETS, bool)
        eligible[45] = False
        graph = csr_matrix((TARGETS, TARGETS), dtype=np.float32)
        cls.bank = History.build(
            donors,
            pos,
            neg,
            eligible,
            np.ones(TARGETS, np.float32),
            {"struct": graph, "function": graph},
        )
        raw = inputs(2, seed=102)
        raw["fp"][0, 0] = donors.fp[3, 0]
        cls.x = Candidates.build(
            raw, cohort=np.array([0, 1]), fold=[1, 160], groups=[2, 161]
        )
        cls.neighbors = search(cls.x, cls.bank)

    def test_exclusions_and_ties(self):
        self.assertEqual(self.bank.pos.multiply(self.bank.neg).nnz, 0)
        for group in self.neighbors:
            self.assertEqual(group.ids.shape, (2, 128))
            self.assertFalse(np.isin(group.ids[0], [1, 2, 3]).any())
            self.assertFalse(np.isin(group.ids[1], [160, 161]).any())
            self.assertTrue(np.all(self.bank.bank[group.ids] == self.x.bank[:, None]))
            self.assertTrue(np.all(np.diff(group.value, axis=1) <= 1.0e-6))
        donor = self.bank
        identical = inputs(2, 102)
        identical["fp"][0, 0] = donor.fp[3, 0]
        item = Candidates.build(
            identical, cohort=np.array([0, 1]), fold=[1, 160], groups=[2, 161]
        )
        for expected, actual in zip(
            self.neighbors, search(item.take([0]), donor), strict=True
        ):
            np.testing.assert_array_equal(actual.ids, expected.ids[:1])

    def test_membership_and_conditional_features(self):
        panel = families(candidates(self.x, self.bank, self.neighbors), self.bank)
        np.testing.assert_array_equal(panel.ids[:, :32], np.tile(np.arange(32), (2, 1)))
        self.assertEqual(panel.ids.shape, (2, 46))
        self.assertTrue(np.all((panel.ids[:, 32:] >= 41) & (panel.ids[:, 32:] != 45)))
        self.assertTrue(np.all(panel.fields["count_pos"][:, 32:] > 0))
        self.assertTrue(np.all(panel.fields["distant_neg"][:, :4] > 0))
        self.assertEqual(len(panel.base_names), 80)
        self.assertEqual(len(panel.fields), 147)
        self.assertTrue(np.isfinite(panel.matrix(panel.fields)).all())

    def test_admission_and_dose_do_not_change_excluded_targets(self):
        panel = candidates(self.x, self.bank, self.neighbors)
        a = np.tile(-np.arange(46, dtype=np.float32), (2, 1))
        r = -a
        selected, scores = nominate(panel.ids, a, r)
        np.testing.assert_array_equal(selected[0], np.arange(9, -1, -1))
        result = selected, scores, a, r, np.ones_like(a)

        def mock_dose(root, packed, targets, front, *, cohort, variant, beta):
            self.assertEqual((variant, beta), ("count", 5.0))
            return targets[:, ::-1]

        out = finish(None, self.x, "23", panel, result, mock_dose)
        np.testing.assert_array_equal(out.targets, selected[:, ::-1])
        np.testing.assert_array_equal(out.scores, scores[:, ::-1])
        bypass = finish(None, self.x, "public_dev", panel, result, mock_dose)
        np.testing.assert_array_equal(bypass.targets, selected)

    def test_compatible_worker_selects_real_mass_order(self):
        sent = []

        def worker(mass):
            sent.append(mass.shape)
            return top14(mass)

        original = candidates(self.x, self.bank, self.neighbors)
        delegated = candidates(self.x, self.bank, self.neighbors, supply=worker)
        np.testing.assert_array_equal(original.ids, delegated.ids)
        self.assertEqual(sent, [(2, TARGETS)])
        with self.assertRaises(ValueError):
            candidates(
                self.x, self.bank, self.neighbors, supply=lambda m: top14(m)[:, ::-1]
            )

    def test_gate_tracks_source_and_witness(self):
        panel = candidates(self.x, self.bank, self.neighbors)
        labels = [{"reference.entry": 1.0}, {"reference.rank": 1.0}]
        terms = {
            "reference.entry": panel.fields["prior"][panel.valid] + 1.0,
            "reference.rank": panel.fields["initial"][panel.valid] + 1.0,
        }
        a, r, h = accept(self.x, panel, terms, labels)
        np.testing.assert_allclose(
            a - panel.fields["prior"], np.maximum(0.56, h), atol=4.0e-6
        )
        np.testing.assert_allclose(r - panel.fields["initial"], h, atol=4.0e-6)
        self.assertTrue(np.all(h[:, 0] > h[:, 20]))
        with self.assertRaises(KeyError):
            accept(self.x, panel, {}, labels)

    @unittest.skipUnless(TORCH, "Reader tensors require torch")
    def test_donor_mask_and_observations(self):
        from aigis.phase15.witness.messages import MessageBank

        cache = MessageBank(self.bank, "cpu", donors=self.neighbors[0].ids)
        panel = candidates(self.x, self.bank, self.neighbors)
        e = cache.messages(self.x, panel).numpy()
        self.assertEqual(e.shape, (2, 46, 12, 32))
        self.assertTrue((e[:, 15] == 0).all())
        self.assertTrue((e[:, 0, :, 1] == 1).all())
        self.assertTrue((e[:, 32:, 0, 0] == 1).all())

    def test_contract_and_runtime(self):
        raw = inputs(1)
        raw["t"][1] = 0
        with self.assertRaises(ValueError):
            Candidates.build(raw, cohort="23")
        with self.assertRaises(ValueError):
            Candidates.build(inputs(1), cohort="automatic")
        with self.assertRaises(ValueError):
            Candidates.build(dict(inputs(1), article=np.array([1.01])), cohort="23")
        root = Path("arbitrary-root")
        files = list(inventory(root))
        self.assertEqual(len(files), len(set(files)))
        self.assertEqual(len(files), 19)
        self.assertEqual(len(list(inventory(root, cohort="public_dev"))), 15)
        self.assertTrue(all(p.is_relative_to(root) for p in files))


if __name__ == "__main__":
    unittest.main()
