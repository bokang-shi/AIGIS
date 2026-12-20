"""Self-contained tests of the molecular path, without any external records or weights."""

import importlib.util
import itertools
import unittest
from types import SimpleNamespace

import numpy as np

_HAS_SCIPY = importlib.util.find_spec("scipy") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(_HAS_SCIPY, "requires SciPy")
class TestMolecularCoordinates(unittest.TestCase):
    def test_dose_exact_small_permutation(self):
        from aigis.phase15.molecular.dose import solve

        i, j = np.triu_indices(10, 1)
        g = np.ones(45, "f") * 1e3
        g[j < 6] = np.random.default_rng(101).normal(size=15)

        def cost(indices):
            position = np.argsort(list(indices) + list(range(6, 10)))
            return g[position[i] > position[j]].sum()

        best = min(itertools.permutations(range(6)), key=cost)
        self.assertEqual(solve(g[None]).tolist(), [list(best) + list(range(6, 10))])
        self.assertEqual(solve(np.zeros((2, 45))).tolist(), [list(range(10))] * 2)

    def test_study_and_endpoint_isolation(self):
        from aigis.phase15.molecular.dose import _pairs, _weight

        panel = dict(
            lig=np.array([2, 2, 2, 2, 3, 3]),
            t=np.array([1, 3, 7, 1, 1, 2]),
            doc=np.array([10, 10, 11, 10, 10, 10]),
            e=np.array([1, 1, 1, 0, 1, 1]),
            px=np.array([6.0, 4.0, 5.0, 8.0, np.nan, 9.0]),
        )
        code, paper, lig, size, delta = _pairs(panel, 1)
        self.assertEqual(code.tolist(), [2640])
        self.assertEqual(
            (paper.item(), lig.item(), size.item(), delta.item()), (10, 2, 2, 2.0)
        )
        fp = np.random.default_rng(53).integers(0, 256, (4, 5, 256), np.uint8)
        np.testing.assert_array_equal(_weight(fp), np.unpackbits(fp, axis=2).sum(2))

    def test_lookup_preserves_query_order_and_fails_on_missing(self):
        from aigis.phase15.molecular.scores import _locations

        a = np.array([3, 3, 8])
        b = np.array([1, 5, 1])
        order = np.array([2, 0, 1])
        np.testing.assert_array_equal(_locations(a, b, a[order], b[order]), order)
        with self.assertRaises(KeyError):
            _locations(a, b, a, b + 1)

    def test_weak_only_counts_never_make_response_preferences(self):
        from aigis.phase15.molecular.scores import dense, wg

        t = np.array([2])
        counts = np.zeros((4, 3), np.int32)
        counts[1, 2] = 10
        x = np.zeros((1, 4, 3), "f")
        x[0, 1, 0] = 0.9
        a = dense(x, t, counts)
        b = wg(x[:, :2], counts[:2], t)
        self.assertEqual(a["ligand_d_vote"][0], 0.0)
        self.assertEqual(b["wideg_pref16"][0], 0.0)
        self.assertTrue(np.isfinite(list(a.values())).all())


@unittest.skipUnless(_HAS_SCIPY and _HAS_TORCH, "requires SciPy and PyTorch")
class TestMolecularNetworks(unittest.TestCase):
    def test_structure_and_feature_alignment(self):
        from aigis.phase15.molecular.encoders import (
            Features,
            atom_bond_inputs,
            structures,
        )

        fp, mols, s = structures(["O.CCO", "CCO"])
        self.assertEqual(s, ["CCO", "CCO"])
        self.assertEqual(fp.shape, (2, 5, 256))
        np.testing.assert_array_equal(fp[0], fp[1])
        atoms, bonds, edges, index = atom_bond_inputs(mols)
        self.assertEqual((len(atoms), len(bonds), edges.shape), (6, 4, (2, 8)))
        np.testing.assert_array_equal(np.bincount(index), [3, 3])
        with self.assertRaises(ValueError):
            Features(fp, np.zeros((1, 2048)), np.zeros((2, 768)), np.ones(2, bool))

    def test_grouped_loss_and_bit_order(self):
        import torch
        from aigis.phase15.molecular.direct_fit import ordinary_loss
        from aigis.phase15.molecular.engine import fingerprint_input
        from aigis.phase15.molecular.objectives import Task

        packed = torch.zeros(2, 5, 256, dtype=torch.uint8)
        packed[:, 0, 0] = 2
        x = fingerprint_input(packed)
        self.assertEqual(x.shape, (2, 10240))
        self.assertAlmostEqual(float(x[0, 1]), 32 / np.sqrt(5), places=5)
        self.assertEqual(float(x[0, 0]), 0.0)
        task = Task(np.array([[0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 2, 0]], "i4"))
        batch = next(task.batches(2, np.random.default_rng(3)))
        self.assertAlmostEqual(float(batch[4].sum()), 2.0)
        self.assertAlmostEqual(float(batch[5].sum()), 1.0)
        model = SimpleNamespace(
            head=torch.nn.Linear(2, 7 * 2637),
            task=lambda h, j: torch.zeros(len(h), 2637),
        )
        torch.nn.init.zeros_(model.head.bias)
        value = ordinary_loss(model, torch.zeros((2, 2)), 0, batch[1:])
        self.assertAlmostEqual(
            float(value.detach()), 1.05 * np.log(2637) + 1.8 * np.log(2), places=5
        )

    def test_weighted_reference_votes(self):
        import torch
        from aigis.phase15.molecular.evidence import _aggregate

        state = (torch.zeros(2), torch.ones(2), 2)
        obj = SimpleNamespace(as_tensor=torch.as_tensor, normalisation={"graph": state})
        records = np.array([[0, 0, 0], [0, 2, 0], [1, 0, 1]])
        ref = torch.eye(2)

        def stream(ids):
            for index in ids:
                yield np.array([index]), ref[index : index + 1]

        scores, count = _aggregate(
            obj, ref * 32.0, np.array([0, 1]), np.array([0, 0]), records, 2, stream
        )
        np.testing.assert_allclose(
            scores[0, 0], [1.0, -0.5 * np.log(2), -0.5 * np.log(2)], atol=1.0e-6
        )
        np.testing.assert_allclose(scores[1, 1], [1.0, 0.0, 0.0], atol=1.0e-6)
        np.testing.assert_array_equal(count[:, 0], [1, 1])


if __name__ == "__main__":
    unittest.main()
