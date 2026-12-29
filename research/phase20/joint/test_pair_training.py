"""Small role and contact checks for pair_training20. No trained model required."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_training20 import Edges, matrix, specification


class PairCases(unittest.TestCase):
    def setUp(self):
        self.fold = np.repeat(np.arange(4, dtype='i4'), 14)
        self.groups = np.arange(len(self.fold))
        self.clear = np.ones_like(self.fold, dtype=bool)
        self.clear[0] = False
        self.observed = []

    def responses(self, q):
        self.observed.extend(q)
        # The first two IDs are independent channels. Weak reports count here.
        return np.stack((q % 2 == 0, q % 3 == 0), axis=1)

    def packet(self, role, tag):
        rows = np.flatnonzero(self.clear & (self.fold == role))
        i = np.repeat(np.arange(len(rows)), 12)
        j = (i + np.tile(np.arange(1, 13), len(rows))) % len(rows)
        return Edges(rows, np.arange(len(rows)), np.zeros(len(rows), 'i4'), i, j,
                     np.ones((len(i), 5), 'f2'), ())

    def run_cases(self, amend=lambda q: q):
        return matrix(self.fold, self.groups, self.clear, 3, self.responses,
                      lambda role, tag: amend(self.packet(role, tag)), geometry=True)

    def test_role_and_event(self):
        block = self.run_cases()
        self.assertEqual(set(self.observed), set(range(1, 42)))
        self.assertEqual(len(self.observed), 41)
        self.assertEqual(block.features.shape, (41 * 12 * 3, 5))
        np.testing.assert_array_equal(block.weights, np.ones_like(block.weights))
        pair = self.packet(1, 'whole')
        q = pair.rows
        y = self.responses(q)
        expected = (y[pair.left] & y[pair.right]).any(1)
        np.testing.assert_array_equal(block.shared[3*13*12:3*13*12+len(expected)], expected)
        self.assertEqual(specification(2, geometry=True)['seed'], 347023)
        self.assertEqual(specification(3)['seed'], 287656)

    def test_held_or_cross_role(self):
        with self.assertRaises(ValueError):
            self.run_cases(lambda z: replace(z, rows=z.rows[::-1]))
        with self.assertRaises(ValueError):
            self.run_cases(lambda z: replace(z, omitted=(3,)))
        self.groups[-1] = self.groups[2]
        with self.assertRaises(ValueError):
            self.run_cases()

    def test_contact_validation(self):
        with self.assertRaises(ValueError):
            self.run_cases(lambda z: replace(z, owner=np.zeros_like(z.owner)))
        with self.assertRaises(ValueError):
            self.run_cases(lambda z: replace(z, bucket=np.arange(len(z.rows))))
        with self.assertRaises(ValueError):
            self.run_cases(lambda z: replace(z, right=np.tile(z.right[0], len(z.right))))

    def test_singleton_rejected_for_training(self):
        self.clear[1:13] = False
        with self.assertRaises(ValueError):
            self.run_cases()


if __name__ == '__main__':
    unittest.main()
