"""Training-episode isolation and test-time batch invariance."""

import unittest

import numpy as np

from aigis.phase17.pairs.crossfit import (
    chemical_kernel,
    episodes,
    ligand_views,
    protein_views,
    receptor_kernel,
)


class EpisodeTests(unittest.TestCase):
    def test_disjoint(self):
        d, p = np.indices((9, 12)).reshape(2, -1)
        score = []
        for train, query in episodes(d, p):
            for axis in (d, p):
                self.assertEqual(np.intersect1d(axis[train], axis[query]).size, 0)
            score.extend(query)
        np.testing.assert_array_equal(np.sort(score), np.arange(len(d)))
        with self.assertRaises(ValueError):
            list(episodes(d, np.zeros_like(d)))

    def test_normalisation(self):
        rng = np.random.default_rng(49)
        features = [
            rng.normal(size=(14, *shape)).astype(np.float32)
            for shape in [(8,), (8,), (14,), (5,), (3,), (3, 12)]
        ]
        mixed = chemical_kernel(*features)
        for matrix, sub in zip(
            mixed, chemical_kernel(*[x[:9] for x in features], block=3), strict=True
        ):
            np.testing.assert_allclose(matrix[:9], sub, atol=2.0e-6)
        chem = ligand_views(*(features[:2] * 4)[:7])
        self.assertEqual(chem.shape, (14, 8, 4))

    def test_protein_views(self):
        example = np.arange(6).reshape(3, 2)
        kernel = receptor_kernel(example, example * 0.0)
        f = protein_views(example, kernel, example, np.full(3, 4), np.full(2, 4))
        np.testing.assert_array_equal(f[:, :, 1], 0)
        np.testing.assert_allclose(f[:, :, 2], example * 0.65)
        np.testing.assert_allclose(f[:, :, 3], np.clip(example / 4, 0, 1))
