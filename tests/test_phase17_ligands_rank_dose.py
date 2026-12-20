"""Generated-data checks for rank dose."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.rank_dose import decompose


class Doses(unittest.TestCase):
    def test_weighted_votes(self):
        target = np.array([0, 0, 0, 1, 1])
        donor = np.array([11, 11, 12, 11, 12])
        rank = np.array([0, 0, 10, 0, 10])
        y = np.array([1, 1, -1, -1, -1])
        query = np.zeros_like(target)

        def read(r, select=slice(None)):
            return decompose(
                query[select],
                r[select],
                target[select],
                donor[select],
                y[select],
                (2, 3),
            )

        out = read(rank)
        other = read(rank, slice(1, None))
        reverse = read(10 - rank)
        for k, val in out.items():
            np.testing.assert_allclose(val, other[k])
            self.assertEqual(float(abs(val[1]).max()), 0.0)
        np.testing.assert_allclose(
            out["signed"][0], [np.log(2.0) - np.log(1.5), -np.log(2.5), 0.0]
        )
        np.testing.assert_allclose(out["availability"], reverse["availability"])
        np.testing.assert_allclose(out["uniform"], reverse["uniform"])
        np.testing.assert_allclose(out["centred"], -reverse["centred"])
        np.testing.assert_allclose(out["change"], -reverse["change"])
        self.assertEqual(out["references"][0, 0], 2)
        with self.assertRaises(ValueError):
            read(np.arange(len(rank)))
        empty = read(rank, slice(0))
        self.assertFalse(np.any(empty["signed"]))
