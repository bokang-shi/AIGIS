"""Generated-data checks for dose cycles."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import os

import numpy as np

from aigis.phase17.ligands.assay.cycle_moments import MomentBank
from aigis.phase17.ligands.assay.dose_cycles import COLUMNS, orthogonal, response_bank


class Cycle(unittest.TestCase):
    def test_missing_and_blocked(self):
        rng = np.random.default_rng(117)
        r, t = np.nonzero(rng.random((21, 9)) < 0.47)
        r = np.r_[r, [31, 31, 36, 37, 40]]
        t = np.r_[t, [1, 30, 33, 33, 42]]
        y = rng.normal(size=len(r))
        e, mask = orthogonal(r, t, y)
        self.assertFalse(mask[-5:].any())
        design = np.column_stack((np.eye(41)[r], np.eye(43)[t]))
        expected = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        np.testing.assert_allclose(e, expected, atol=1.0e-8)
        np.testing.assert_allclose(
            orthogonal(r, t, y + 3.0 * r - 2.0 * t)[0], e, atol=1.0e-8
        )

    def test_shifted_panels(self):
        r = np.tile(np.array([0, 0, 1, 1]), 2)
        t = np.tile(np.array([0, 1, 0, 1]), 2)
        group = np.repeat(np.array([5, 8]), 4)
        y = np.array([1.0, -1.0, -1.0, 1.0, 0.3, 0.3, 0.2, 0.2])
        values = response_bank(group, r, t, y, np.sign(y))
        np.testing.assert_allclose(
            values[:, COLUMNS.index("interaction")],
            [1, -1, -1, 1, 0, 0, 0, 0],
            atol=1.0e-8,
        )
        with self.assertRaises(ValueError):
            orthogonal(r, t, y)

    @unittest.skipUnless(os.environ.get("CYCLE_NATIVE"), "Native retrieval unavailable")
    def test_kernel_and_exclusion(self):
        f = np.zeros((4, 5, 256), "u1")
        f[0, :, 0] = 7
        f[1, :, 0] = 1
        f[2, :, 0] = 128
        owner = np.array([0, 1, 2, 0])
        group = np.array([0, 1, 1, 2])
        target = np.array([0, 0, 0, 1])
        z = np.array([[1.0, -1.0], [1.0, 3.0], [1.0, 2.0], [1.0, 7.0]])
        model = MomentBank(os.environ["CYCLE_NATIVE"], f, owner, group, target, z, 2)
        q = np.array([1, 0, 0, 0, 3])
        t = np.array([0, 1, 0, 1, 0])
        b = np.zeros((4, 3), bool)
        b[1, 0] = True
        both = model(f, q, t, exclude=b, threads=1)
        manual = np.array(
            [[1, 3], [1, 7], [1 + 0.5**8, -1 + 3 * 0.5**8], [1, 7], [0, 0]]
        )
        np.testing.assert_allclose(both[:, 0], manual)
        self.assertAlmostEqual(both[2, 1, 0], 1 + 0.5**24, places=6)
        with self.assertRaises(ValueError):
            model(f, q, t, exclude=b[:, 1:])
