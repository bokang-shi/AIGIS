"""Generated-data checks for conditional null."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import itertools
import os
from types import SimpleNamespace

import numpy as np

from aigis.phase17.ligands.assay.conditional_null import ConditionalNull, centered
from aigis.phase17.ligands.assay.whole_dose import CATEGORIES, POPCOUNT


class Null(unittest.TestCase):
    def test_constants(self):
        mu = np.ones((3, 6, len(CATEGORIES), 3))
        z, x = centered(mu + 1.0e-8, mu, mu * 0.0)
        np.testing.assert_array_equal(z, 0.0)
        np.testing.assert_array_equal(x, 0.0)
        with self.assertRaises(ValueError):
            centered(mu, mu, -mu)

    @unittest.skipUnless(
        os.environ.get("RESPONSE_NULL_NATIVE"), "Native moments unavailable"
    )
    def test_sampling_every_label_set(self):
        n = 6
        ref = np.zeros((n, 5, 256), "u1")
        ref[:, :, 0] = np.array([1, 3, 31, 66, 255, 128])[:, None]
        ref[:, 2, 0] = np.roll(ref[:, 2, 0], 1)
        data = SimpleNamespace(
            reference=ref,
            length=POPCOUNT[ref].sum(2, dtype="u2"),
            offset=np.array([0, 6, 6], "i4"),
            donors=np.arange(n, dtype="u4"),
            n_targets=2,
            tags=np.array([3, 3, 3, 1, 1, 1], "u2"),
        )
        z = ConditionalNull(os.environ["RESPONSE_NULL_NATIVE"], data)
        q = np.array([1, 0, 2])
        t = np.array([0, 1, 0])
        mask = np.zeros((n, n), bool)
        mask[1, 1] = True
        mask[2, :] = True
        mu, var, count = z(ref, q, t, exclude=mask)
        self.assertEqual(count[0, 1], 2)
        self.assertEqual(count[0, 0], 5)
        np.testing.assert_array_equal(mu[1:], 0.0)
        order = [0, 2, 3, 4, 5]
        S = (
            2.0
            * POPCOUNT[ref[order] & ref[1]].sum(2)
            / (data.length[order] + data.length[1])
        )
        S = np.column_stack((S, S.mean(1)))
        samples = np.array(
            [
                np.stack(
                    [
                        S[list(pair)].max(0),
                        (S[list(pair)] ** 8).sum(0),
                        (S[list(pair)] ** 24).sum(0),
                    ],
                    1,
                )
                for pair in itertools.combinations(range(5), 2)
            ]
        )
        np.testing.assert_allclose(mu[0, :, 1], samples.mean(0), atol=1.0e-12)
        np.testing.assert_allclose(var[0, :, 1], samples.var(0), atol=1.0e-12)
        np.testing.assert_array_equal(var[0, :, 0], 0.0)
        with self.assertRaises(ValueError):
            z(ref, q, t, exclude=mask[:-1])
