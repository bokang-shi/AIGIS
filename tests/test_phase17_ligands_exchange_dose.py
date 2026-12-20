"""Generated-data checks for exchange dose."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np

from aigis.phase17.ligands.assay.exchange_dose import dose_features


class DosePairTest(unittest.TestCase):
    def test_context_features(self):
        x = np.zeros((4, 17, 9, 3))
        x[:, 1, 0, :] = [0.8, 0.8**8, 0.8**24]
        x[:, 1, 3, :] = x[:, 1, 0, :]
        z = np.zeros((4, 17))
        v = np.zeros((4, 17, 3))
        support, signed = dose_features(x, v, z, z + 1.0, z + 1.0)
        self.assertGreater(signed["evidence_contrast_mass"][:, 1].min(), 0.0)
        for field in (*support.values(), *signed.values()):
            np.testing.assert_equal(field[:, 0], 0.0)
        reverse = x.copy()
        reverse[:, :, 4] = x[:, :, 3]
        reverse[:, :, 3] = x[:, :, 4]
        other, labels = dose_features(reverse, v, z, z + 1.0, z + 1.0)
        for key, value in support.items():
            np.testing.assert_array_equal(value, other[key])
        np.testing.assert_array_equal(
            signed["evidence_contrast_peak"], -labels["evidence_contrast_peak"]
        )
