import unittest

import numpy as np
from aigis.phase16.response import (
    SCOPE_TERMS,
    adjust_preference,
    preserve_order,
    scope_features,
)


class ResponseTest(unittest.TestCase):
    def test_reverse_orientation(self):
        info = {
            "family": 0.4,
            "embedding": 0.8,
            "sequence": 0.6,
            "nearest": [0.41, 0.0],
            "matched": [15, 0],
            "inhibition": [0, 1],
        }
        signed = {
            "primary": 0.3,
            "general": 0.5,
            "kinase": 0.8,
            "kinase_self": 0.1,
            "multimodal": -0.2,
            "alternative": 0.7,
            "opponent": 0.25,
            "local_margin": 0.08,
            "propagated_margin": -0.2,
        }
        x = scope_features(**info, **signed)
        reverse = scope_features(**info, **{k: -v for k, v in signed.items()})
        np.testing.assert_allclose(reverse, -x)
        self.assertEqual(x.shape, (2, len(SCOPE_TERMS)))
        self.assertEqual(x[0, -1], 0.0)
        self.assertAlmostEqual(float(x[1, -1]), -0.8)
        beta = np.zeros(len(SCOPE_TERMS), dtype=np.float32)
        beta[-1] = 0.5
        np.testing.assert_allclose(
            adjust_preference([0.3, 0.3], x, beta), [0.3, -0.1], atol=1.0e-6
        )

    def test_order_is_respected(self):
        order = np.tile([6, 8, 2], (4, 1))
        result = preserve_order(
            order, [6, 8, 1, 5], [8, 3, 2, 1], [-10.0, -20.0, 30.0, -0.5]
        )
        np.testing.assert_array_equal(result, [1.0, 2.0, -1.0, -0.5])


if __name__ == "__main__":
    unittest.main()
