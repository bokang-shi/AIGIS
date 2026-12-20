import unittest

import numpy as np
from aigis.phase16.profile_blend import blend_order, multihit
from aigis.phase16.profile_ranking import moments, optimal_order


class BlendTest(unittest.TestCase):
    def test_mixture(self):
        rng = np.random.default_rng(721335)
        z = rng.random((6, 8, 4))
        w = rng.dirichlet(np.ones(4), size=6)
        s = rng.random((6, 8, 1))
        extra = rng.random((6, 1))
        idx = np.tile(np.arange(8), (6, 1))
        a, b = moments(z, w, idx)
        u, v = moments(s, np.ones((6, 1)), idx)
        x, y = blend_order(a, b, u, v, extra)
        joint = np.concatenate([z, s], 2)
        mass = np.column_stack([w * extra, 1.0 - extra])
        order, value = optimal_order(*moments(joint, mass, idx))
        np.testing.assert_allclose(value, y, atol=1.0e-13)
        np.testing.assert_array_equal(order, x)

    def test_breadth(self):
        z = np.array(
            [
                [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
                [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            ]
        )
        np.testing.assert_allclose(
            multihit(z, np.tile([0.3, 0.7], (3, 1))), [0.7, 1.0, 0.0]
        )


if __name__ == "__main__":
    unittest.main()
