import itertools
import unittest

import numpy as np
from aigis.phase16.profile_route import route


class TestProfileSize(unittest.TestCase):
    def test_full_enumeration(self):
        rng = np.random.default_rng(2858)
        y = np.array(list(itertools.product((0, 1), repeat=7)))
        p = rng.random((5, 7, 4))
        p[:2, 0, :] = 1.0
        p[0, 6, :] = 0.0
        pi = rng.dirichlet(np.ones(4), 5)
        probs = np.where(
            y[None, :, :, None], p[:, None, :, :], 1.0 - p[:, None, :, :]
        ).prod(2)
        mass = (probs * pi[:, None, :]).sum(2)
        for threshold in range(1, 8):
            q, t, m = route(p, pi, threshold)
            mask = y.sum(1) >= threshold
            np.testing.assert_allclose(q, mass[:, mask].sum(1), atol=5.0e-14)
            np.testing.assert_allclose(m, mass @ y, atol=5.0e-14)
            np.testing.assert_allclose(t * m, mass[:, mask] @ y[mask], atol=5.0e-14)
            self.assertAlmostEqual(t[0, 6], q[0], places=13)


if __name__ == "__main__":
    unittest.main()
