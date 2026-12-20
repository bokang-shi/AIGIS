"""Checks for the uniform-curvature support switch."""

import unittest
from importlib.util import find_spec

if find_spec("scipy") is None:
    raise unittest.SkipTest("Requires scipy")
else:
    import numpy as np

    from aigis.phase17.curvature.linear import linear_switch
    from aigis.phase17.curvature.routing import route


class TestLinearSwitch(unittest.TestCase):
    def test_calibration(self):
        rng = np.random.default_rng(121)
        u, f, r = rng.normal(size=(3, 5, 9))
        z = rng.normal(size=5)
        near = rng.uniform(size=5)
        fit = route(z, near, u, f, r)
        actual = linear_switch(fit)
        for i in range(5):
            h = fit.joint_gate[i]
            g = fit.protein_gate[i]
            empirical = (u[i] - u[i].mean()) / (u[i].std() + 0.1)
            local = (1.0 - h) * u[i] + h * empirical
            np.testing.assert_allclose(actual[i], (1.0 - g) * local + 3.0 * g * r[i])
        np.testing.assert_allclose(
            actual, -linear_switch(route(z, near, -u, f * 0.0, -r))
        )
        col = rng.permutation(u.shape[1])
        reordered = linear_switch(route(z, near, u[:, col], f[:, col], r[:, col]))
        np.testing.assert_allclose(actual[:, col], reordered)
