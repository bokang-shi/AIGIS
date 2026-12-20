import unittest

"""Synthetic fixed-classifier decomposition tests."""
import numpy as np
from aigis.phase16.profile_knockout import contribution, vote


def test_efficiency_and_symmetry():
    rng = np.random.default_rng(399)
    z, p, f, interaction = rng.normal(size=(4, 3, 8))
    all_scores = z + p + f + interaction
    a, b = contribution(z, z + p, z + f, all_scores)
    np.testing.assert_allclose(a, p + interaction / 2)
    np.testing.assert_allclose(b, f + interaction / 2)
    np.testing.assert_allclose(a + b, all_scores - z)
    d, c = contribution(z, z + f, z + p, all_scores)
    np.testing.assert_allclose((a, b), (c, d))


def test_gate_reverses_and_stops_unsupported():
    p = np.array([0.5, 1.25, -0.8, -0.6])
    f = np.array([1.0, 0.3, -0.2, 0.4])
    s = np.array([True, False, True, False])
    a = np.array([True, False, False, True])
    v = vote(p, f, s, a)
    np.testing.assert_allclose(v, [1.5, 0.0, -0.8, 0.4])
    np.testing.assert_allclose(v, -vote(-p, -f, s, a))
    with np.testing.assert_raises(ValueError):
        vote(p, f, s.astype(float), a)
    with np.testing.assert_raises(ValueError):
        contribution(p, f, p, f[1:])


class TestProfileKnockout(unittest.TestCase):
    test_efficiency_and_symmetry = staticmethod(test_efficiency_and_symmetry)
    test_gate_reverses_and_stops_unsupported = staticmethod(
        test_gate_reverses_and_stops_unsupported
    )
