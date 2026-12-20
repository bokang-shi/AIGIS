import unittest

import numpy as np
from aigis.phase16.profile_prevalence import (
    Calibration,
    fitted_calibration,
    odds,
    prevalence,
)


def test_closed():
    labels = np.array([1, 1, 0, 1, 1, 0, 0])
    g = np.array([3, 3, 3, 4, 4, 4, 4])
    p = prevalence(labels, 0.15, g)
    np.testing.assert_allclose(
        p, np.array([2.15 / 4.0] * 3 + [2.15 / 5.0] * 4), atol=1.0e-12
    )
    q = prevalence(np.full(7, 0.15), 0.15, g)
    np.testing.assert_allclose(q, 0.15, atol=1.0e-12)
    np.testing.assert_allclose(
        odds(np.array([0.2, 0.6]), Calibration(0.3, 0.0, 1.0)), 1.0
    )


def test_source_only():
    raw = np.tile(np.array([0.03, 0.16, 0.8, 0.93]), 200)
    y = np.random.default_rng(471).random(len(raw)) < raw
    transform = fitted_calibration(raw, y)
    assert 0.65 < transform.slope < 1.45
    target = np.r_[np.full(40, 0.12), np.full(35, 0.88)]
    groups = np.repeat([3, 4], [40, 35])
    selected = odds(target, transform, groups)
    assert selected[0] < 1.0 < selected[-1]
    perm = np.random.default_rng(788).permutation(len(target))
    np.testing.assert_allclose(
        selected[perm], odds(target[perm], transform, groups[perm])
    )


class TestProfilePrevalence(unittest.TestCase):
    test_closed = staticmethod(test_closed)
    test_source_only = staticmethod(test_source_only)
