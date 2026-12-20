import unittest

import numpy as np
from aigis.phase16.profile_cohort import leave_one_out


def test_exact_events():
    q = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    groups = np.array([1, 1, 1, 2, 2, 2, 3])
    actual = leave_one_out(q, 0.20, groups)
    expected = np.array(
        [(2.0 + 0.4) / 4.0, (1.0 + 0.4) / 4.0, (1.0 + 0.4) / 4.0, 0.1, 0.1, 0.1, 0.2]
    )
    np.testing.assert_allclose(actual, expected, atol=1.0e-11)


def test_no_self():
    x = np.linspace(0.05, 0.84, 40)
    group = np.repeat([0, 1], 20)
    changed = x.copy()
    changed[0] = 0.99
    before = leave_one_out(x, 0.4, group)
    after = leave_one_out(changed, 0.4, group)
    np.testing.assert_allclose(before[0], after[0], atol=1.0e-12)
    np.testing.assert_allclose(before[20:], after[20:], atol=1.0e-12)
    assert np.all(after[1:20] > before[1:20])


def test_constant_scores():
    for n in (1, 7, 2100):
        x = np.full(n, 0.125)
        np.testing.assert_allclose(
            leave_one_out(x, 0.125, np.zeros(n), center=0.04), 0.04, atol=1.0e-8
        )


class TestProfileCohort(unittest.TestCase):
    test_exact_events = staticmethod(test_exact_events)
    test_no_self = staticmethod(test_no_self)
    test_constant_scores = staticmethod(test_constant_scores)
