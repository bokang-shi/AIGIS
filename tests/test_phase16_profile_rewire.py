import unittest

"""Synthetic constrained swaps."""
import numpy as np
from aigis.phase16.profile_rewire import rewire
from scipy.sparse import csr_matrix


def test_exact_degree_class_and_weight_conservation():
    rng = np.random.default_rng(99)
    a = rng.normal(size=(57, 57))
    np.fill_diagonal(a, 0.0)
    a[np.abs(a) < 1.4] = 0.0
    labels = np.arange(len(a)) % 5
    u = rewire(csr_matrix(a), labels, seed=121).toarray()
    np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(u, axis=1))
    np.testing.assert_array_equal((a != 0).sum(0), (u != 0).sum(0))
    for g in range(5):
        np.testing.assert_array_equal(
            np.sort(a[:, labels == g], axis=1), np.sort(u[:, labels == g], axis=1)
        )
    assert np.all(np.diag(u) == 0.0) and np.any(u != a)
    z = rewire(csr_matrix(a), np.arange(len(a)), seed=121).toarray()
    np.testing.assert_array_equal(z, a)


def test_invalid_input():
    with np.testing.assert_raises(ValueError):
        rewire(np.eye(3), np.zeros(3), seed=8)


class TestProfileRewire(unittest.TestCase):
    test_exact_degree_class_and_weight_conservation = staticmethod(
        test_exact_degree_class_and_weight_conservation
    )
    test_invalid_input = staticmethod(test_invalid_input)
