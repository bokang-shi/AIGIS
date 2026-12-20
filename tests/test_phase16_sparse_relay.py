"""Self-contained operator checks. Synthetic arrays contain no compound data."""

import unittest

import numpy as np
from aigis.phase16.sparse_relay import nominate, order, protected_shift
from aigis.phase16.transport_inputs import transfer_order


class TestSparseRelay(unittest.TestCase):
    def test_fixed_budget(self):
        prefix = np.arange(16)[None, :]
        tail = [np.arange(16, 80)]
        score = [np.zeros(64)]
        score[0][-1] = 2.0
        expected = np.r_[prefix[0], 79, np.arange(16, 63)][None, :]
        actual = nominate(prefix, tail, score)
        np.testing.assert_array_equal(actual, expected)
        with self.assertRaises(ValueError):
            nominate(prefix, [np.arange(0, 64)], score)

    def test_protection(self):
        shift = np.array([-0.5, 1.0, -0.5, -1.0], dtype=np.float32)
        support = np.array([70, 1, 280, 7])
        expected = [-0.5, 1.0, -0.5, -np.sqrt(0.1)]
        np.testing.assert_allclose(protected_shift(shift, support), expected)
        with self.assertRaises(ValueError):
            protected_shift(shift, np.zeros(4))

    def test_identical_when_supported(self):
        rng = np.random.default_rng(438)
        ids = np.tile(np.arange(64), (13, 1))
        mats = [rng.standard_normal(ids.shape).astype("f") for _ in range(6)]
        expected = transfer_order(ids, *mats[:5], admission=0.25, ordering=0.25)
        direct = order(ids, *mats[:5], np.full_like(ids, 70))
        identity = order(
            ids,
            *mats[:5],
            np.full_like(ids, 70),
            static=mats[-1],
            breadth=np.ones(len(ids)),
        )
        np.testing.assert_array_equal(direct, expected)
        np.testing.assert_array_equal(identity, expected)
        with self.assertRaises(ValueError):
            order(ids, *mats[:5], np.full_like(ids, 70), static=mats[-1])


if __name__ == "__main__":
    unittest.main()
