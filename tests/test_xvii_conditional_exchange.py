"""All examples are synthetic."""

import unittest

import numpy as np

from aigis.phase17.protein.conditional_exchange import conditional_exchange


def enumerate_others(rankings, truth, slots, cohorts):
    """Slow direct calculation, also allowing relevant fixed positions."""
    k = rankings.shape[1]

    def score(i, choices):
        hits = np.isin(choices, truth[i])
        ap = (hits * hits.cumsum() / np.arange(1, k + 1)).sum()
        return [ap / min(k, len(truth[i])), hits.sum(), hits.sum() / len(truth[i])]

    original = []
    expected = []
    for i, row in enumerate(rankings):
        if not len(truth[i]):
            continue
        original.append(score(i, row))
        other = [
            j
            for j in range(len(rankings))
            if j != i
            and len(truth[j])
            and cohorts[i] == cohorts[j]
            and np.array_equal(slots[i], slots[j])
        ]
        counterfactual = [
            score(i, np.where(slots[i], rankings[j], row)) for j in (other or [i])
        ]
        expected.append(np.mean(counterfactual, axis=0))

    def mean(z):
        a = np.array(z)
        return [a[:, 0].mean(), a[:, 1].sum(), a[:, 2].mean()]

    return mean(original), mean(expected)


class ExchangeTest(unittest.TestCase):
    def test_observed_exact_and_swapped(self):
        result = conditional_exchange([[4, 2], [3, 4]], [0, 1], [4, 3])
        self.assertEqual(result.queries, 2)
        self.assertEqual(result.exchangeable, 2)
        self.assertEqual(result.map_at_k, 1.0)
        self.assertEqual(result.expected_map_at_k, 0.25)
        self.assertEqual(result.expected_hits, 1.0)
        self.assertEqual(result.excess_map_at_k, 0.75)

    def test_exact_slots_skip_empty_and_singleton(self):
        result = conditional_exchange(
            [[8, 4], [3, 1], [2, 4], [4, 1]],
            [0, 1, 2],
            [4, 1, 2],
            movable=[[False, True], [True, False], [False, True], [True, False]],
            strata=["a", "a", "b", "a"],
        )
        self.assertEqual(result.groups, 3)
        self.assertEqual(result.exchangeable, 0)
        self.assertEqual(result.excluded, 1)
        self.assertAlmostEqual(result.excess_map_at_k, 0.0)

    def test_immobile_and_query_independent(self):
        for movable in (True, False):
            result = conditional_exchange(
                [[1, 7], [1, 7], [1, 7]],
                [0, 1, 1, 2],
                [2, 3, 7, 1],
                movable=np.full((3, 2), movable),
            )
            self.assertAlmostEqual(result.excess_map_at_k, 0.0)
            self.assertAlmostEqual(result.expected_hits, result.hits)
            self.assertAlmostEqual(result.recall_at_k, result.expected_recall_at_k)

    def test_many_labels_with_fixed_positives(self):
        rng = np.random.default_rng(73)
        n, k = 22, 7
        source = np.repeat(["x", "y"], n // 2)
        for _ in range(6):
            patterns = rng.random((3, k)) < 0.6
            mask = patterns[rng.integers(3, size=n)]
            rows, labels = [], []
            for slots in mask:
                a, b = rng.permutation(12)[:k], rng.permutation(10)[:k] + 12
                rows.append(np.where(slots, a, b))
                labels.append(rng.permutation(22)[: rng.integers(0, 14)])
            rows = np.asarray(rows)
            truth = np.concatenate(labels)
            qi = np.repeat(np.arange(n), list(map(len, labels)))
            # ID remapping and positive row order must have no effect.
            perm = rng.permutation(len(qi))
            result = conditional_exchange(
                rows * 100000,
                qi[perm],
                truth[perm] * 100000,
                movable=mask,
                strata=source,
            )
            before, after = enumerate_others(rows, labels, mask, source)
            np.testing.assert_allclose(
                [result.map_at_k, result.hits, result.recall_at_k], before, atol=1.0e-10
            )
            np.testing.assert_allclose(
                [
                    result.expected_map_at_k,
                    result.expected_hits,
                    result.expected_recall_at_k,
                ],
                after,
                atol=1.0e-10,
            )

    def test_invalid(self):
        good = [[1, 2], [2, 3]]
        for args in (
            ([[0, 0]], [0], [0]),
            (good, [0, 0], [1, 1]),
            (good, [2], [0]),
            (good, [-1], [1]),
            (good, [], []),
        ):
            with self.assertRaises(ValueError):
                conditional_exchange(*args)
        with self.assertRaises(ValueError):
            conditional_exchange(
                good, [0, 1], [2, 3], movable=[[False, True], [False, True]]
            )
        with self.assertRaises(ValueError):
            conditional_exchange(good, [0], [2], strata=["x"])
        with self.assertRaises(ValueError):
            conditional_exchange(good, [0], [2], movable=[[1, 0], [1, 0]])


if __name__ == "__main__":
    unittest.main()
