import unittest

"""Synthetic dependence and fixed-budget test for the transferable correction."""
import numpy as np
from aigis.phase16.profile_exchange import columns, contrast, fit, propose


def test_exchange():
    rng = np.random.default_rng(126)
    n, k = 220, 64
    a, b, c = rng.normal(size=(3, n, k))
    counts = rng.integers(1, 440, k)
    ids = np.broadcast_to(np.arange(k), (n, k))
    probs = rng.uniform(0.0, 1.0, (n, k))
    f = columns(
        a,
        b,
        c,
        counts[ids],
        probs,
        rng.uniform(size=a.shape),
        rng.uniform(size=n),
        probs,
    )
    y = probs > 0.7
    x, w, q = contrast(f, y)
    sums = np.bincount(q, weights=w)
    np.testing.assert_allclose(sums[sums > 0], 1.0)
    beta = fit(x, w)
    assert np.mean(x @ beta) > np.mean(x[:, 0])
    scores = f @ beta
    prev = np.argsort(-a, axis=1)[:, :10]
    now = propose(ids, prev, counts, scores, b)
    assert np.all(
        [set(old[counts[old] <= 70]).issubset(set(z)) for old, z in zip(prev, now)]
    )
    assert np.all(np.diff(np.sort(now, axis=1), axis=1) > 0)
    # Permuting columns must not affect the predicted IDs in the absence of ties.
    order = rng.permutation(k)
    np.testing.assert_array_equal(
        now, propose(ids[:, order], prev, counts, scores[:, order], b[:, order])
    )


if __name__ == "__main__":
    test_exchange()
    print("exclusive comparisons and stable slots verified")


class TestProfileExchange(unittest.TestCase):
    test_exchange = staticmethod(test_exchange)
