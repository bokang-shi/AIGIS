import unittest

import numpy as np
from aigis.phase16.profile_transfer import Slate, imported


def test_application():
    rng = np.random.default_rng(40)
    b = 7
    ids = np.stack([rng.choice(200, 64, replace=False) for _ in range(b)])
    prior = ids[:, :10]
    x, y, donor = rng.normal(size=(3, b, 64))
    z = rng.normal(size=(b, 64, 8))
    logw = rng.normal(size=(b, 8))
    p = rng.uniform(size=(b, 64))
    count = rng.integers(1, 660, size=200)
    beta = np.array([0.7, 0.14, 0.1, 0.5, 0.21, 0.02])
    result = imported(Slate(ids, x, y), prior, count, donor, z, logw, p, 0.15, beta)
    np.testing.assert_array_equal(result["order"][:, 0], result["prior_display"][:, 0])
    for a, r in zip(prior, result["order"]):
        assert set(a[count[a] <= 70]) <= set(r)
    for j in range(b):
        s = slice(j, j + 1)
        again = imported(
            Slate(ids[s], x[s], y[s]),
            prior[s],
            count,
            donor[s],
            z[s],
            logw[s],
            p[s],
            0.15,
            beta,
        )
        np.testing.assert_array_equal(again["order"], result["order"][s])


class TestProfileTransfer(unittest.TestCase):
    test_application = staticmethod(test_application)
