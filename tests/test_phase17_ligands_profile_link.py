"""Generated-data checks for profile link."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.ligands.neighbourhood import balanced
from aigis.phase17.ligands.profile_link import COLUMNS, profile_link


class Link(unittest.TestCase):
    def test_identical_profile_mask_and_covariance(self):
        rng = np.random.default_rng(1973)
        r = (rng.random((40, 10)) < 0.42).astype("d")
        g = np.arange(len(r)) // 5
        q = np.array([rng.choice(40, 25, False) for _ in range(13)])
        d = -np.sort(-rng.random(q.shape), axis=1)
        candidate = np.array([rng.permutation(10) for _ in range(len(q))])
        heads = candidate[:, :5]
        a = profile_link(csr_matrix(r), q, d, g, candidate, heads, batch=4)
        b, s = balanced(q, d, g)
        w = b.astype("d") * s
        w /= w.sum(1, keepdims=True)
        pri = (np.arange(5) + 1.0) ** -0.5
        pri /= pri.sum()
        for j, row in enumerate(q):
            for i, k in enumerate(candidate[j]):
                x = r[row, k]
                z = r[row][:, heads[j]] @ (pri * (heads[j] != k))
                joint = w[j] @ (x * z)
                pop = w[j] @ x
                avg = w[j] @ z
                across = 0.0
                for block in np.unique(g[row]):
                    sel = g[row] == block
                    v = w[j, sel]
                    across += (v @ x[sel]) * (v @ z[sel]) / v.sum()
                for name, expected in [
                    ("mass", pop),
                    ("cooccurrence", joint),
                    ("within", joint - across),
                    ("between", across - pop * avg),
                    ("covariance", joint - pop * avg),
                    ("overlap", avg),
                ]:
                    self.assertAlmostEqual(expected, a[j, i, COLUMNS.index(name)], 6)
        other = profile_link(csr_matrix(r), q, d, g, candidate, heads[:, :1])
        for key in (
            "cooccurrence",
            "covariance",
            "within",
            "between",
            "overlap",
            "co_series",
        ):
            np.testing.assert_allclose(
                other[:, 0, COLUMNS.index(key)], 0.0, atol=1.0e-7
            )
        every = profile_link(csr_matrix(r), q, d, np.arange(40), candidate, heads)
        np.testing.assert_allclose(
            every[:, :, COLUMNS.index("within")], 0.0, atol=1.0e-7
        )
        one = profile_link(csr_matrix(r), q, d, np.zeros(40), candidate, heads)
        np.testing.assert_allclose(
            one[:, :, COLUMNS.index("between")], 0.0, atol=1.0e-7
        )
