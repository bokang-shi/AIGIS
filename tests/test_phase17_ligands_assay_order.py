"""Data-free checks for the direct molecular response components."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ("numpy", "scipy")):
    raise unittest.SkipTest("NumPy and SciPy are required for response tests.")
import itertools
import os

import numpy as np

from aigis.phase17.ligands.assay.order_pair import (
    Order,
    align,
    assess,
    moments,
    orientation,
    plain,
)


class TestOrder(unittest.TestCase):
    def test_denominator(self):
        p = np.array([[0.0, 1.0, 0.7, 0.2, 0.1], [0.20, 0.6, 0.49, 0.03, 0.22]])
        ix = np.array([[3, 1, 2], [4, 3, 2]])
        first, second = moments(p, ix)
        x = np.zeros_like(first)
        y = np.zeros_like(second)
        for mask in itertools.product((0, 1), repeat=5):
            obs = np.asarray(mask)
            prob = np.where(obs, p, 1.0 - p).prod(1)
            den = max(1, sum(mask))
            x += obs[ix] * prob[:, None] / den
            y += obs[ix][:, :, None] * obs[ix][:, None, :] * prob[:, None, None] / den
        for i in range(3):
            y[:, i, i] = 0.0
        np.testing.assert_allclose(first, x, atol=1.0e-12)
        np.testing.assert_allclose(second, y, atol=1.0e-12)

    def test_projection(self):
        rng = np.random.default_rng(109)
        p = rng.random((4, 16))
        d = rng.normal(size=p.shape)
        ix = np.argsort(-d, axis=1)[:, :6]
        aligned = align(p, ix, d)
        np.testing.assert_allclose(
            np.take_along_axis(aligned, ix, 1).sum(1),
            np.take_along_axis(p, ix, 1).sum(1),
            atol=1.0e-10,
        )
        x, y = moments(aligned, ix)
        order = plain(x, y, np.zeros_like(y), [0.0])
        np.testing.assert_array_equal(order, np.broadcast_to(np.arange(6), order.shape))

    def test_optimization(self):
        rng = np.random.default_rng(71)
        p = rng.random((5, 9))
        pos = np.broadcast_to(np.arange(5), (5, 5))
        one, two = moments(p, pos)
        a = rng.random(one.shape)
        b = rng.random(one.shape)
        coeff = [0.0, 0.075, 1.0, 5.0]
        for name in ("paired", "signed", "suppression"):
            c = orientation(a, b, name)
            np.testing.assert_allclose(c, -c.transpose(0, 2, 1), atol=1.0e-12)
            ordered = plain(one, two, c, coeff)
            if os.getenv("LIGAND_ORDER_LIBRARY"):
                native = Order(os.environ["LIGAND_ORDER_LIBRARY"])
                np.testing.assert_array_equal(native(one, two, c, coeff), ordered)
            opt = np.full((len(p), len(coeff)), -np.inf)
            for candidate in itertools.permutations(range(5)):
                path = np.broadcast_to(np.asarray(candidate), one.shape)
                ap, u = assess(one, two, c, path)
                opt = np.maximum(opt, ap[:, None] + u[:, None] * coeff)
            for j, k in enumerate(coeff):
                ap, u = assess(one, two, c, ordered[:, j])
                np.testing.assert_allclose(ap + k * u, opt[:, j], atol=1.0e-12)

    def test_tie(self):
        p = np.ones((1, 3)) * 0.5
        a, b = moments(p, np.array([[0, 1, 2]]))
        np.testing.assert_array_equal(
            plain(a, b, np.zeros_like(b), [0.1]), np.array([[[0, 1, 2]]])
        )


if __name__ == "__main__":
    unittest.main()
