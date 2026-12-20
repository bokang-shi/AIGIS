"""Data-free checks for chemical interpolation and target-set learning.
Set GRAM17_LIBRARY to a compiled library to include the C++ parity check.
"""

import os
import unittest
from importlib.util import find_spec

if any(find_spec(dependency) is None for dependency in ["numpy", "scipy", "torch"]):
    raise unittest.SkipTest("Optional dependencies for the ligand suite are unavailable.")

import numpy as np
import torch

from aigis.phase17.ligands import profile_kernel17 as pk
from aigis.phase17.ligands import support17 as sk


class Profiles(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_kernel(self):
        idx = np.array([[8, 3, 8, 2, 3]], np.int32)
        keep = sk.unique(idx)
        np.testing.assert_array_equal(keep, [[True, True, False, True, False]])
        v = np.array(
            [
                [1, 0.2, 0.5],
                [0.4, 0.1, 1.0],
                [1.0, 0.5, 0.01],
                [0.4, 0.1, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 0.5, 0.01],
            ],
            "f",
        )
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        gram = (v @ v.T)[None]
        w, var = sk.weights(gram, keep)
        valid = np.flatnonzero(keep[0]) + 1
        self.assertTrue(np.all(w[0, ~keep[0]] == 0))
        self.assertTrue(np.all((var >= 0) & (var <= 1.000001)))
        for j, (p, r) in enumerate(zip(sk.POWERS, sk.RIDGE)):
            block = gram[0][np.ix_(valid, valid)] ** p + r * np.eye(3)
            np.testing.assert_allclose(
                w[0, keep[0], j], np.linalg.solve(block, gram[0, 0, valid] ** p), atol=2.0e-6
            )

    @unittest.skipUnless(
        os.getenv("GRAM17_LIBRARY"), "Compile gram17.cpp and set GRAM17_LIBRARY"
    )
    def test_library(self):
        x = np.random.default_rng(29).integers(0, 256, (2, 5, 5, 256), dtype="u1")
        x[:, 2, 4] = 0
        b = np.unpackbits(x, axis=-1).astype("f")
        numer = 2.0 * np.einsum("nikv,njkv->nijk", b, b)
        count = b.sum(-1)
        denom = count[:, :, None] + count[:, None, :]
        ref = (numer / denom.clip(1.0)).mean(-1)
        actual = sk.Gram(os.environ["GRAM17_LIBRARY"])(x)
        np.testing.assert_allclose(actual, ref, atol=2.0e-7)

    def test_budget(self):
        x = torch.randn(4, 24, dtype=torch.float64, requires_grad=True)
        p = pk.centre_budget(x).sigmoid()
        torch.testing.assert_close(
            p.sum(-1), torch.full_like(x[:, 0], 10.0), rtol=0, atol=1.5e-5
        )
        torch.testing.assert_close(pk.centre_budget(x + 7).sigmoid(), p, atol=1.0e-9, rtol=0)
        f = torch.randn_like(p)
        (p * f).sum().backward()
        torch.testing.assert_close(
            x.grad.sum(-1), torch.zeros_like(x[:, 0]), rtol=0, atol=1.0e-7
        )
        delta = torch.randn_like(x)
        derivative = lambda h: (pk.centre_budget(x + h * delta).sigmoid() * f).sum()
        ref = (derivative(0.002) - derivative(-0.002)) / 0.004
        torch.testing.assert_close(ref, (x.grad * delta).sum(), atol=0.002, rtol=0.002)

    def test_inactive(self):
        y = torch.zeros(3, 8, 17)
        z = torch.ones(3, 8)
        u = pk.dose_support(y, z, z < 0, z)
        self.assertTrue(torch.isfinite(u).all() and not u.any())

    def test_set_likelihood(self):
        y = (torch.rand(3, 28) < 0.14).float()
        a = torch.randn(3, 28, 1)
        w = torch.zeros(3, 1)
        mask = torch.rand_like(y) < 0.5
        torch.testing.assert_close(
            pk.loss(y, a, w, mask, "conditional"), pk.loss(y, a, w, mask, "marginal")
        )

    def test_candidate_permutation(self):
        n, j, k = 2, 272, 64
        x = torch.randn(n, k, 88)
        prior = torch.randn(n, k)
        pos = torch.rand(n, j, k)
        active = (pos < 0.08).float()
        weak = (pos > 0.97).float()
        gp = torch.randn(n, k, 13)
        dose = torch.randn(n, k, 12)
        notes = torch.randn(n, j, 12)
        valid = torch.ones(n, j, dtype=torch.bool)
        model = pk.WitnessProfiles().eval()
        sel = torch.randperm(k)
        with torch.no_grad():
            a, b = model(x, prior, notes, valid, active, weak, gp, dose)
            c, d = model(
                x[:, sel],
                prior[:, sel],
                notes,
                valid,
                active[:, :, sel],
                weak[:, :, sel],
                gp[:, sel],
                dose[:, sel],
            )
        torch.testing.assert_close(c, a[:, sel], rtol=1.0e-4, atol=1.0e-5)
        torch.testing.assert_close(d, b, rtol=1.0e-4, atol=1.0e-5)


if __name__ == "__main__":
    unittest.main()
