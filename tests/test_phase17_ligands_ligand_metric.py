"""Generated-data checks for ligand metric."""

import unittest
from importlib.util import find_spec

if any(find_spec(k) is None for k in ["numpy", "scipy", "torch"]):
    raise unittest.SkipTest("Optional numerical dependencies unavailable.")

import numpy as np
import torch
from scipy.sparse import csr_matrix

from aigis.phase17.ligands.ligand_metric import (
    fit_metric,
    merged,
    neighbours,
    prototypes,
    states,
)


class Metric(unittest.TestCase):
    def test_reference_fit_and_neighbours(self):
        rng = np.random.default_rng(6187)
        x = rng.standard_normal((41, 7)).astype("f")
        v = rng.standard_normal((11, 7)).astype("f")
        y = rng.random((41, 13)) > 0.78
        y[np.arange(41), np.arange(41) % 13] = True
        x0 = x.copy()
        q0 = v.copy()
        z = y / y.sum(1, keepdims=True)
        mu = x.mean(0)
        u = x - mu
        p = np.linalg.solve(z.T @ z + 8.0 * np.eye(y.shape[1]), z.T @ u)
        total = u.T @ u / len(x)
        e = u - z @ p
        noise = (e.T @ e + 8.0 * p.T @ p) / len(x)
        t = fit_metric(torch.from_numpy(x), csr_matrix(y), limit=13)
        np.testing.assert_allclose(t.prototypes.numpy(), p, atol=1.0e-6)
        np.testing.assert_allclose(t.noise.numpy(), noise, atol=1.0e-6)
        np.testing.assert_allclose(t.total.numpy(), total, atol=1.0e-6)
        for mode in ("direct", "global", "within", "residual"):
            a, b = x, v
            options = {}
            if mode != "direct":
                within = mode != "global"
                options.update(metric=t, within=within)
                C = noise if within else total
                weight = 0.25 * np.trace(total) / len(total)
                transform = np.linalg.inv(
                    np.linalg.cholesky(C + weight * np.eye(len(C)))
                ).T
                if mode == "residual":
                    options["remove"] = csr_matrix(y)
                a = (e if mode == "residual" else u) @ transform
                b = (v - mu) @ transform
            a = a / np.linalg.norm(a, axis=1, keepdims=True)
            b = b / np.linalg.norm(b, axis=1, keepdims=True)
            exact = b @ a.T
            ix, sim = neighbours(
                torch.from_numpy(v),
                torch.from_numpy(x),
                7,
                qblock=7,
                rblock=10,
                **options,
            )
            np.testing.assert_array_equal(ix, np.argsort(-exact, axis=1)[:, :7])
            np.testing.assert_allclose(
                sim, np.take_along_axis(exact, ix, axis=1), atol=1.0e-6
            )
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(v, q0)
        a, b = prototypes(torch.from_numpy(v), t)
        self.assertEqual((len(a), len(b)), (11, 13))

    def test_capture(self):
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.output = torch.nn.Linear(6, 8)

            def forward(self, x):
                return self.output(x * 2.0)

        class Data:
            def __init__(self):
                self.x = torch.arange(78).reshape(13, 6).float()

            def inputs(self, idx):
                return (self.x[idx],)

            def __len__(self):
                return len(self.x)

        model = Encoder()
        v = Data()
        with self.assertRaises(ValueError):
            states(model, v)
        a = states(model.eval(), v, batch=5)
        torch.testing.assert_close(a, torch.nn.functional.normalize(v.x, dim=1))
        c = merged([a, a], "cpu")
        torch.testing.assert_close(c @ c.T, a @ a.T)
