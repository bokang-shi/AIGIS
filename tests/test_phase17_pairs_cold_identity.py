"""Synthetic controls for a single candidate, assay pairing and donor geometry."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None or find_spec("scipy") is None:
    raise unittest.SkipTest("Requires torch and scipy")
else:
    import numpy as np
    import torch

    from aigis.phase16.signed_response import features
    from aigis.phase17.pairs.donor_roles import DonorRoles, cross_agreement
    from aigis.phase17.pairs.exposure_prior import exposure_model, exposure_scores
    from aigis.phase17.pairs.interaction_field import neighbourhood_moments
    from aigis.phase17.pairs.paired_predictor import fit, predict
    from aigis.phase17.pairs.selection_response import (
        Selector,
        fit_transform,
        split_fields,
    )


class TestCold(unittest.TestCase):
    def test_donor(self):
        rng = np.random.default_rng(552)
        D = rng.normal(size=(18, 8))
        T = rng.normal(size=(21, 8))
        D = D @ D.T / 8 + np.eye(18)
        T = T @ T.T / 8 + np.eye(21)
        d = np.arange(88) % 16
        t = np.arange(88) % 19
        y = rng.integers(2, size=len(d))
        dc = np.arange(16) // 2
        tc = np.arange(19) // 3
        old = features(
            d,
            t,
            y,
            dc,
            tc,
            D[:16, :16],
            T[:19, :19],
            D[16:, :16],
            T[19:, :19],
            D[16:, :16],
        )
        q = DonorRoles(d, t, y, dc, tc, D[:16, :16], T[:19, :19])
        new = q.predict(D[16:, :16], T[19:, :19], D[16:, :16])
        for key in old:
            np.testing.assert_allclose(old[key], new[key], rtol=0.0001, atol=0.00004)
        np.testing.assert_allclose(
            cross_agreement([0, 1, 2], [1, 1, 0], D),
            [D[0, 1], D[1, 0], 0],
            atol=0.000001,
        )

    def test_selector(self):
        rng = np.random.default_rng(319)
        d, p = [np.exp(rng.normal(size=(64, 48, 8))) for _ in range(2)]
        y = rng.integers(2, size=48)
        v = neighbourhood_moments(d, p, y)
        a = split_fields(v, y.mean(), mask=(1, 5))
        u = split_fields(v[:, ::-1], 1.0 - y.mean(), mask=(1, 5))
        np.testing.assert_allclose(a[:, 0], u[:, 0], atol=1.0e-6)
        np.testing.assert_allclose(a[:, 1], -u[:, 1], atol=1.0e-6)
        z, state = fit_transform(a, 50)
        b = a.copy()
        b[50:] *= 10.0
        _, control = fit_transform(b, 50)
        for key in state:
            np.testing.assert_array_equal(state[key], control[key])
        m = Selector().eval()
        with torch.no_grad():
            x = torch.tensor(z)
            parts, weight = m(x, inspect=True)
            torch.testing.assert_close(parts.sum(1), m(x))
            self.assertTrue(torch.all((weight >= 0) & (weight <= 2)))

    def test_exposure(self):
        rng = np.random.default_rng(801)
        x = torch.tensor(rng.normal(size=(8, 4)), dtype=torch.double)
        P = torch.eye(6, dtype=torch.double)
        i = torch.arange(31) % 8
        j = torch.arange(31) % 6
        state = exposure_model(x, P, i, j, steps=64)
        all_i = torch.arange(8).repeat_interleave(6)
        all_j = torch.arange(6).repeat(8)
        v = exposure_scores(state, x, P, all_i, all_j).reshape(8, 6)
        for axis in (0, 1):
            self.assertLess(float(v.mean(axis).abs().max()), 1.0e-10)

    def test_single(self):
        rng = np.random.default_rng(132)
        ar = np.arange(9 * 16)
        i = ar % 4
        j = (ar // 4) % 4
        y = (i + j) % 2
        keys = [
            "role.response",
            "role.far",
            "role.receptor",
            "cred.d",
            "cred.t",
            "cred.norm",
            "cred.coverage",
            "cred.max",
            "cred.concentrate",
            "cred.d_error",
            "cred.t_error",
            "cred.d_count",
            "cred.t_count",
        ]
        h = {k: rng.normal(size=len(y)).astype("f") for k in keys}
        q = {
            k: rng.normal(size=5).astype("f")
            for k in keys + ["extra.ridge", "extra.geometry", "extra.reliability"]
        }
        x = np.exp(rng.normal(size=(len(ar) + 5, 2, 80))).astype("f")
        for mode in ("measured", "catalogue"):
            state = fit(h, x[:-5], y, i, j, i, j, ar // 16, mode=mode, seeds=(201,))
            a = predict(state, q, x[-5:])
            b = predict(state, {k: v[:1] for k, v in q.items()}, x[-5:-4])
            self.assertEqual(len(a), 5)
            np.testing.assert_allclose(a[:1], b, atol=0.000002)
