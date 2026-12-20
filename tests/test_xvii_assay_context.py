import unittest

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.protein.assay_context import AssayBank, mixture

try:
    import torch
except ImportError:
    torch = None
else:
    from aigis.phase17.protein.assay_objective import (
        STATIC,
        ConditionalStudy,
        standardise,
    )


def bank():
    return AssayBank(
        np.eye(2),
        [0, 1, 0],
        [0, 0, 1],
        [11, 11, 11],
        [0, 0, 1],
        [1, 0, 0],
        [7.0, 5.0, np.nan],
    )


class StudyTest(unittest.TestCase):
    def test_donor_and_blank_rows(self):
        q = np.eye(2)
        a = bank().project(q, np.eye(2))
        np.testing.assert_allclose(
            a["activity"][:, 0], [0.5**1.5, -(0.5**1.5)], atol=1.0e-6
        )
        np.testing.assert_array_equal(a["activity"][:, 1], 0.0)
        np.testing.assert_array_equal(a["potency"][:, 1], 0.0)
        self.assertTrue(all(np.isfinite(v).all() for v in a.values()))

    def test_batch_independence(self):
        q = np.eye(2)
        w = csr_matrix([[0.25, 0.75]])
        together = bank().project(q, w)
        single = bank().project(q[[1]], w, controls=False)
        self.assertFalse(any(k.startswith("shuffle_") for k in single))
        for k in single:
            np.testing.assert_allclose(single[k], together[k][1:], atol=1.0e-6)

    def test_static_matches_flat_attention(self):
        cases = bank().project(np.eye(2), [[0.25, 0.75]], temperature=0.0)
        np.testing.assert_allclose(
            cases["activity_fixed"], cases["activity"], atol=1.0e-6
        )

    def test_molecular_representation(self):
        x = mixture(np.eye(2), np.eye(2), np.eye(2))
        self.assertEqual(x.shape, (2, 6))
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1.0e-6)

    def test_bad_axes_and_duplicates(self):
        with self.assertRaises(ValueError):
            bank().project(np.eye(2), [[0.8, 0.7]])
        with self.assertRaises(ValueError):
            AssayBank(np.eye(2), [0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [7.0, 7.0])


@unittest.skipIf(torch is None, "Optional response fitting requires torch.")
class StudyObjectiveTest(unittest.TestCase):
    def test_fit_terms(self):
        names = (*STATIC, *bank().project(np.eye(2), np.eye(2)))
        raw = torch.randn(36, len(names))
        x, original = standardise(raw, torch.zeros(len(names)), torch.ones(len(names)))
        for kind in ("moments", "full", "fixed", "linear", "shuffled"):
            model = ConditionalStudy(names, kind)
            loss = model.objective(x, original, 32)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(model.response_coef.grad).all())
            model.eval()
            pred, basic, response = model(x, original)
            torch.testing.assert_close(pred, basic + response)
            with self.assertRaises(ValueError):
                model.objective(x, original, 31)
