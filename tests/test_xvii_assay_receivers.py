import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:
    torch = None
else:
    from aigis.phase17.protein.assay_receivers import from_external, reference_ids
    from aigis.phase17.protein.functional_alignment import (
        VIEWS,
        ReferenceScale,
        matrices,
    )
    from aigis.phase17.protein.functional_attention import CrossField


@unittest.skipIf(torch is None, "The optional transfer head uses torch.")
class SingleReceptorTest(unittest.TestCase):
    def test_reference_order(self):
        ids = np.arange(120)
        a = reference_ids(ids, count=20)
        b = reference_ids(np.repeat(ids[::-1], 2), count=20)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(a), 20)

    def test_one_protein(self):
        rng = np.random.default_rng(713)
        donor = rng.normal(size=(7, 5)).astype("f")
        views = {name: rng.random((3, 7)).astype("f") for name in VIEWS}
        connection = donor[:, :3].copy()
        observations = np.arange(1, 8, dtype=int)
        active = observations - 1
        edge, meta = matrices(views, donor, observations, active)
        u, v = edge.shape[2], meta.shape[1]
        model = CrossField(u, v)
        params = {
            "centroids": donor,
            "measured": observations,
            "active": active,
            "link": rng.uniform(-0.25, 0.25, u).astype("f"),
            "prior": np.ones(v, dtype="f") * 0.01,
            "intercept": 0.1,
            "scale": ReferenceScale(1.0, 0.3, 0.5),
            "signed": [
                {
                    "state": model.state_dict(),
                    "mean": np.zeros(v),
                    "scale": np.ones(v),
                    "head_ratio": 1.0,
                }
            ],
        }
        rep = SimpleNamespace(
            donor=connection,
            relation=lambda x, flag: x["seq"],
            protein=lambda x: np.stack([x, x], axis=1),
        )
        ranking = SimpleNamespace(
            fit=SimpleNamespace(rep=rep, donor_response=connection)
        )
        e = rng.random((3, 3)).astype("f")

        def compile_rows(ix, allow=False):
            sub = {k: x[ix] for k, x in views.items()}
            block = SimpleNamespace(
                esm=e[ix], links=sub, overlap=np.full(len(ix), allow)
            )
            return from_external(ranking, block, sub, **params)

        many = compile_rows([0, 1, 2])
        one = compile_rows([1])
        np.testing.assert_allclose(many.exposure[[1]], one.exposure, atol=5.0e-6)
        np.testing.assert_allclose(
            many.heads.response_link[[1]], one.heads.response_link, atol=5.0e-6
        )
        np.testing.assert_allclose(
            many.heads.launch[[1]], one.heads.launch, atol=5.0e-6
        )
        with self.assertRaises(ValueError):
            compile_rows([1], True)
