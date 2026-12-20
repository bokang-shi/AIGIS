"""Generated-data tests for chemistry, supervised geometry and the entire array bridge."""

import os
import unittest
from importlib.util import find_spec

if any(find_spec(dependency) is None for dependency in ["numpy", "scipy", "torch"]):
    raise unittest.SkipTest("Optional dependencies for the ligand suite are unavailable.")

import numpy as np
import torch
from scipy.sparse import csr_matrix

from aigis.phase17.ligands.fitting import encoders
from aigis.phase17.ligands.fitting.molecular import criterion, recipe, target_weights
from aigis.phase17.ligands.fitting.pipeline import (
    Engine,
    Libraries,
    Measured,
    References,
    fit_rankers,
)
from aigis.phase17.ligands.fitting.search import Scanner, counts

LIBRARY = os.getenv("SEARCH17_LIBRARY")
LIBS = [
    os.getenv(k)
    for k in (
        "SEARCH17_LIBRARY",
        "GRAM17_LIBRARY",
        "PROJECTION17_LIBRARY",
        "RESPONSE17_LIBRARY",
    )
]


def synthetic():
    rng = np.random.default_rng(62085)
    bits = rng.integers(0, 256, (575, 5, 256), dtype="u1")
    labels = np.zeros((575, 300), "f")
    q = np.arange(len(labels))
    labels[q, q % 300] = 1.0
    labels[:300] = np.maximum(labels[:300], rng.random((300, 300)) < 0.035)
    return rng, bits, csr_matrix(labels)


class StaticTests(unittest.TestCase):
    @unittest.skipUnless(LIBRARY, "set SEARCH17_LIBRARY")
    def test_windows(self):
        rng, fp, y = synthetic()
        query = rng.integers(0, 256, (3, 5, 256), dtype="u1")
        query[0] = fp[3]
        scanner = Scanner(LIBRARY, fp)
        expected = np.array([2.0 * counts(q & fp) / (counts(q) + counts(fp)) for q in query])
        average = expected.mean(-1)
        direct = scanner.core(query, 96)
        np.testing.assert_allclose(
            direct["sim"], np.sort(average, 1)[:, ::-1][:, :96], atol=1.0e-6
        )
        np.testing.assert_allclose(
            direct["simother"][:, 0],
            np.sort(expected[:, :, 0], 1)[:, ::-1][:, :32],
            atol=1.0e-6,
        )
        self.assertEqual(direct["index"][0, 0], 3)
        masked = scanner.supplementary(query, lambda i, ix: ix == 3)
        self.assertFalse((masked["index"] == 3).any() or (masked["other"] == 3).any())
        data = scanner.catalogue(query, y)
        for t in [0, 39, 47, 55, 224, 299]:
            idx = y[:, t].nonzero()[0]
            np.testing.assert_allclose(data[:, t, 0], average[:, idx].max(1), atol=1.0e-6)
        with self.assertRaises(ValueError):
            scanner.core(query[:, :, :-2], 96)

    def test_metric_and_lookup(self):
        rng, fp, y = synthetic()
        x = rng.standard_normal((len(fp), 32)).astype("f")
        x[4] = 0.0
        mu, sd = encoders.moments(x.__getitem__, len(fp))
        np.testing.assert_allclose(mu, x[(x != 0).any(1)].mean(0), atol=1.0e-6)
        axis = encoders.series_groups(
            np.arange(len(x)).astype(str), (np.arange(len(x)) // 3).astype(str)
        )
        p = encoders.projection("text", x.__getitem__, y, axis, mu, sd)
        self.assertEqual(p.shape[0], 32)
        self.assertGreater(p.shape[1], 0)
        near = encoders.partial(x[:5], x.__getitem__, np.diff(y.indptr), mu, sd, block=50)
        self.assertFalse(near["valid"][4])
        np.testing.assert_array_equal(near["all_i"][:4, 0], np.arange(4))
        self.assertFalse((near["all_i"] == 4).any())

    def test_other_positives_do_not_compete(self):
        cfg = recipe("set")
        z = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
        i, j, d = torch.tensor([0, 0]), torch.tensor([0, 1]), torch.tensor([2])
        w = target_weights(cfg, torch.tensor([1.0, 1.0, 0.0, 0.0]))
        actual = criterion(z, cfg, i, j, d, w)
        other = torch.logsumexp(z[0, 2:], dim=0)
        expected = torch.nn.functional.softplus(other - z[0, :2] + 0.58).sum() * 2.0 ** (-0.39)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue((z.grad[0, :2] < 0).all() and (z.grad[0, 2:] > 0).all())

    @unittest.skipUnless(all(LIBS), "build and export all four native libraries")
    @unittest.skipUnless(find_spec("lightgbm") is not None, "LightGBM is optional")
    def test_full_calibration_and_inference(self):
        torch.set_num_threads(1)
        torch.manual_seed(713)
        rng, fp, y = synthetic()
        targets = y.shape[1]
        rows = len(fp)
        q = 16
        series = np.arange(rows) // 2
        matrices = {
            k: np.zeros((20, 20), "f")
            for k in ("seq", "family", "mf", "pathway", "physical", "esm")
        }
        mapping = np.arange(targets, dtype="i4")
        mapping[mapping >= 20] = -1
        bank = {
            k: rng.standard_normal((rows, dim)).astype("f")
            for k, dim in [("graph", 16), ("text", 20)]
        }
        read = {k: v.__getitem__ for k, v in bank.items()}
        stats = {k: encoders.moments(read[k], rows) for k in bank}
        transforms = {k: encoders.projection(k, read[k], y, series, *stats[k]) for k in bank}
        query = rng.integers(0, 256, (q + 3, 5, 256), dtype="u1")
        vectors = {
            k: rng.standard_normal((len(query), v.shape[1])).astype("f")
            for k, v in bank.items()
        }
        a = y.toarray()
        weak = csr_matrix(((rng.random(a.shape) < 0.014) & (a == 0)).astype("f"))
        extra = Measured(fp, y, weak)
        ref = References(
            fp, y, series, mapping, matrices, read, stats, transforms, measured=extra
        )

        # Small deterministic molecular logits stand in for externally trained
        # large networks. The real candidate, graph, interaction, three-head
        # and four-profile fits run without imported model states or datasets.
        class Scores(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("matrix", torch.randn(5 * 256, targets))

            def forward(self, bits):
                return ((bits.flatten(1).float() - 127.0) / 4096.0) @ self.matrix

        experts = {key: Scores() for key in ["base", "refwide", "set", "wide"]}
        engine = Engine(ref, experts, Libraries(*LIBS))
        args = engine.prepare(query[:q], {k: v[:q] for k, v in vectors.items()})
        standard = engine.propose(args, fit_profile=True)
        expanded = engine.propose(args)
        self.assertEqual(standard.x.shape, (q, 64, 340))
        self.assertEqual(expanded.x.shape, (q, 64, 401))
        labels = np.zeros((q, targets), "f")
        labels[np.arange(q), standard.ids[:, 0]] = 1.0
        labels[np.arange(q), expanded.ids[:, 3]] = 1.0
        fitted = fit_rankers(expanded, standard, csr_matrix(labels), np.arange(q) % 4)
        order = engine.predict(query[q:], {k: v[q:] for k, v in vectors.items()}, fitted)
        self.assertEqual(order.shape, (3, 10))
        self.assertTrue((np.diff(np.sort(order, axis=1), axis=1) > 0).all())
        self.assertTrue(((order >= 0) & (order < targets)).all())


if __name__ == "__main__":
    unittest.main()
