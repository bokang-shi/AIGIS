import unittest
from importlib.util import find_spec

import numpy as np
from scipy.sparse import csr_matrix

from aigis.phase17.memory import decide, prior, search, support
from aigis.phase17.slates import Slate


def make_slate():
    names = [
        "nearest",
        "simW",
        "simG",
        "count_pos",
        "count_neg",
        "distant_neg",
        "distant_pos",
        "local_pos",
        "prior",
        "initial",
        "anchor",
        "order",
        "mol_extension",
    ]
    values = np.zeros((2, 18, len(names)), dtype="f")
    f = Slate(np.tile(np.arange(18), (2, 1)), tuple(names), values)
    for k in ("prior", "order", "anchor", "initial"):
        f.field(k)[:] = np.linspace(1, -1, 18)
    f.field("simW")[:] = 0.2
    f.field("simG")[:] = 0.3
    f.field("nearest")[:] = 0.64
    f.field("count_pos")[:, 3] = 1.0
    f.field("distant_pos")[:, 3] = 1.0
    f.field("local_pos")[:, 3] = 1.0
    f.field("mol_extension")[:, -1] = 1.0
    return f


class MemoryTest(unittest.TestCase):
    def test_anchored_replay(self):
        from types import SimpleNamespace

        from aigis.phase17.anchored import anchor_votes, live_witness

        s = make_slate()
        values = np.concatenate(
            (np.tile(s.x, (1, 4, 1)), np.zeros((2, 72, 1), "f")), axis=-1
        )
        values[:, :, s.names.index("anchor")] = np.linspace(4, -4, 72)
        s = Slate(
            np.broadcast_to(np.arange(72), (2, 72)).copy(),
            s.names + ("mol_condensed",),
            values,
        )
        s.ids[:, 44:46] = -1
        h = {
            k: np.zeros((2, 72), "f")
            for k in ("active", "observed", "conditional", "weak", "residual", "rank")
        }
        empty = np.zeros_like(h["active"])
        report = empty.copy()
        report[0, 8] = 1.0
        evidence = (report, empty)
        probs = np.array([0.11, 0.69])
        archive = np.random.default_rng(175).normal(size=(2, 46, 2)).astype("f")
        a, b = anchor_votes(s, probs, h, evidence, evidence, archive)
        m, n = anchor_votes(s, probs, h, (empty, empty), (empty, empty), archive)
        self.assertGreater(a[0, 8], m[0, 8])
        self.assertGreater(b[0, 8], n[0, 8])
        np.testing.assert_array_equal(a[1], m[1])
        np.testing.assert_array_equal(b[1], n[1])
        with self.assertRaises(ValueError):
            anchor_votes(s, probs, h, evidence, evidence, archive[:, :31])
        with self.assertRaises(ValueError):
            live_witness(SimpleNamespace(fold=np.array([1])), s, None)

    def test_gated_evidence(self):
        s = make_slate()
        x, _y, a = prior(s, np.array([0.0, 0.7]))
        self.assertTrue(np.all(x[:, 3] > x[:, 0]))
        np.testing.assert_allclose(x[:, 4], s.field("prior")[:, 4])
        self.assertGreater(a[0, 1], a[1, 1])
        self.assertGreater(a[1, 3], a[1, 1])
        with self.assertRaises(ValueError):
            prior(s, np.ones(2) * 1.2)

    def test_admission(self):
        s = make_slate()
        h = {
            k: np.zeros((2, 18), dtype="f")
            for k in ("active", "observed", "conditional", "weak", "residual", "rank")
        }
        labels = np.zeros_like(h["active"])
        study = labels.copy()
        labels[1, 5] = 3.0
        study[0, 2] = 2.0
        source = np.array([0.1, 0.5])
        args = (s, source, h, (labels, -labels), (study, study))
        e, p = decide(*args)
        base, order = decide(*args, use_study=False)
        np.testing.assert_array_equal(base, e)
        np.testing.assert_array_equal(order[1], p[1])
        self.assertGreater(p[0, 2], order[0, 2])
        original, _r = decide(*args, use_labels=False)
        self.assertGreater(e[1, 5], original[1, 5])
        np.testing.assert_array_equal(e[0], original[0])

    def test_visibility(self):
        ids = np.arange(28)[None, :]
        sim = np.linspace(0.95, 0.5, 28, dtype="f")[None, :]
        present = csr_matrix((np.ones(2), ([0, 5], [2, 3])), shape=(28, 8))
        neg = csr_matrix((np.ones(1), ([1], [4])), shape=(28, 8))
        x, y = support(ids, sim, present, neg, np.array([[2, 4, 3, -1]]))
        self.assertGreater(x[0, 0], x[0, 2])
        self.assertEqual(y[0, 0], 0.0)
        self.assertGreater(y[0, 1], 0.0)
        self.assertEqual(x[0, 3], 0.0)
        with self.assertRaises(ValueError):
            support(ids, sim[:, ::-1], present, neg, np.array([[2]]))

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_independent_search(self):
        import torch

        rng = torch.Generator().manual_seed(7032)
        a = [
            torch.nn.functional.normalize(torch.randn((32, 9), generator=rng), dim=1)
            for _ in range(4)
        ]
        i, v = search([x[:2] for x in a], a)
        ii, vv = search([x[1:2] for x in a], a)
        np.testing.assert_array_equal(i[:, 0], [0, 1])
        np.testing.assert_array_equal(i[1], ii[0])
        np.testing.assert_allclose(v[1], vv[0], atol=1.0e-6)
