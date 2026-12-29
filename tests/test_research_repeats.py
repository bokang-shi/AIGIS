"""Repeated structures must not bypass scientific guardrails or alter the voting population."""
from dataclasses import replace
import secrets
from types import SimpleNamespace as Box
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from aigis.release import cli, installation, repetitions, staging
from aigis.release.contracts import parse
from research.phase20.interface import JOINT


def request(words):
    return parse(dict(mode=JOINT, objective="selective", coverage="established", response=False,
                      queries=[dict(query_id=f"q{i}", smiles=s) for i, s in enumerate(words)]))


def chemistry(n):
    return (np.zeros((n, 5, 256), dtype="u1"), np.repeat("raw", n), np.repeat("neutral", n))


class Model:
    """A plain object with weak references, as used by the resident model."""


class Repetition(unittest.TestCase):
    def test_requires_a_separate_operator_choice(self):
        parser = cli.parser()
        for cmd in (["batch", "series", "one.json", "--installation", "cpu.json"],
                    ["serve", "--warm", "--installation", "cpu.json"]):
            self.assertFalse(parser.parse_args(cmd + ["--accelerated"]).reuse_repeats)
            self.assertTrue(parser.parse_args(cmd + ["--accelerated", "--reuse-repeats"]).reuse_repeats)
        with self.assertRaisesRegex(ValueError, "accelerated"):
            staging.Staging(secrets.token_urlsafe(32), None, reuse_repeats=True)
        with self.assertRaisesRegex(ValueError, "accelerated"):
            staging.serve(None, 8765, reuse_repeats=True)
        with self.assertRaisesRegex(ValueError, "warm"):
            staging.serve(None, 8765, accelerated=True, reuse_repeats=True)
        self.assertIs(installation.repetition_backend(), repetitions)
        with patch.object(installation, "REPETITION_SOURCE", "0" * 64):
            with self.assertRaisesRegex(ValueError, "implementation"):
                installation.repetition_backend()

    def test_preserve_the_chemical_identity_even_with_a_forced_collision(self):
        for a, b in [("CN", "C[NH3+]"), ("CO", "[13CH3]O"), ("C[C@H](O)Cl", "C[C@@H](O)Cl")]:
            q = request([a, b, a, "CCO", "OCC"])
            self.assertNotEqual(q.smiles[0], q.smiles[1])
            self.assertEqual(q.smiles[3], q.smiles[4])
            fp, raw, neutral = chemistry(5)
            fp[3:, 4, 255] = 123
            keys = repetitions._eligible(q.smiles, fp, raw, neutral, np.arange(5))
            first, inverse = repetitions._partition(fp, keys)
            np.testing.assert_array_equal(first, [0, 1, 2, 3])
            np.testing.assert_array_equal(inverse, [0, 1, 2, 3, 3])

    def test_require_all_packed_views_both_keys_and_the_selective_mask(self):
        q = request(["CCO", "OCC", "CCC"])
        for view in range(5):
            fp, raw, neutral = chemistry(3)
            fp[1, view, -1] = 1
            keys = repetitions._eligible(q.smiles, fp, raw, neutral, [0, 1])
            self.assertFalse(keys)
        for side in (0, 1):
            fp, raw, neutral = chemistry(3)
            (raw, neutral)[side][0] = "alt"
            self.assertFalse(repetitions._eligible(q.smiles, fp, raw, neutral, [0, 1]))
        fp, raw, neutral = chemistry(3)
        keys = repetitions._eligible(q.smiles, fp, raw, neutral, [0, 1])
        mask = np.zeros((2, 2117), bool)
        mask[1, 3] = True
        np.testing.assert_array_equal(repetitions._partition(fp[:2], keys, mask)[0], [0, 1])
        with self.assertRaisesRegex(ValueError, "Selective"):
            repetitions._partition(fp[:2], keys, mask[0:1])

    def _model(self, *, refused=False):
        def canonical(raw, neutral, fp, allowed):
            np.testing.assert_array_equal(allowed, [True, False, True, True])
            return np.array([1, 0, 1, 2]), allowed.copy(), np.array([0, 3])

        def issue(fp, raw, neutral, clear, **options):
            self.assertEqual(len(fp), 2)
            self.assertTrue(clear.all())
            return Box(use=np.array([not refused, True]), positions=np.array([0, 1]),
                       head={"a": np.array([7, 3])}, posterior=np.array([11, 8]))

        from aigis.release.acceleration import _Resident
        m = Model()
        m.primary = object.__new__(_Resident)
        m.primary.average = lambda z: (np.arange(len(z)), 4)
        m.scanner = Box(similarities=lambda z, mask: (np.arange(len(z)), np.arange(len(z))))
        m.molecule = Box(scanner=Box(authorize=lambda z, clear: clear.copy()), offer=issue)
        m.app = Box(origin=Box(aliases=Box(canonical=canonical)))
        return m

    def test_original_positions_overlap_and_owner_ids_survive(self):
        q = request(["CCO", "CCN", "OCC", "CCC"])
        fp, raw, neutral = chemistry(4)
        fp[3, 4, -1] = 1
        model = self._model()
        original = model.molecule.offer
        view = repetitions.prepare(model, q)
        packet = view.molecule.offer(fp, raw, neutral, np.array([True, False, True, True]))
        self.assertIs(model.molecule.offer, original)
        np.testing.assert_array_equal(packet.owner, [1, 0, 1, 2])
        np.testing.assert_array_equal(packet.representatives, [0, 3])
        np.testing.assert_array_equal(packet.positions, [0, 2, 3])
        np.testing.assert_array_equal(packet.posterior, [11, 11, 8])
        np.testing.assert_array_equal(packet.head["a"], [7, 7, 3])
        np.testing.assert_array_equal(view.primary.average(packet.fp)[0], [0, 0, 1])
        active, weak = view.scanner.similarities(packet.fp, np.zeros((3, 2117), bool))
        np.testing.assert_array_equal(active, [0, 0, 1])
        np.testing.assert_array_equal(weak, [0, 0, 1])
        transient = weakref.ref(view)
        del view
        self.assertIsNone(transient())
        np.testing.assert_array_equal(model.primary.average(packet.fp)[0], [0, 1, 2])

    def test_changed_clearance_is_an_error(self):
        q = request(["CCO", "CCN", "OCC", "CCC"])
        fp, raw, neutral = chemistry(4)
        fp[3, 1, -1] = 2
        view = repetitions.prepare(self._model(refused=True), q)
        with self.assertRaisesRegex(ValueError, "clearance changed"):
            view.molecule.offer(fp, raw, neutral, np.array([True, False, True, True]))

    def test_all_unique_preserves_the_exact_original_worker(self):
        m = self._model()
        q = request(["CCO", "CCN", "CCC"])
        self.assertIs(repetitions.prepare(m, q), m)
        with self.assertRaisesRegex(ValueError, "accelerated"):
            repetitions.prepare(m, replace(q, response=True))
        with self.assertRaisesRegex(ValueError, "accelerated"):
            repetitions.prepare(Box(primary=object()), q)


if __name__ == "__main__":
    unittest.main()
