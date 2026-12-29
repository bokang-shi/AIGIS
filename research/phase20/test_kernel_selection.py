"""Operator and numerical checks for the guarded selectivity option."""
from importlib.util import find_spec
import unittest

from .interface import INDEPENDENT, JOINT, digest, encode
from .direct import DirectRequest, KernelRequest, deliver_rows, check_profile


class Objectives(unittest.TestCase):
    @unittest.skipUnless(find_spec("rdkit"), "Requires RDKit")
    def test_explicit_selection(self):
        for mode in (INDEPENDENT, JOINT):
            payload = dict(mode=mode, coverage="established", objective="selective",
                           response=False, queries=[dict(query_id="a", smiles="CO"), dict(query_id="b", smiles="CN")])
            req = KernelRequest.parse(payload)
            check_profile(req, kernel=True)
            self.assertEqual(req.raw_sha256, digest(encode(payload)))
            if mode == JOINT:
                with self.assertRaises(ValueError):
                    check_profile(req)
                with self.assertRaises(ValueError):
                    DirectRequest.parse(payload)
            body = deliver_rows(req, [0], [list(range(10))], {i: f"P{i:05d}" for i in range(10)},
                                dict(voters=1 if mode == JOINT else None, procedure="candidate-kernel"))
            self.assertEqual(body["objective"], "selective")
            self.assertEqual(body["results"][0]["applied"], "kernel_residual_selective")

    @unittest.skipUnless(find_spec("numpy") and find_spec("scipy"), "Requires NumPy and SciPy")
    def test_replacement_with_a_library_nomination(self):
        import numpy as np
        from .selective_kernel import adjust
        targets = np.arange(2117, dtype="i2")
        features = np.zeros((2, 5, 256), dtype="u1")
        offers = np.tile(targets[:112], (2, 1))
        scores = -offers.astype("f8") * .1
        decision = offers[:, :10].copy()
        decision[0, 0] = 901
        decision[0, 4] = 902

        class Lookup:
            def similarities(self, fp, mask):
                np.testing.assert_array_equal(mask.sum(1), 48)
                weak = np.zeros_like(mask, dtype="f")
                weak[:, [0, 901, 902]] = 1
                return np.zeros_like(weak), weak

        result = adjust(targets, features, offers, scores, decision, Lookup())
        np.testing.assert_array_equal(result[:, :3], decision[:, :3])
        self.assertNotIn(902, result[0])
        self.assertIn(0, set(result[1]))
        np.testing.assert_array_equal(result[1], decision[1])
        decision[0, -1] = 901
        with self.assertRaises(ValueError):
            adjust(targets, features, offers, scores, decision, Lookup())

    @unittest.skipUnless(find_spec("rdkit"), "Requires RDKit")
    def test_collection_limits_apply_to_the_installed_encoder(self):
        def library(n, objective="balanced"):
            return dict(mode=JOINT, coverage="established", objective=objective,
                        response=False, queries=[dict(query_id=f"m{i}", smiles="CO" if i % 2 else "CN") for i in range(n)])

        self.assertEqual(DirectRequest.parse(library(160)).size, 160)
        with self.assertRaisesRegex(ValueError, "160"):
            DirectRequest.parse(library(161))
        for objective in ("balanced", "selective"):
            self.assertEqual(KernelRequest.parse(library(512, objective)).size, 512)
            with self.assertRaisesRegex(ValueError, "512"):
                KernelRequest.parse(library(513, objective))

    def test_wide_fixture_provenance(self):
        import hashlib
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parent
        proof = json.loads((root / "joint" / "wide_checks.json").read_bytes())
        self.assertFalse(proof["labels"])
        self.assertTrue(proof["inputs_repeated"])
        for name, expected in proof["implementation"].items():
            data = (root / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
        small, wide = (proof["cases"][k] for k in ("small", "wide"))
        self.assertEqual((wide["inputs"], wide["issued"], wide["blocked"]), (512, 327, 185))
        self.assertEqual(wide["slots"], wide["response_margins"])
        self.assertEqual(wide["slots"], 10 * wide["issued"])
        for key in ("operation", "mode", "voters", "positions_sha256"):
            self.assertEqual(small[key], wide[key])


if __name__ == "__main__":
    unittest.main()
