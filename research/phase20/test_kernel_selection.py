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


if __name__ == "__main__":
    unittest.main()
