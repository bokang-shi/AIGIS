"""Synthetic checks for the optional history-based objective."""
from importlib.util import find_spec
import unittest

from .direct import DirectRequest, check_profile, deliver_rows
from .interface import INDEPENDENT, JOINT, Request, digest, encode

NUMERIC = find_spec("numpy") is not None and find_spec("scipy") is not None


class Profiles(unittest.TestCase):
    def test_selective_requires_explicit_route(self):
        payload = dict(mode=JOINT, coverage="established", objective="selective",
                       response=False, queries=[dict(query_id="a", smiles="CO")])
        for trial in (payload, dict(payload, mode=INDEPENDENT, coverage="reviewed")):
            with self.assertRaises(ValueError):
                DirectRequest.parse(trial)
        with self.assertRaises(ValueError):
            Request.parse(dict(payload, mode=INDEPENDENT))

    @unittest.skipUnless(find_spec("rdkit"), "Requires RDKit")
    def test_record_objective_and_input(self):
        payload = dict(mode=INDEPENDENT, coverage="established", objective="selective",
                       response=False, queries=[dict(query_id="a", smiles="CO")])
        req = DirectRequest.parse(payload)
        check_profile(req)
        self.assertEqual(req.route, "historical_neighbours")
        self.assertEqual(req.raw_sha256, digest(encode(payload)))
        mapping = {t: f"Q{t:05d}" for t in range(10)}
        body = deliver_rows(req, [0], [list(mapping)], mapping, {"voters": None})
        self.assertEqual(body["results"][0]["applied"], req.route)
        baseline = DirectRequest.parse(dict(payload, objective="balanced"))
        self.assertNotEqual(baseline.raw_sha256, req.raw_sha256)
        check_profile(baseline)


@unittest.skipUnless(NUMERIC, "Requires NumPy and SciPy")
class ExactSearch(unittest.TestCase):
    def test_full_and_partial_scans_agree(self):
        import numpy as np
        from . import selectivity as target

        rng = np.random.default_rng(904)
        for length in (10, 32, 77, 2117):
            values = rng.normal(size=(12, length, 4))
            signal = target.weights(values, ("consensus", "unused", "protein", "direct"))
            np.testing.assert_allclose(signal.sum(axis=1, dtype=float), 1, atol=1e-6)
            a, w = rng.random((2, 12, length), dtype="f")
            expected = target.combine(signal, a, w)
            upper = target.ordered(signal[:, :, 1])[:, :3]
            expected[np.arange(len(a))[:, None], upper] = [4, 3, 2]
            order, audit = target.select(signal, lambda mask: (a * mask, w * mask))
            np.testing.assert_array_equal(order, target.ordered(expected))
            self.assertLessEqual(audit["initial"] + audit["additional"], a.size)

    def test_unseen_target_can_win_and_ties_are_stable(self):
        import numpy as np
        from . import selectivity as target

        signal = np.ones((1, 42, 3), dtype="f") / 42
        a, w = np.zeros((2, 1, 42), dtype="f")
        w[:, :40] = 1
        order, audit = target.select(signal, lambda mask: (a * mask, w * mask))
        self.assertEqual(order[0].tolist(), [0, 1, 2, 40, 41, 3, 4, 5, 6, 7])
        self.assertEqual(audit, dict(initial=32, additional=10))

    def test_bad_inputs(self):
        import numpy as np
        from . import selectivity as target

        signal = np.ones((2, 33, 3)) / 33
        with self.assertRaises(ValueError):
            target.weights(signal, ("protein", "direct", "direct"))
        with self.assertRaises(ValueError):
            target.select(signal[:, :9], None)
        with self.assertRaises(ValueError):
            target.select(signal, lambda m: (m.astype(float), np.full(m.shape, np.nan)))
