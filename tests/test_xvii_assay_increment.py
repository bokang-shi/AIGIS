import unittest

import numpy as np

from aigis.phase17.protein.assay_context import AssayBank, mixture

try:
    import torch
except ImportError:
    torch = None
else:
    from aigis.phase17.protein.assay_increment import (
        AssayCorrection,
        ReceiverHeads,
        ReferenceMoments,
    )
    from aigis.phase17.protein.assay_objective import ConditionalStudy


@unittest.skipIf(torch is None, "Optional fitting requires torch.")
class CalibrationTest(unittest.TestCase):
    def test_streaming_and_floor(self):
        x = np.array([[0.0, 3.0], [2.0, 3.0]], dtype=np.float32)
        moments = ReferenceMoments.estimate([x[:1], x[1:]], count=2)
        np.testing.assert_array_equal(moments.mean, [1.0, 3.0])
        np.testing.assert_allclose(moments.sd, [1.0, np.sqrt(0.00025)])
        y = moments.apply(np.zeros_like(x), [[2.0, 4.0], [0.0, 0.0]])
        np.testing.assert_allclose(y, [[0.6, 1.8], [-0.6, -1.8]])
        z = moments.apply(x, x, method="centred")
        np.testing.assert_allclose(z, [[-0.8, 3.0], [2.8, 3.0]])
        with self.assertRaises(ValueError):
            ReferenceMoments.estimate([x])

    def test_fixed_inference(self):
        q = np.eye(2, dtype=np.float32)
        bank = AssayBank(
            mixture(q, q, q),
            [0, 1, 0, 1],
            [0, 0, 1, 1],
            [7, 7, 8, 8],
            [1, 1, 0, 0],
            [1, 0, 0, 1],
            [7.0, 5.0, 5.0, 7.0],
        )
        heads = ReceiverHeads(q, q, q, q, np.zeros(2), q)
        x = heads.features(bank, q, q, q)
        names = list(x)
        records = {}
        for mode in ("moments", "full"):
            model = ConditionalStudy(names, mode)
            if mode == "full":
                with torch.no_grad():
                    model.response_coef[3] = 1.0
            records[mode] = [
                {
                    "names": names,
                    "mean": np.zeros(len(names)),
                    "sd": np.ones(len(names)),
                    "mode": mode,
                    "weights": model.state_dict(),
                }
            ]
        fit = AssayCorrection(records)
        delta = fit.difference(x)
        np.testing.assert_allclose(delta, x["activity"], atol=1.0e-6)
        moments = ReferenceMoments.estimate([delta], count=2)
        y = fit.predict(np.zeros_like(q), moments, bank, heads, q, q, q)
        np.testing.assert_allclose(y, [[0.6, -0.6], [-0.6, 0.6]], atol=1.0e-6)
        first = fit.predict(q[0:1] * 0.0, moments, bank, heads, q[:1], q[:1], q[:1])
        np.testing.assert_allclose(first, y[:1], atol=1.0e-6)
