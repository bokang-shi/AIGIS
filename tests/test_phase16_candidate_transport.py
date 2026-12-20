"""Trainable invariants and synthetic evidence checks."""

import unittest

import numpy as np
from aigis.phase16.transport_inputs import encode_projection, ligand_fields

try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from aigis.phase16.candidate_transport import CandidateTransport, evidence


@unittest.skipIf(torch is None, "Install torch to test the receiver")
class TestCandidateTransport(unittest.TestCase):
    def test_projection(self):
        x = np.array([[0.0, 3.0], [1.0, 3.0], [0.0, 0.0]], np.float32)
        v = encode_projection(x, np.zeros(2), np.ones(2), np.eye(2))
        np.testing.assert_allclose(
            (v @ v.T)[:2, :2],
            [[1.0, 3 / np.sqrt(10.0)], [3 / np.sqrt(10.0), 1.0]],
            atol=1.0e-6,
        )
        self.assertFalse(v[-1].any())

    def test_window_memberships(self):
        ids = np.broadcast_to(np.arange(24), (1, 6, 24))
        scores = np.ones_like(ids, dtype=np.float32)
        scores[:, 2] = -2.0
        support = np.ones((*ids.shape, 3), dtype=bool)
        f, ok, a = ligand_fields(ids, scores, support, np.full(24, 3), np.arange(24))
        self.assertEqual(f.shape, (1, 144, 18))
        self.assertFalse(ok[:, 48:72].any())
        self.assertFalse(a[:, 48:72].any())
        self.assertEqual(int(f[0, 0, 11]), 5)

    def test_denominator(self):
        # The second ligand has no measured association with the first target.
        # It remains in the denominator of the donor softmax.
        q = torch.zeros(1, 1, 2, 1)
        k = torch.zeros(1, 1, 1, 3)
        prior = torch.tensor([1.0, 3.0, 7.0]).log().view(1, 1, 1, -1)
        support = torch.tensor([[[1, 1], [0, 1], [1, 1]]])
        valid = torch.tensor([[True, True, False]])
        masses = evidence(q, k, 0.0, prior, valid, support, torch.zeros(1, 3))
        torch.testing.assert_close(
            masses[0, :, 0].expm1() / 60.0, torch.tensor([0.25, 1.0])
        )
        torch.testing.assert_close(masses[0, :, 3].expm1(), torch.tensor([1.0, 2.0]))

    def test_candidate_symmetry(self):
        torch.manual_seed(511)
        model = CandidateTransport().eval()
        p = torch.rand(2, 7)
        x = torch.rand(2, 7, 88)
        f = torch.rand(2, 144, 18)
        v = torch.rand(2, 144) > 0.25
        y = torch.rand(2, 144, 7) > 0.76
        idx = torch.randperm(7)
        for mode in ["specific", "shared", "frozen", "empty"]:
            a = model(x, p, f, v, y, mode)
            b = model(x[:, idx], p[:, idx], f, v, y[:, :, idx], mode)
            torch.testing.assert_close(a[:, idx], b)
        model.zero_grad(set_to_none=True)
        model(x, p, f, v, y).sum().backward()
        for layer in (model.origins, model.destinations):
            self.assertGreater(
                sum(float(u.grad.abs().sum()) for u in layer.parameters()), 0.0
            )


if __name__ == "__main__":
    unittest.main()
