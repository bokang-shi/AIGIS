"""Algebra, no-label API and permutation controls for profile mixtures."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Optional PyTorch extension") from exc
from aigis.phase16.profile_sets import ProfileMixture, likelihood, marginal, objective


class TestProfileMixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(132)

    def test_single_state_identity(self):
        labels = torch.randint(0, 2, (9, 20)).float()
        scores = torch.randn(9, 20)
        states = scores.unsqueeze(2).expand(-1, -1, 8)
        weights = torch.randn(9, 8).log_softmax(1)
        visible = torch.rand_like(labels) < 0.6
        a, b, c, pred = likelihood(labels, states, weights, visible)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(b, c)
        torch.testing.assert_close(scores, pred, atol=1.0e-5, rtol=1.0e-5)

    def test_paired_states(self):
        # With equal priors, the marginals are 1/2 and p(1,1) = .41.
        # The conditional chance of agreement is .82 in either direction.
        scores = torch.logit(torch.tensor([[[0.9, 0.1], [0.9, 0.1]]]))
        weights = torch.log(torch.tensor([[0.5, 0.5]]))
        labels = torch.ones(1, 2)
        deltas = torch.tensor([[True, False]])
        a, b, c, pred = likelihood(labels, scores, weights, deltas)
        torch.testing.assert_close(a, -torch.log(torch.tensor([0.25])))
        torch.testing.assert_close(b, -torch.log(torch.tensor([0.41])))
        torch.testing.assert_close(c, -2.0 * torch.log(torch.tensor([0.82])))
        torch.testing.assert_close(pred, torch.zeros_like(labels))
        torch.testing.assert_close(c, likelihood(labels, scores, weights, ~deltas)[2])

    def test_equivariance(self):
        model = ProfileMixture().eval()
        n, k, w = 3, 64, 176
        x = torch.randn(n, k, 88)
        prior = torch.randn(n, k)
        raw = torch.randn(n, w, 12)
        active = (torch.rand(n, w, k) < 0.06).float()
        weak = (1.0 - active) * (torch.rand(n, w, k) < 0.1).float()
        available = torch.ones(n, w).bool()
        with torch.no_grad():
            order = torch.randperm(k)
            s, a = model(x, prior, raw, available, active, weak)
            v, b = model(
                x[:, order],
                prior[:, order],
                raw,
                available,
                active[:, :, order],
                weak[:, :, order],
            )
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(s[:, order], v)
            torch.testing.assert_close(marginal(s, a)[:, order], marginal(v, b))

    def test_finite_gradients(self):
        states = torch.randn(7, 64, 8, requires_grad=True)
        y = (torch.rand(7, 64) > 0.85).float()
        y[0, :] = 0.0
        y[1, :] = 1.0
        w = torch.randn(7, 8, requires_grad=True)
        m = torch.rand_like(y) > 0.5
        for mode in ("marginal", "whole", "conditional", "combined"):
            loss = objective(y, states, w.log_softmax(1), m, mode)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(states.grad).all())
            self.assertTrue(torch.isfinite(w.grad).all())


if __name__ == "__main__":
    unittest.main()
