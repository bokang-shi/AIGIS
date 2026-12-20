"""Synthetic invariance tests for the optional adaptive assignment rule."""

import unittest

try:
    import torch
    from aigis.phase16.donor_attention import (
        DonorAttention,
        apply_attention,
        fit_preference,
        panel_covariates,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Optional torch package unavailable")
class TestAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(448)
        self.x = torch.randn(11, 46)
        self.b = torch.randn(11, 2)
        self.logit = torch.randn(11)
        self.scales = torch.tensor([0.07, 0.006])
        self.fields = []
        for measured, width in [(True, 23), (False, 39)]:
            profile = torch.rand(11, width, 2) * 0.65
            counts = torch.randint(5, (width, 2))
            relationships = torch.randn(3, 11, width) * 0.1
            self.fields.append(
                panel_covariates(profile, counts, *relationships, measured)
            )
        self.net = DonorAttention(46)

    def test_zero_reconstructs_gate(self):
        q, _ = self.net(self.x, self.b, self.logit, self.fields, self.scales)
        p = self.logit.sigmoid()
        torch.testing.assert_close(q, p * self.b[:, 0] + (1 - p) * self.b[:, 1])
        q.mean().backward()
        self.assertGreater(self.net.last.weight.grad.abs().sum().item(), 0.0)

    def test_invariant_to_joint_axis_permutation(self):
        with torch.no_grad():
            self.net.last.weight.normal_(std=0.1)
            q, _ = self.net(self.x, self.b, self.logit, self.fields, self.scales)
            fields = []
            for e, v, k in self.fields:
                p = torch.randperm(e.shape[1])
                fields.append((e[:, p], v[:, p], k[:, p]))
            q1, _ = self.net(self.x, self.b, self.logit, fields, self.scales)
            torch.testing.assert_close(q, q1, atol=1.0e-5, rtol=1.0e-5)
            small = [tuple(t[:4] for t in rec) for rec in fields]
            q2, _ = self.net(self.x[:4], self.b[:4], self.logit[:4], small, self.scales)
            torch.testing.assert_close(q[:4], q2, atol=1.0e-5, rtol=1.0e-5)

    def test_fitting_and_application(self):
        args = (self.x, self.b, self.logit, self.scales)
        idx = torch.arange(11)
        with torch.enable_grad():
            net, mu, sd = fit_preference(
                args,
                self.fields,
                idx.numpy() % 2,
                idx.numpy() // 3,
                idx.numpy() % 3,
                steps=2,
            )
        with torch.no_grad():
            x = apply_attention(net, args, self.fields, mu, sd)
            y = apply_attention(net, args, self.fields, mu, sd, batch=4)
            self.assertTrue(torch.isfinite(x).all())
            torch.testing.assert_close(x, y, atol=1.0e-5, rtol=1.0e-5)

    def test_linear_control(self):
        args = (self.x, self.b, self.logit, self.scales)
        idx = torch.arange(11)
        net, mu, sd = fit_preference(
            args,
            self.fields,
            idx.numpy() % 2,
            idx.numpy() // 3,
            idx.numpy() % 3,
            steps=2,
            hidden=0,
            population=0.65,
            preference=0.20,
            penalty=0.035,
        )
        self.assertEqual(sum(p.numel() for p in net.parameters()), 16 * 47)
        self.assertTrue(
            torch.isfinite(apply_attention(net, args, self.fields, mu, sd)).all()
        )
