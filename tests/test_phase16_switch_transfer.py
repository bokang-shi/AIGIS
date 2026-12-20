"""Small deterministic examples using synthetic signals only."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Optional PyTorch extension") from exc
from aigis.phase16.switch_transfer import (
    GraphAttention,
    MeasuredReadout,
    centre_receptor,
    combined_score,
    linear_contribution,
    measured_features,
    residual_interaction,
    switch_margin,
)


class SwitchTest(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(4381)
        self.links = torch.rand(5, 10, 3, generator=gen)
        self.allow = torch.ones(5, 10, dtype=torch.bool)
        self.m = torch.rand(5, 10, 2, generator=gen)
        self.n = torch.randint(1, 17, (5, 10, 2), generator=gen).float()

    def test_mask_and_permutation(self):
        self.allow[:, -1] = False
        c, e = measured_features(self.links, self.allow, self.m, self.n)
        self.assertEqual(tuple(c.shape), (5, 24))
        self.assertEqual(tuple(e.shape), (5, 7, 11))
        self.links[:, -1] = 0.7
        self.m[:, -1] = 100
        self.n[:, -1] = 400
        a, b = measured_features(
            *(x.flip(1) for x in (self.links, self.allow, self.m, self.n))
        )
        torch.testing.assert_close(a, c, atol=2.0e-6, rtol=1.0e-5)
        torch.testing.assert_close(b, e, atol=2.0e-6, rtol=1.0e-5)
        self.n[:, :, 1] = 0
        with self.assertRaises(ValueError):
            measured_features(self.links, self.allow, self.m, self.n)

    def test_conditional_readout(self):
        c, e = measured_features(self.links, self.allow, self.m, self.n)
        readout = MeasuredReadout()
        output = readout(torch.cat((c, c), 1), torch.stack((e, e), 1))
        self.assertEqual(tuple(output.shape), (5,))
        output.square().mean().backward()
        for p in readout.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_graph_starts_at_prior(self):
        f = GraphAttention()
        shape = self.links.shape[:2]
        d = self.m.mean(2)
        e = self.links.mean(2)
        features = torch.cat((self.links, self.m, self.links), 2)
        p = [(e, d, features), (d, e, features)]
        x = torch.zeros((shape[0], 110))
        scores = torch.stack((d.mean(1), e.mean(1)), 1)
        score, delta = f(x, scores, torch.zeros(5), p, torch.ones(2))
        torch.testing.assert_close(score, scores.mean(1))
        self.assertEqual(torch.count_nonzero(delta).item(), 0)

    def test_interaction_vanishes_at_null(self):
        response = self.m[:, :, 0]
        f = residual_interaction(
            response, response, self.links, torch.zeros(10), torch.zeros(5, 10)
        )
        torch.testing.assert_close(f, torch.zeros(5, 5))
        u = linear_contribution(
            f,
            torch.zeros(5),
            torch.ones(5),
            torch.ones(5),
            torch.tensor(0.0),
            torch.tensor(0.6),
        )
        torch.testing.assert_close(u, torch.zeros(5))

    def test_reversal_and_centering(self):
        zero = torch.zeros(4, 3)
        values = torch.tensor([2.0, 1.0, 0.0, 4.0])
        centred = centre_receptor(values, zero)
        torch.testing.assert_close(centred, 2 * values)
        out = combined_score(values, -values, values, zero, zero)
        torch.testing.assert_close(out, values)
        score = switch_margin(*out)
        self.assertEqual(float(score), 5.0)
        protein_bias = torch.tensor([5.0, 20.0, 5.0, 20.0])
        compound_bias = torch.tensor([15.0, 15.0, 8.0, 8.0])
        torch.testing.assert_close(
            switch_margin(*(out + protein_bias + compound_bias)), score
        )
        self.assertEqual(float(switch_margin(*out[[2, 3, 0, 1]])), -5.0)


if __name__ == "__main__":
    unittest.main()
