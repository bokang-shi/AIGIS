"""Compare closed-form set probabilities against all outcomes for small catalogues."""

import itertools
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch")
class PrimaryTest(unittest.TestCase):
    def test_probability_and_ranking(self):
        from aigis.phase17.expected import credits, expected, greedy, improve
        from aigis.phase17.primary import contributions, marginals, set_loglikelihood

        gen = torch.Generator().manual_seed(20)
        for t in (1, 3, 5):
            n = 2

            def random(*shape):
                return torch.randn(*shape, generator=gen, dtype=torch.float64)

            r = random(n, t + 1)
            m = random(n, t + 1, t)
            a = random(n, t + 1, t)
            s, u = credits(r, m, a)
            hit, weak = marginals(r, m, a)
            idx = torch.arange(n)[:, None]
            draft = greedy(s, u, min(t, 3))
            v = improve(draft, s, u)
            self.assertTrue(
                (expected(v, s, u) >= expected(draft, s, u) - 1.0e-10).all()
            )
            den = torch.zeros_like(s)
            pair = torch.zeros_like(u)
            active = torch.zeros_like(s)
            neg = torch.zeros_like(s)
            eap = torch.zeros(n, dtype=s.dtype)
            total = torch.zeros(n, dtype=s.dtype)
            for values in itertools.product(range(3), repeat=t):
                z = torch.tensor(values)[None].expand(n, -1)
                y = z == 1
                mass = set_loglikelihood(r, m, a, y, z == 2).exp()
                total += mass
                active += mass[:, None] * y
                neg += mass[:, None] * (z == 2)
                scale = mass / max(1, values.count(1))
                den += scale[:, None] * y
                pair += scale[:, None, None] * (y[:, :, None] & y[:, None])
                h = y[idx, v].double()
                eap += scale * (h * h.cumsum(1) / torch.arange(1, v.shape[1] + 1)).sum(
                    1
                )
            pair.diagonal(dim1=1, dim2=2).fill_(0.0)
            for pred, observed in [
                (total, torch.ones_like(total)),
                (hit, active),
                (weak, neg),
                (s, den),
                (contributions(r, m, a), den),
                (u, pair),
                (expected(v, s, u), eap),
            ]:
                torch.testing.assert_close(pred, observed, rtol=0, atol=1.0e-11)

    def test_gradient_and_missing(self):
        from aigis.phase17.primary import RootModel, criterion, render

        names = ["display", "incumbent", "m_multiview_contrast", "m_potency"]
        model = RootModel(names, 8)
        fields = torch.randn(4, 12, 4)
        model.calibrate(fields)
        x = model(fields, torch.randn(4, 12, 12, 8))
        y = torch.zeros((4, 12), dtype=torch.bool)
        w = torch.zeros_like(y)
        y[0, 1:4] = True
        w[0, 4] = True
        w[1, :] = True
        y[2, :] = True
        loss = criterion(x, y, w).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        z = render(x).detach().numpy()
        self.assertTrue(np.all(z[:, :, 0] + z[:, :, 1] <= 1.00001))
        np.testing.assert_allclose(z[:, :, 2].sum(1), z[:, :, 3].sum(1), atol=1e-5)

    def test_state_boundaries(self):
        from aigis.phase17.expected import credits, improve

        with self.assertRaises(ValueError):
            credits(torch.zeros(1, 3), torch.zeros(1, 2, 2), torch.zeros(1, 2, 2))
        with self.assertRaises(ValueError):
            improve(torch.tensor([[1, 1]]), torch.ones(1, 2), torch.ones(1, 2, 2))


class PrimaryCalibration(unittest.TestCase):
    def test_location(self):
        from aigis.phase17.competition import reconcile

        predicted = np.arange(48, dtype="f")[None]
        pool = np.arange(16)[None]
        z = np.full((1, 16, 5), 0.125, dtype="f")
        z[:, 3, 2] = 0.5
        for recipe in ("credit", "response"):
            x = reconcile(predicted, pool, z, recipe)
            y = reconcile(predicted + 3, pool, z, recipe)
            np.testing.assert_allclose(x, y - 3, atol=2.0e-6)
            np.testing.assert_array_equal(predicted[:, 16:], x[:, 16:])
            quiet = reconcile(predicted, pool, z * 0.5, recipe)
            np.testing.assert_allclose(x, quiet, atol=2.0e-6)
        self.assertGreater(reconcile(predicted, pool, z, "credit")[0, 3], x[0, 3])
        with self.assertRaises(ValueError):
            reconcile(predicted, pool, z, "external")

    @unittest.skipUnless(torch is not None, "requires PyTorch")
    def test_train_predict(self):
        import tempfile
        from pathlib import Path

        from aigis.phase17.primary import Primary, render
        from research.phase17.primary import config, fit_simple, tensors

        rng = np.random.default_rng(39)
        names = ["display", "incumbent", "m_multiview_contrast", "m_potency"]
        a = {name: rng.normal(size=(36, 12)).astype("f") for name in names}
        target = np.tile(np.arange(12), (36, 1))
        z = rng.integers(0, 5, target.shape)
        names, d, wt = tensors(
            a, z == 0, z == 1, target, np.arange(len(target)) // 2, "cpu"
        )
        c = config("base_217")
        c.update(batch=8, epochs=3)
        net, curve = fit_simple("toy", d, None, wt, names, c)
        self.assertTrue(np.isfinite(curve).all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fit.pt"
            torch.save(
                {
                    "weights": net.state_dict(),
                    "config": c,
                    "fit_loss": curve,
                    "names": names,
                    "fold": 1,
                },
                path,
            )
            with self.assertRaises(ValueError):
                Primary.load(path, device="cpu", expected_fold=0)
            loaded = Primary.load(path, device="cpu", expected_fold=1)
            posterior = loaded.score(a, target, block=7)
            expected = render(net.eval()(d[0], None)).detach().numpy()
            np.testing.assert_allclose(posterior, expected, atol=2.0e-6)
