"""Generated-data checks for fresh mixed-catalogue learning and exact restart."""

import io
import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ("torch", "numpy", "scipy")):
    raise unittest.SkipTest("Optional multi-view dependencies unavailable.")

import numpy as np
import torch
from scipy.sparse import csr_matrix

from aigis.phase16.molecular_views import view_settings
from aigis.phase17.ligands.view_training import (
    CatalogueViews,
    ViewBank,
    ViewRecipe,
    association_loss,
    fit_views,
    profile_weights,
    restore_views,
)


def synthetic():
    gen = torch.Generator().manual_seed(703)
    n = 13
    bits = torch.randint(256, (n, 5, 256), generator=gen, dtype=torch.uint8)
    graph = torch.randn(n, 2048, generator=gen)
    text = torch.randn(n, 768, generator=gen)
    graph[1:4] = 0.0
    text[2:6] = 0.0
    labels = np.zeros((n, 7), dtype="f")
    labels[np.arange(n), np.arange(n) % 6] = 1
    labels[::3, 4] = 1
    groups = np.arange(n) // 3
    c = view_settings()
    c.update(width=32, graph=24, latent=24, token=16, heads=2, mixdepth=1, depth=1)
    return ViewBank(bits, graph, text), csr_matrix(labels), groups, c


class ViewTest(unittest.TestCase):
    def test_criterion(self):
        z = torch.tensor(
            [[1.0, 2.0, 0.1, -4.0], [0.2, 1.0, 0.6, 30.0]], requires_grad=True
        )
        mask = torch.tensor([True, True, True, False])
        i = torch.tensor([0, 0, 1])
        j = torch.tensor([0, 1, 1])
        mass = torch.tensor([[0.2, 0.4], [0.4, 0.1], [0.7, 0.3]])
        recipe = ViewRecipe(reverse=0.25, margin=0.5)
        score = association_loss(z, mask, i, j, mass, recipe)
        soft = torch.nn.functional.softplus
        # Ligand zero has two records. Its sole competitor is target two.
        f = 0.2 * soft(z[0, 2] - z[0, 0] + 0.5) + 0.4 * soft(z[0, 2] - z[0, 1] + 0.5)
        f = f + 0.7 * soft(torch.logaddexp(z[1, 0], z[1, 2]) - z[1, 1] + 0.5)
        # Both ligands have target one. Neither is a reverse competitor there.
        r = 0.4 * soft(z[1, 0] - z[0, 0] + 0.5)
        torch.testing.assert_close(score, (f + 0.25 * r) / 2.5)
        score.backward()
        self.assertTrue((z.grad[i, j] < 0.0).all())
        self.assertTrue((z.grad[:, 3] == 0).all())

    def test_population_weights(self):
        y = csr_matrix(
            np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="f")
        )
        support, w = profile_weights(y, [2, 2, 3, 4], ViewRecipe())
        np.testing.assert_array_equal(support, [True, True, False])
        np.testing.assert_allclose(w.sum(0), [4.0, 4.0])
        self.assertAlmostEqual(w[2, 1] / w[0, 1], np.sqrt(2.0), places=5)
        with self.assertRaises(ValueError):
            profile_weights(y, [3], ViewRecipe())
        with self.assertRaises(ValueError):
            profile_weights(csr_matrix((4, 3)), [0, 1, 2, 3], ViewRecipe())

    def test_masks_and_moments(self):
        bank, _, _, c = synthetic()
        with torch.random.fork_rng(devices=[]):
            model = CatalogueViews(c, 7).eval()
            valid = torch.tensor([True] * 6 + [False])
            model.configure(bank, valid)
            torch.testing.assert_close(model.mu, bank.graph[bank.present].mean(0))
            torch.testing.assert_close(
                model.text_mean, bank.text[bank.available].mean(0)
            )
            torch.testing.assert_close(
                model.text_std, bank.text[bank.available].std(0), atol=1e-6, rtol=1e-5
            )
            scores, _, attention, gate = model(*bank.inputs(slice(None)), details=True)
            self.assertEqual(scores.shape, (13, 7))
            self.assertTrue((attention[~bank.present, 6] == 0).all())
            self.assertTrue((attention[~bank.available, 7] == 0).all())
            torch.testing.assert_close(gate.sum(-1), torch.ones(13))
            query = ViewBank(
                bank.packed, torch.zeros_like(bank.graph), torch.zeros_like(bank.text)
            )
            fp = model.predict(bank, slice(None), graph=False, language=False)
            torch.testing.assert_close(fp, model.predict(query, slice(None)))
            self.assertTrue(torch.isneginf(fp[:, 6]).all())
            self.assertTrue(torch.isfinite(fp[:, :6]).all())
            with self.assertRaises(ValueError):
                ViewBank(bank.packed, bank.graph, bank.text * torch.nan)

    def test_training_and_restart(self):
        bank, targets, series, c = synthetic()
        recipe = ViewRecipe(epochs=3, batch=6)
        saved = {}

        def capture(info, state):
            raw = io.BytesIO()
            torch.save(state, raw)
            saved[info["epoch"]] = torch.load(
                io.BytesIO(raw.getvalue()), map_location="cpu", weights_only=True
            )

        with torch.random.fork_rng(devices=[]):
            result = fit_views(
                bank, targets, series, recipe, config=c, progress=capture
            )
            again = fit_views(bank, targets, series, recipe, config=c, restart=saved[1])
            ready = restore_views(saved[3])
            check = result.predict(bank, slice(None))
            for other in (again, ready):
                torch.testing.assert_close(
                    other.predict(bank, slice(None)), check, atol=0.0, rtol=0.0
                )
            self.assertNotIn("optimizer", saved[3])
            with self.assertRaises(ValueError):
                fit_views(
                    bank,
                    targets,
                    series,
                    ViewRecipe(epochs=2, batch=6),
                    config=c,
                    restart=saved[1],
                )
            direct = fit_views(
                bank,
                targets,
                series,
                ViewRecipe(reverse=0.0, batch=6, epochs=2),
                config=c,
            )
            self.assertTrue(
                torch.isfinite(direct.predict(bank, slice(None))[:, :-1]).all()
            )


if __name__ == "__main__":
    unittest.main()
