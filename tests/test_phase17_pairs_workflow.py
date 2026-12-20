"""Small end-to-end example with entirely synthetic data."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None or find_spec("scipy") is None:
    raise unittest.SkipTest("Requires torch and scipy")
else:
    import numpy as np

    from aigis.phase17.pairs.crossfit import episodes
    from aigis.phase17.pairs.donor_roles import DonorRoles
    from aigis.phase17.pairs.paired_predictor import fit, predict
    from aigis.phase17.pairs.transfer import pair_moments


class JointWorkflow(unittest.TestCase):
    def test_oof(self):
        rng = np.random.default_rng(76)
        x, p = (rng.normal(size=(13, 6)) for _ in range(2))
        chem, bio = (a @ a.T / 6 + np.eye(len(a)) for a in (x, p))
        # Last molecule and protein are both unseen during training.
        d, t = np.indices((12, 12)).reshape(2, -1)
        y = (d + t) % 2
        dc, tc = d // 2, t // 2

        def extract(train, query_drug, query_target, *, full=False):
            a, i = np.unique(d[train], return_inverse=True)
            b, j = np.unique(t[train], return_inverse=True)
            donor = DonorRoles(
                i,
                j,
                y[train],
                a // 2,
                b // 2,
                chem[np.ix_(a, a)],
                bio[np.ix_(b, b)],
                correction=full,
            )
            u, v = chem[np.ix_(query_drug, a)], bio[np.ix_(query_target, b)]
            roles = donor.predict(u, v, u)
            ligand = np.stack([u, np.tanh(u), np.abs(u), u * u], axis=2)
            receptor = np.stack([v, v * 0, np.tanh(v), v * v], axis=2)
            moments = pair_moments(ligand, receptor, i, j, y[train])
            return roles, moments

        blocks = np.full(len(y), -1)
        roles = {}
        moments = np.full((len(y), 2, 80), np.nan)
        for episode, (ref, hold) in enumerate(episodes(dc, tc)):
            h, m = extract(ref, d[hold], t[hold])
            blocks[hold] = episode
            for key in h:
                roles.setdefault(key, np.empty(len(y)))[hold] = h[key]
            moments[hold] = m
        state = fit(roles, moments, y, d, t, dc, tc, blocks)
        query = extract(np.arange(len(y)), [12], [12], full=True)
        output = predict(state, *query, components=True)
        self.assertEqual(output["primary"].shape, (1,))
        self.assertTrue(np.isfinite(output["primary"]).all())
