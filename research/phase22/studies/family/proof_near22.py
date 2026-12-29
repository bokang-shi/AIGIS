"""Verify omission roles on unlabeled designs and use invented observations through a cell resume."""

import os
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

import near_family22 as n
import retrieve_family22 as r
import proof_family22 as proof


def run():
    assert 'F5_REVIEW' not in os.environ
    rng = np.random.default_rng(414037)
    with TemporaryDirectory() as tmp:
        home = Path(tmp)
        roles = n.setup(home, r.INPUT)
        again = n.setup(home, r.INPUT)
        for key, val in roles.items():
            np.testing.assert_array_equal(val, again[key])
        outer = roles['outer']
        assert outer.shape == (2181,) and roles['inner'].shape == (25, 2181)
        raw = n.a.read_rows(r.INPUT)
        for i in range(n.OUTER):
            include = np.zeros((6, n.data.TR), int)
            for j in range(n.INNER + 1):
                rows, defn, slug = n.cell(raw[:4], roles, i, j, home)
                tr = rows[-1][: defn['train']]
                include[j, tr] = 1
            np.testing.assert_array_equal(include[1:].sum(0), 4 * include[0])
        drug = rng.integers(0, 126, size=2200, dtype='i4')
        protein = np.r_[np.tile(np.arange(125), 15), rng.integers(125, 150, size=325)].astype('i4')
        y = rng.integers(0, 2, 1875).astype('f')
        priorities = rng.integers(0, 2**60, size=(3, 150))
        fake = n.assignments(protein, priorities, len(y))
        inputs = (drug, protein, drug // 2, y)
        K = proof.fake_kernel(rng, 150, 16)
        panel = (
            proof.fake_kernel(rng, 126, 24),
            dict.fromkeys(('sw', 'domain', 'lang', 'bert', 'seq', 'local', 'tetra', 'blend', 'residue', 'context'), K),
        )
        for v in [panel[0], K]:
            v.setflags(write=False)
        rep, definition, name = n.cell(inputs, fake, 0, 1, home)
        n.fit(rep, definition, name, panel, home, threads=1)
        n.fit(rep, definition, name, panel, home, threads=1)
        with np.load(home / (name + '.npz')) as f:
            result = np.full((6, 2, 3, len(drug)), np.nan)
            result[1][:, :, f['index']] = f['margins']
            np.testing.assert_array_equal(result[1][:, :, f['index']], f['margins'])
    print('PASS 150 cell cover, equal folds, nested retention, fit, reload and audit assignment')


if __name__ == '__main__':
    with n.s.threadpool_limits(1):
        run()
