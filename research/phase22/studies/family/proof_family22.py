"""Small local smoke test over invented records and homologous blocks."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import assignment_family22 as a
import learn_family22 as learner


def fake_kernel(rng, n, k):
    values = rng.uniform(0.1, 1.0, size=(n, k)).astype('f')
    values /= np.linalg.norm(values, axis=1)[:, None]
    return values @ values.T


def run():
    rng = np.random.default_rng(449193)
    d = rng.integers(0, 126, 1720, dtype='i4')
    t = np.r_[np.tile(np.arange(40), 40), np.repeat(np.arange(40, 48), 15)].astype('i4')
    y = rng.integers(0, 2, 1600, dtype='i1').astype('f')
    g = d // 2
    h = fake_kernel(rng, 48, 16)
    np.fill_diagonal(h, 0.0)
    leads = rng.integers(0, 2**60, size=(3, 48), dtype='i8')
    old = a.TR, a.VA, a.TE
    a.TR, a.VA, a.TE = 1600, 40, 80
    try:
        assignment, views = a.designs(t, leads, h)
    finally:
        a.TR, a.VA, a.TE = old
    assert len(assignment) == 9
    for role in range(3):
        masks = [views[f'{kind}_{role}']['removed']['eligible']['weighted'] for kind in a.KINDS]
        assert masks[1] > masks[0] > masks[2]
        for kind in a.KINDS:
            assert views[f'{kind}_{role}']['omitted_pairs'] == [320] * 5
    rows = learner.scope((d, t, g, y), assignment['apart_0'], 0)
    protein = fake_kernel(rng, 48, 16)
    panel = (
        fake_kernel(rng, 126, 24),
        dict.fromkeys(
            ('sw', 'domain', 'lang', 'bert', 'seq', 'local', 'tetra', 'blend', 'residue', 'context'), protein
        ),
    )
    for value in (panel[0], protein):
        value.setflags(write=False)
    X, names, pins = learner.build(rows, panel, 1)
    assert X.shape == (len(rows[-1]), 685)
    with TemporaryDirectory() as directory:
        home = Path(directory)
        test = 'apart_0_b0'
        values, files = learner.train(X, names, rows, home, test, 1)
        again, loads = learner.train(X, names, rows, home, test, 1)
        np.testing.assert_array_equal(values, again)
        assert files == loads
        candidate = home / (test + '.json')
        parent = home / (test + '.before.json')
        indices = rows[-1][len(rows[3]) :]
        learner.save(parent, dict(definition={}, fields=pins))
        learner.save(candidate.with_suffix('.npz'), dict(index=indices, margins=values))
        learner.save(
            candidate,
            dict(
                definition={},
                before=a.digest(parent),
                output=a.digest(candidate.with_suffix('.npz')),
                margins=a.array_digest(values),
                weights=files,
            ),
        )
        record = learner.receipt(home, test, {}, indices)
        assert len(record['weights']) == 6
        with (home / next(iter(files))).open('ab') as f:
            f.write(b'invalid')
        failed = False
        try:
            learner.receipt(home, test, {}, indices)
        except AssertionError:
            failed = True
        assert failed
    print(
        'PASS matched assignments, complete exclusions, 685 fields, six 180-tree snapshots, exact reload, tamper rejection'
    )


if __name__ == '__main__':
    with learner.threadpool_limits(1):
        run()
