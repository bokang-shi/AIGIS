"""Verify route coverage, original registration and expansion semantics with invented observations."""

from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import route_family22 as m
import retrieve_family22 as r
import proof_family22 as p


def test():
    report = m.setup(r.ROOT)
    raw = m.a.read_rows(r.INPUT)
    checks = 0
    with np.load(r.ROOT / 'roles.npz') as f, np.load(r.ROOT / 'models.npz') as q:
        roles = {k: f[k] for k in f.files}
        for name in m.s.NAMES:
            assert report['digest'][name] == m.a.array_digest(q[name])
            observed = np.zeros(5)
            for fold in range(5):
                old, _ = m.s.define(raw[:4], roles, name, fold, r.ROOT)
                rows, ix = m.expand(old, raw, m.D.ALL - m.D.TE)
                np.testing.assert_array_equal(rows[-1][ix], np.arange(m.D.ALL - m.D.TE, m.D.ALL))
                for a, b in zip(rows, old, strict=True):
                    np.testing.assert_array_equal(a[: len(b)], b)
                checks += (len(old[0]) - len(old[3])) * 6
                observed[fold] = np.sum(old[-1] >= m.D.ALL - m.D.TE)
            assert observed.sum() == m.D.TE
    assert checks == m.D.ALL * 6 * 9
    rng = np.random.default_rng(40437)
    drug = rng.integers(0, 126, size=1840, dtype='i4')
    protein = np.r_[np.tile(np.arange(40), 40), np.tile(np.arange(40, 48), 30)].astype('i4')
    y = rng.integers(0, 2, 1600).astype('f')
    table = (drug, protein, drug // 2, y)
    K = p.fake_kernel(rng, 48, 16)
    panel = (
        p.fake_kernel(rng, 126, 24),
        dict.fromkeys(('sw', 'domain', 'lang', 'bert', 'seq', 'local', 'tetra', 'blend', 'residue', 'context'), K),
    )
    for x in [K, panel[0]]:
        x.setflags(write=False)
    old = m.s.scope(table, np.arange(48) % 5, 0)
    extra, index = m.expand(old, table, 1720)
    x, names, _ = m.s.build(old, panel, 1)
    extended, keys, _ = m.s.build(extra, panel, 1)
    np.testing.assert_array_equal(x, extended[: len(x)])
    with TemporaryDirectory() as d:
        f = Path(d)
        expected, info = m.s.train(x, names, old, f, 'fake', 1)
        full, again = m.s.train(extended, keys, extra, f, 'fake', 1)
        np.testing.assert_array_equal(expected, full[:, :, : expected.shape[2]])
        assert info == again and full[:, :, index - len(old[3])].shape == (2, 3, 120)
    print('PASS 45 matched coverage checks and', checks, 'prior margin positions, synthetic fit and exact reissue')


if __name__ == '__main__':
    with m.s.threadpool_limits(1):
        test()
