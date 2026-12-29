"""Replay a minimal complete role and invert its withheld labels without changing scores."""

from pathlib import Path
import tempfile
import numpy as np
import shrink22 as z


def run():
    with tempfile.TemporaryDirectory() as root:
        p = Path(root)
        z.OUT = p / 'out'
        z.MODEL = p / 'rotate'
        z.BASE = p / 'earlier'
        z.TMP = p / 'temp'
        z.SCRATCH = p / 'scr'
        for k in (z.OUT / 'fits', z.MODEL / 'fits', z.BASE / 'fits', z.TMP, z.SCRATCH):
            k.mkdir(parents=True)
        d, t = np.indices((10, 18))
        d = d.ravel()
        t = t.ravel()
        y = ((d + t) % 2).astype('i4')
        active = z.c.possible(d, t, y)[0]
        qd, qp = np.indices((2, 3))
        qd, qp = qd.ravel(), qp.ravel()
        dx = np.arange(10)
        dq = np.arange(10, 12)
        tx = np.arange(18)
        tq = np.arange(18, 21)
        i = np.arange(len(d))
        j = np.arange(len(i), len(i) + len(qd))
        dd = np.r_[d, dq[qd]]
        tt = np.r_[t, tq[qp]]
        fold = np.r_[np.full(len(i), 5), np.full(len(j), 0)]
        i, j = z.b.cut(fold, 0)
        sd, cell = 771, 0
        z.DATA = {sd: dict(drug=dd, t=tt, dc=dd, tc=tt, y=np.r_[y, np.zeros(len(j), 'i4')], fold=fold)}
        rng = np.random.default_rng(622)
        z.VIEWS = {k: rng.random((n, n)) for keys, n in [(z.a.DRUG, 12), (z.m.VARS, 21)] for k in keys}
        z.VIEWS['linked'] = np.ones(21, bool)
        rng = np.random.default_rng(sd * 713)
        x, q, da = z.a.axis_features(z.VIEWS, z.a.DRUG, dx, dq, rng)
        feats, u, ta = z.a.axis_features(z.VIEWS, z.m.VARS, tx, tq, rng)
        stem = '771_00'
        source = z.BASE / 'fits' / (stem + '.npz')
        z.b.save(source, drug=da, protein=ta, kept=np.flatnonzero(active))
        z.b.write(source.with_suffix('.json'), dict(model=z.b.sha(source)))
        V = z.s.view(feats, z.m.VARS, z.m.CAT)
        U = z.s.view(u, z.m.VARS, z.m.CAT)
        rows, R, _ = z.s.contrast(d, t, active, True)
        G = z.s.kernel(x, V, d, t, rows, R, 1)
        theta = z.s.solve_one(G, R, d, t, rows, y[:, None], 1)
        ref = z.s.issue(x, V, q, U, d, t, qd, qp, rows, theta, 1)
        old = z.TMP / (stem + '.npz')
        z.b.save(old, query=j, score=np.column_stack((ref, ref)))
        receipt = z.MODEL / 'fits' / (stem + '.json')
        z.b.write(
            receipt,
            dict(
                issued=z.b.sha(old),
                held_outcomes=False,
                spec=dict(
                    train=z.b.digest(i),
                    held=z.b.digest(j),
                    training_labels=z.b.digest(y),
                    design='prior',
                    prior=z.b.sha(source.with_suffix('.json')),
                ),
            ),
        )
        z.SIGN = 'frozen'
        z.PRIOR = dict(files={stem: z.b.sha(receipt)}, design='prior')
        s1 = z.worker((sd, cell))
        s2 = z.worker((sd, cell))
        assert s1 == s2
        v1 = z.b.array(z.SCRATCH / (stem + '.npz'))
        z.DATA[sd]['y'][j] = 1
        z.OUT = p / 'out2'
        z.SCRATCH = p / 'scr2'
        (z.OUT / 'fits').mkdir(parents=True)
        z.SCRATCH.mkdir()
        z.worker((sd, cell))
        v2 = z.b.array(z.SCRATCH / (stem + '.npz'))
        np.testing.assert_array_equal(v1['score'], v2['score'])
        print('Verified complete synthetic fit, save, resume and held-label inversion', v1['score'].shape)


if __name__ == '__main__':
    with z.threadpool_limits(1):
        run()
