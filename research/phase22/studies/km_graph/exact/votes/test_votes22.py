"""Replay a minimal complete role and invert its withheld labels without changing scores."""

from pathlib import Path
import tempfile
import numpy as np
import votes22 as z


def run():
    with tempfile.TemporaryDirectory() as root:
        p = Path(root)
        z.OUT = p / 'out'
        z.MODEL = p / 'history'
        z.TMP = p / 'temp'
        z.SCRATCH = p / 'scr'
        for k in (z.OUT / 'fits', z.MODEL / 'fits', z.TMP, z.SCRATCH):
            k.mkdir(parents=True)
        d, t = np.indices((10, 18))
        d = d.ravel()
        t = t.ravel()
        y = ((d + t) % 2).astype('i4')
        qd, qp = np.indices((2, 3))
        qd, qp = qd.ravel(), qp.ravel()
        stem = '771_00'
        dq = np.arange(10, 12)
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
        old = z.TMP / (stem + '.npz')
        z.b.save(old, query=j, score=np.zeros((len(j), 1)))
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
