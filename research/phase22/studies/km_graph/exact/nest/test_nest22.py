"""End-to-end synthetic test of historical-only calibration and signed feature replay."""

from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits
import nest22 as h


def test_mass():
    donor = np.array([1, 1, 1, 0, 0, 2, 2, 2, 2])
    partner = np.array([0, 1, 2, 0, 2, 0, 1, 2, 3])
    row = np.array([0, 1, 1, 0, 0, 1, 0, 1, 0], dtype='d')
    rng = np.random.default_rng(707)
    K = rng.random((5, 4)) ** 4
    raw = rng.random((7, 3))
    source = raw / raw.sum(1, keepdims=True)
    x, z = np.indices((7, 5))
    x = x.ravel()
    z = z.ravel()
    mass = h.pair_mass(K, donor, partner, row, source, x, z)
    expected = np.array(
        [
            sum(source[u, donor[k]] * K[v, partner[k]] * row[k] for k in range(len(row)))
            for u, v in zip(x, z, strict=True)
        ]
    )
    np.testing.assert_allclose(mass, expected, atol=1.0e-12)


def run():
    test_mass()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        h.MODEL = root / 'reference'
        h.TMP = root / 'forecasts'
        h.SIGN = 'test'
        sd, cell = 553, 3
        n = 24
        d, t = np.indices((n, n))
        d, t = d.ravel(), t.ravel()
        fold = d % 4 * 4 + t % 4
        labels = ((d // 4 + t // 4) % 2).astype('i4')
        rng = np.random.default_rng(90210)
        switch = rng.random(len(labels)) < 0.18
        labels[switch] = 1 - labels[switch]
        data = dict(drug=d, t=t, y=labels, dc=d, tc=t, fold=fold)
        i, j = h.b.cut(fold, cell)
        h.DATA = {sd: data}
        h.VIEWS = {k: rng.random((n, n)) for k in h.a.DRUG + h.q.m.VARS}
        h.VIEWS['linked'] = np.ones(n, bool)
        _, check = h.geometry(data, i, j, sd, cell)
        stem = f'{sd}_{cell:02d}'
        proto = h.MODEL / 'fits' / (stem + '.json')
        target = h.TMP / (stem + '.npz')
        h.b.save(target, query=j)
        h.b.write(
            proto,
            dict(
                held_outcomes=False,
                issued=h.b.sha(target),
                score=check['ordinal'],
                spec=dict(
                    train=h.b.digest(i), held=h.b.digest(j), design='prior', training_labels=h.b.digest(labels[i])
                ),
            ),
        )
        h.PRIOR = dict(files={stem: h.b.sha(proto)}, design='prior')
        logs = []
        for trial in range(2):
            h.OUT = root / ('home' + str(trial))
            h.SCRATCH = root / ('scratch' + str(trial))
            first = h.worker((sd, cell))
            assert first == h.worker((sd, cell))
            receipt = h.b.get(h.OUT / 'fits' / (stem + '.json'))
            logs.append(receipt)
            assert len(receipt['panels']) == 10 and len(receipt['state']) == 4 * len(h.ARMS)
            labels[j] = 1 - labels[j]
        assert logs[0] == logs[1]
        # Check one inner block is unchanged if both inner and outer receiving labels change.
        role = int(np.unique(fold[i])[0])
        source, held = h.b.cut(fold[i], role)
        _, before = h.geometry(data, i[source], i[held], sd, 16 * (cell + 1) + role)
        labels[i[held]] = 1 - labels[i[held]]
        labels[j] = 1 - labels[j]
        _, after = h.geometry(data, i[source], i[held], sd, 16 * (cell + 1) + role)
        assert before == after == logs[0]['panels'][0]
        print(
            'Verified affinity multiplication, all nine inner omissions, held-label invariance and recovery.',
            flush=True,
        )


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
