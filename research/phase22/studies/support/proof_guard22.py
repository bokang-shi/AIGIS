"""Independent checks on deletion alignment, group omissions, fitting and restart."""

import tempfile
from pathlib import Path
import numpy as np
from scipy.special import expit
import guard_train22 as train

f, h = train.f, train.h
cfg = h.cfg


def test_math():
    rng = np.random.default_rng(450631)
    raw = rng.normal(size=(2, 6, 3, 819))
    evidence = rng.uniform(size=(819, 4, 5))
    base, matrices, names, scores = f.derive(raw, evidence)
    for i in range(raw.shape[-1]):
        by_role = np.array([np.min([np.mean(z) - np.std(z) for z in raw[:, j, :, i]]) for j in range(6)])
        direct = min(np.mean(x) - np.std(x) for x in raw[:, :, :, i])
        np.testing.assert_allclose(direct, base[i], atol=1.0e-12)
        best = np.argmax(evidence[i, 0])
        for key, s in [('removed', best), ('rotated_removed', (best + 1) % 5)]:
            assert abs(expit(min(direct, by_role[s])) - scores[key][i]) < 1.0e-12
        for j, mod in enumerate(f.MODAL):
            for arm, shift in [('paired', 0), ('rotated', 1)]:
                idx = names[arm].index(mod + '_lower_loss')
                gap = by_role[-1] - by_role[(np.argmax(evidence[i, j]) + shift) % 5]
                assert abs(gap - matrices[arm][i, idx]) < 1.0e-6
    _, panels, _, _ = f.derive(raw[:, :, :, :100], evidence[:100])
    for k, q in panels.items():
        np.testing.assert_array_equal(matrices[k][:100], q)
    print('819 scalar interventions, 6552 evidence joins and four row-subset tests passed')


def test_fits():
    pack = h.load()
    smallest = h.tr
    for who in h.SOURCES:
        count = np.zeros(h.m - h.tr, 'i4')
        for i in range(5):
            for j in range(train.PLANS):
                draws, q, role = train.selections(pack, who, i, j)
                assert draws.shape == (3, 2560)
                smallest = min(smallest, role['candidates'])
                count[q - h.tr] += 1
                t = pack['t']
                assert np.all(pack[who][t[draws]] == i)
                assert np.all(pack['calibration'][t[draws]] != j) and np.all(pack['calibration'][t[q]] == j)
                assert not np.intersect1d(t[draws], t[q]).size
        assert (count == 1).all()
    assert smallest == 2620
    base, x, names, _ = f.derive(pack['B_margins'], pack['B_signals'])
    with tempfile.TemporaryDirectory(dir=h.ROOT) as temporary:
        prefix = Path(temporary)
        first = train.run_cell(pack, 'B', 0, 0, x, base, train.source(), prefix)
        second = train.run_cell(pack, 'B', 0, 0, x, base, train.source(), prefix)
        for j in (0, 1):
            np.testing.assert_array_equal(first[j], second[j])
        assert first[2] == second[2]
        out = f.policies(base[first[0]], first[1])
        assert len(out) == 16
    print('80 receptor exclusions, exactly 2560 fitting rows per seed, 12 complete calibration and restart checks')


if __name__ == '__main__':
    with train.threadpool_limits(1):
        test_math()
        test_fits()
