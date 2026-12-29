"""Train one ablation at a time, preserving the original matched calibration assignments."""

import argparse
import os
import time

import numpy as np

import fuse_fields22 as f
import margins_km22 as m

a, c, D = f.a, f.c, f.D
T, V, N = f.T, f.V, f.N
SIDES = ('B', 'A')
ROOT = f.ROOT


def fixed():
    return dict(
        features=c.digest(c.HERE / 'fuse_fields22.py'),
        train=c.digest(c.HERE / 'fuse_train22.py'),
        protocol=c.digest(c.HERE / 'FUSION.md'),
        earlier=a.sources(),
    )


def inputs(assisted):
    pack = a.h.load()
    # Only 19,375 training outcomes, held role assignments and the frozen score arrays enter.
    assert tuple(pack['y'].shape) == (T,)
    evidence = m.earlier(pack)
    affinity = f.sources(pack, evidence)
    if assisted:
        external, receipt = m.load(pack)
    else:
        external = {k: None for k in SIDES}
        receipt = None
    groups = a.fit.partitions(pack)
    registry = c.read(a.fit.ROOT / 'receipt.json')['records']
    return pack, affinity, external, receipt, groups, registry


def prepare(data, arm):
    pack, affinity, external, receipt, groups, registry = data
    assert arm in f.BRANCHES
    assisted = arm in f.ASSISTED
    book = {}
    digests = {}
    for key in SIDES:
        ext = external[key] if assisted else None
        feat = f.design(pack, key, arm, ext, affinity[key])
        x, offset, fields = feat
        assert x.shape == (c.SIZE, 58 if arm in ('replica', 'dual') else 86)
        book[key] = feat
        digests[key + '_matrix'] = c.vector(x)
        digests[key + '_offset'] = c.vector(offset)
    assert book['A'][2] == book['B'][2]
    control = dict(
        arm=arm,
        methods=fixed(),
        scores=digests,
        fields=book['A'][2],
        komet=receipt if assisted else None,
        assisted=assisted,
        outcomes=T,
        eligibility=c.vector(pack['t']),
        grade_labels=False,
    )
    return book, control


def fit(data, arm):
    path = ROOT / 'models' / arm
    assert not (ROOT / 'locked').exists() and 'F5_REVIEW' not in os.environ and __debug__
    pack, affinity, external, receipt, groups, registry = data
    book, design = prepare(data, arm)
    header = path / 'design.json'
    if not header.exists():
        a.h.cfg.save(header, design)
    assert c.read(header) == design
    start = time.monotonic()
    ledger = {}
    output = {}
    for k in SIDES:
        x, offset, _ = book[k]
        delta = np.full((3, 3, 3, V + N), np.nan)
        for b, r in enumerate(a.KNOBS):
            for i in range(5):
                for j in range(8):
                    tag = f'{k}_{r}_{i}_{j}'
                    q, values, info = a.stage(pack, arm, design, x, offset, k, r, i, j, groups, registry, path)
                    assert len(info['weights']) == 9 and registry[tag]['choice'] == info['choice']
                    assert np.isnan(delta[b][:, :, q - T]).all()
                    delta[b][:, :, q - T] = values
                    ledger[tag] = info
            print(arm, k, b + 1, len(ledger) * 9, round(time.monotonic() - start, 2), 's', flush=True)
        assert np.isfinite(delta).all()
        output[k] = delta
    assert len(ledger) == 240 and design['methods'] == fixed()
    dest = path / 'corrections.npz'
    if not dest.exists():
        a.h.cfg.save(dest, output)
    with np.load(dest, allow_pickle=False) as z:
        for k, value in output.items():
            np.testing.assert_array_equal(z[k], value)
    expected = dict(
        design=c.digest(header),
        product=c.digest(dest),
        records=ledger,
        models=2160,
        reviewed=False,
        training=T,
        fields=len(design['fields']),
        vectors={k: c.vector(v) for k, v in output.items()},
    )
    marker = path / 'receipt.json'
    if not marker.exists():
        a.h.cfg.save(marker, expected)
    assert c.read(marker) == expected
    print('Sealed', arm, c.digest(marker), flush=True)


def loaded(data, arm):
    pack, affinity, external, receipt, groups, registry = data
    book, design = prepare(data, arm)
    path = ROOT / 'models' / arm
    assert c.read(path / 'design.json') == design
    r = c.read(path / 'receipt.json')
    assert not r['reviewed'] and r['training'] == T and r['models'] == 2160
    assert r['design'] == c.digest(path / 'design.json') and r['product'] == c.digest(path / 'corrections.npz')
    assert len(r['records']) == 240 and r['fields'] == len(design['fields'])
    for k in SIDES:
        for b in a.KNOBS:
            covered = np.zeros(N + V, 'i4')
            for i in range(5):
                for j in range(8):
                    tag = f'{k}_{b}_{i}_{j}'
                    q, draws, info = a.fit.selection(groups[b], pack[k], pack['t'], b, i, j)
                    assert len(r['records'][tag]['weights']) == 9
                    assert info == registry[tag]['choice'] == r['records'][tag]['choice']
                    assert not np.intersect1d(pack['t'][q], pack['t'][draws]).size
                    assert np.all(np.isin(pack[k][pack['t'][draws]], i)) and np.all(pack[k][pack['t'][q]] == i)
                    covered[q - T] += 1
            assert np.all(covered == 1)
    forecasts = {}
    cells = {}
    with np.load(path / 'corrections.npz', allow_pickle=False) as z:
        assert set(z.files) == set(SIDES)
        for k in SIDES:
            assert c.vector(z[k]) == r['vectors'][k]
            offset = book[k][1][T:]
            means = z[k].mean(2)
            assert means.shape == (3, 3, V + N) and np.isfinite(means).all()
            forecasts[k + '_' + arm] = a.expit(offset + means.mean((0, 1)))
            cells[k + '_' + arm] = a.expit(offset[None, None, :] + means).reshape(9, V + N)
    return forecasts, cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arms', choices=f.BRANCHES, nargs='+')
    p.add_argument('--verify', action='store_true')
    opt = p.parse_args()
    assert __debug__ and 'F5_REVIEW' not in os.environ
    data = inputs(bool(set(opt.arms) & f.ASSISTED))
    for arm in opt.arms:
        if not opt.verify:
            fit(data, arm)
        values, cells = loaded(data, arm)
        assert len(values) == len(cells) == 2
        print('Verified 240 assignments', arm, flush=True)


if __name__ == '__main__':
    with a.train.threadpool_limits(1):
        main()
