"""Verify historical H omissions and bind loss of individual support groups to changes in each score."""

import os
import numpy as np
from scipy.special import expit
import evidence_pair22 as prior
from threadpoolctl import threadpool_limits

cfg, D = prior.cfg, prior.D
tr, v, n = D.TR, D.VA, D.TE
m = tr + v + n
VARIANT = 'guardA'
ROOT = prior.LOCATION.parent / VARIANT
GROUP_SEED = 302221
SOURCES = ('A', 'B')
START = (14711, 19819, 79031)
OBJECTIVES = ('specific', 'ranking')


def originals(t):
    banks = D.binding('cache')
    folder = banks / 'decisions/H'
    assert cfg.sha(folder / 'lock.json') == prior.foundation.old.L.OLD['H']
    lock = cfg.load(folder / 'lock.json')
    assert not lock['labels_loaded'] and lock['scores_hash'] == cfg.sha(folder / 'scores.npz')
    with np.load(folder / 'scores.npz', allow_pickle=False) as z:
        methods = z['methods'].tolist()
        reference = {k: z['scores'][:, methods.index(k + '_cautious')] for k in SOURCES}
    plans = lock['origins']
    (a, b, val), templates = prior.directions()
    assert prior.roles(a, b, t, templates) == cfg.load(cfg.HERE / 'pair_roles.json')
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        calibration = (prior.foundation.assign(z['seq'], GROUP_SEED) % 8).astype('i4')
    arrays = {s: np.full((2, 6, 3, m), np.nan) for s in SOURCES}
    files = {}

    def load(folder, key, record, rows):
        base = banks / folder / (key + '.json')
        assert cfg.sha(base) == record
        card = cfg.load(base)
        assert card['sha256'] == cfg.sha(base.with_suffix('.npz'))
        assert tuple(card['arms']) == OBJECTIVES and tuple(card['seeds']) == START and card['rounds'] == 180
        assert card['train'] == tr - int(np.sum(rows < tr))
        kept = np.setdiff1d(np.arange(tr), rows)
        assert len(kept) == card['train'] and not np.intersect1d(t[rows], t[kept]).size
        if folder == 'nested':
            assert card['fit_rows'] == cfg.sig(kept.astype('i4')) and card['predicted_rows'] == cfg.sig(
                rows.astype('i4')
            )
        files[folder + '/' + key + '.json'] = record
        files[folder + '/' + key + '.npz'] = card['sha256']
        with np.load(base.with_suffix('.npz'), allow_pickle=False) as z:
            np.testing.assert_array_equal(z['index'], rows)
            margins = z['logits']
        assert margins.shape == (2, 3, len(rows)) and np.isfinite(margins).all()
        return margins

    for name, seed, allocation in zip(SOURCES, plans['allocations'], (a, b), strict=True):
        for i in range(5):
            q = np.flatnonzero(allocation[t] == i)
            slug = f'{seed}_r{i}'
            arrays[name][:, 5][:, :, q] = load('replicas', slug, plans['replicas'][slug], q)
    for i in range(5):
        for j in range(5):
            q = np.flatnonzero((a[t] == i) | (b[t] == j))
            key = f'a{i}_b{j}'
            raw = load('nested', key, templates[key], q)
            for name, x, k in [('A', a[t[q]] == i, j), ('B', b[t[q]] == j, i)]:
                target = arrays[name][:, k]
                assert np.isnan(target[:, :, q[x]]).all()
                target[:, :, q[x]] = raw[:, :, x]
    for k, r in arrays.items():
        assert np.isfinite(r).all()
        current = expit((r.mean((1, 2)) - r.std((1, 2))).min(0)[tr:])
        np.testing.assert_array_equal(current, reference[k])
    z = np.arange(m)
    np.testing.assert_array_equal(arrays['A'][:, b[t], :, z], arrays['B'][:, a[t], :, z])
    return arrays, dict(A=a, B=b, validation=val, calibration=calibration), files


def evidence(raw, C, P, outer, inner, chunk=96):
    d, t, g, y = raw
    values = np.full((len(t), 4, 5), np.nan, 'f')
    for i in range(5):
        target = np.flatnonzero(outer[t] == i)
        for j in range(5):
            ref = np.flatnonzero((outer[t[:tr]] != i) & (inner[t[:tr]] == j))
            pos, neg = ref[y[ref] > 0], ref[y[ref] == 0]
            known = np.unique(t[ref])
            assert len(pos) and len(neg) and not np.intersect1d(known, t[target]).size
            for start in range(0, len(target), chunk):
                q = target[start : start + chunk]
                x = C[np.ix_(d[q], d[pos])] * P[np.ix_(t[q], t[pos])]
                values[q, 0, j] = x.max(1)
                x[g[q, None] == g[pos]] = 0
                values[q, 1, j] = x.max(1)
                z = C[np.ix_(d[q], d[neg])] * P[np.ix_(t[q], t[neg])]
                values[q, 2, j] = z.max(1)
                values[q, 3, j] = P[np.ix_(t[q], known)].max(1)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1.00001
    return values


def align(raw, C, P, allocations, expected):
    values = {}
    for k, f in (('A', 'B'), ('B', 'A')):
        x = evidence(raw, C, P, allocations[k], allocations[f])
        np.testing.assert_array_equal(x[tr:, :3], expected[k])
        values[k] = x
    return values


def sources():
    return dict(
        source=cfg.sha(cfg.HERE / 'guard_source22.py'),
        design=cfg.sha(cfg.HERE / 'GUARD.md'),
        prior=prior.source(),
        evidence=cfg.sha(prior.LOCATION / 'evidence.npz'),
    )


def prepare():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not ROOT.exists()
    raw = D.packet()
    _, t, _, _ = raw
    bank, alloc, files = originals(t)
    expected = prior.inputs()
    np.testing.assert_array_equal(alloc['validation'][t[tr : tr + v]], expected['validation'])
    C = 0.54 * D.gram('c0')
    for j in range(1, 5):
        C += 0.115 * D.gram('c' + str(j))
    signals = align(raw, C, cfg.prior.kernel(), alloc, expected)
    arrays = dict(**alloc, t=t, y=raw[3], g=raw[2])
    for k in SOURCES:
        arrays[k + '_margins'] = bank[k]
        arrays[k + '_signals'] = signals[k]
    ROOT.mkdir(exist_ok=False)
    cfg.save(ROOT / 'input.npz', arrays)
    cfg.save(
        ROOT / 'input.json',
        dict(
            sources=sources(),
            roles=files,
            labels=tr,
            review=False,
            vectors={k: cfg.sig(v) for k, v in arrays.items()},
            sha256=cfg.sha(ROOT / 'input.npz'),
        ),
    )
    print(
        'Recovered 70 historical files. Both H directions and both transfer matrices replayed.',
        cfg.sha(ROOT / 'input.json'),
    )


def load():
    card = cfg.load(ROOT / 'input.json')
    assert card['sources'] == sources() and card['sha256'] == cfg.sha(ROOT / 'input.npz')
    assert card['labels'] == tr and not card['review'] and len(card['roles']) == 70
    with np.load(ROOT / 'input.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    assert {k: cfg.sig(v) for k, v in arrays.items()} == card['vectors']
    _, t, g, y = D.packet()
    for a, b in [('t', t), ('y', y), ('g', g)]:
        np.testing.assert_array_equal(arrays[a], b)
    return arrays


if __name__ == '__main__':
    with threadpool_limits(1):
        prepare()
        load()
