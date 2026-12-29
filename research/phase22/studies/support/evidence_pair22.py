"""Molecule-conditioned legality and support under the two previous H assignment directions."""

import os
import numpy as np
import locks_confidence22 as foundation

cfg = foundation.cfg
D = cfg.data
TR, V, N = D.TR, D.VA, D.TE
PANEL = 'corroboratedA'
LOCATION = foundation.first.r.local.results(PANEL)
SEED = 818779
DIRECTIONS = ('B', 'A')


def directions():
    folder = D.binding('cache') / 'decisions/H'
    assert cfg.sha(folder / 'lock.json') == foundation.old.L.OLD['H']
    identity = cfg.load(folder / 'lock.json')
    assert identity['origins']['allocations'] == [727139, 916391] and not identity['labels_loaded']
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        sequence = z['seq']
    keys = identity['origins']['allocations'] + [SEED]
    return tuple((foundation.assign(sequence, k) % 5).astype('i4') for k in keys), identity['origins']['nested']


def roles(A, B, T, nested, private=False):
    verified = []
    for i in range(5):
        for j in range(5):
            slug = f'a{i}_b{j}'
            skip = (A[T] == i) | (B[T] == j)
            ref = np.flatnonzero(~skip[:TR]).astype('i4')
            query = np.flatnonzero(skip).astype('i4')
            assert not np.intersect1d(T[ref], T[query]).size
            row = dict(
                cell=slug,
                receipt=nested[slug],
                train=len(ref),
                scored=len(query),
                fit_rows=cfg.sig(ref),
                predicted_rows=cfg.sig(query),
            )
            if private:
                path = D.binding('cache') / 'nested' / (slug + '.json')
                assert cfg.sha(path) == row['receipt']
                prior = cfg.load(path)
                assert all(prior[k] == row[k] for k in ('fit_rows', 'predicted_rows', 'train', 'scored'))
                assert prior['outer_A'] == i and prior['outer_B'] == j and prior['allocation'] == [727139, 916391]
            verified.append(row)
    return verified


def features(raw, C, P, outer, inner, chunk=128):
    d, t, g, y = raw
    n = len(y)
    rows = np.arange(n, len(t))
    evidence = np.full((len(rows), 3, 5), np.nan, dtype='f')
    # Process like-omitted receptors together without reducing across any receiving observations.
    for i in range(5):
        q = rows[outer[t[rows]] == i]
        for j in range(5):
            eligible = np.flatnonzero((outer[t[:n]] != i) & (inner[t[:n]] == j))
            assert not np.intersect1d(t[eligible], t[q]).size
            reported = eligible[y[eligible] > 0]
            sampled = eligible[y[eligible] == 0]
            assert len(reported) > 0 and len(sampled) > 0
            for start in range(0, len(q), chunk):
                k = q[start : start + chunk]
                x = C[np.ix_(d[k], d[reported])] * P[np.ix_(t[k], t[reported])]
                evidence[k - n, 0, j] = x.max(1)
                x[g[k, None] == g[reported]] = 0.0
                evidence[k - n, 1, j] = x.max(1)
                z = C[np.ix_(d[k], d[sampled])] * P[np.ix_(t[k], t[sampled])]
                evidence[k - n, 2, j] = z.max(1)
    assert np.isfinite(evidence).all() and evidence.min() >= 0 and evidence.max() <= 1.00001
    return evidence


def source():
    return dict(
        study=cfg.sha(cfg.HERE / 'CORROBORATION.md'),
        script=cfg.sha(cfg.HERE / 'evidence_pair22.py'),
        earlier=foundation.code(),
        training=D.PINNED['core']['protein.npz']['sha256'],
        archive=foundation.old.L.OLD['H'],
        catalogue=cfg.prior.FORMAT,
    )


def inputs(rebuild=False):
    index, old = directions()
    A, B, group = index
    raw = D.packet()
    definitions = roles(A, B, raw[1], old, private=False)
    assert definitions == cfg.load(cfg.HERE / 'pair_roles.json')
    expected = dict(
        application_labels=False,
        roles=cfg.sha(cfg.HERE / 'pair_roles.json'),
        source=source(),
        fold_mappings=[cfg.sig(x) for x in index],
        rows=V + N,
    )
    path = LOCATION / 'evidence.npz'
    if rebuild:
        assert 'F5_REVIEW' not in os.environ and not path.exists()
        chem = D.gram('c0') * 0.54
        for j in range(1, 5):
            chem += 0.115 * D.gram('c' + str(j))
        P = cfg.prior.kernel()
        arrays = dict(
            A=features(raw, chem, P, A, B), B=features(raw, chem, P, B, A), validation=group[raw[1][TR : TR + V]]
        )
        cfg.save(path, arrays)
        cfg.save(
            path.with_suffix('.json'),
            dict(expected, sha256=cfg.sha(path), vectors={k: cfg.sig(v) for k, v in arrays.items()}),
        )
    card = cfg.load(path.with_suffix('.json'))
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    assert card == dict(expected, sha256=cfg.sha(path), vectors={k: cfg.sig(v) for k, v in arrays.items()})
    return arrays


def signal(x):
    q = np.sort(x.astype('d'), axis=-1)
    top, two = q[:, 0, -1], q[:, 0, -2]
    other = q[:, 1, -1]
    back = q[:, 2, -1]
    assert np.all(other <= top)
    # Algebraically equivalent to deleting each inner group and requiring support in all five remnants.
    minimum = np.min([np.max(np.delete(x[:, 0], k, axis=1), axis=1) for k in range(5)], axis=0)
    np.testing.assert_array_equal(two, minimum)
    return dict(top=top, two=two, geometric=np.sqrt(top * two), separate=other, conflict=top, sampled=back)


if __name__ == '__main__':
    assert 'F5_REVIEW' not in os.environ
    arrays = inputs(rebuild=True)
    for key in DIRECTIONS:
        values = signal(arrays[key])
        print(key, cfg.sig(arrays[key]), float(values['top'].mean()), float(values['two'].mean()))
