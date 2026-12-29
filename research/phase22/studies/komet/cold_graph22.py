"""Class-specific support and normalized paths under paired molecular omissions."""

import numpy as np
import cold_roles22 as r
import path_fields22 as f

e = f.e
a, c, T = r.a, r.c, r.T
SHAPE = (2, 58)
ARMS = ('chemical', 'receptor', 'marginal', 'direct', 'reports', 'sampled', 'joint', 'rewired', 'path_null')
WIDTH = dict(
    chemical=8, receptor=8, marginal=40, direct=48, reports=60, sampled=60, joint=120, rewired=120, path_null=120
)


def material(base, hist):
    meta = a.metadata(base)
    assert c.digest(base / 'train.npz') == meta['files']['train.npz']['sha256']
    with np.load(base / 'train.npz', allow_pickle=False) as z:
        items = ['drug', 'protein', 'connectivity', 'training_label']
        assert all(c.vector(z[k]) == meta['example_arrays'][k]['sha256'] for k in items)
        d, t, g, y = (z[k] for k in items)
    assert len(d) == len(g) == len(t) == c.SIZE and len(y) == T and set(np.unique(y)) == {0, 1}
    assert not np.intersect1d(t[:T], t[-r.N :]).size
    assert c.digest(hist / 'transfer.json') == a.IMPORT
    packet = c.read(hist / 'transfer.json')
    assert c.digest(hist / 'transfer.npz') == packet['transfer'] and packet['labels'] == 0
    # Only the two frozen assignment vectors are materialised. No prior support
    # summary, trained output or margin participates in the two cold arms.
    with np.load(hist / 'transfer.npz', allow_pickle=False) as z:
        assert all(c.vector(z[k]) == packet['vectors'][k] for k in ('A', 'B'))
        first, second = (z[k][t] for k in ('A', 'B'))
    return dict(d=d, t=t, g=g, y=y, first=first, second=second, chemical=r.assignment(g))


def class_profile(chem, prot, d, t, q, bank, order):
    md, ld = np.unique(d[bank], return_inverse=True)
    mt, rt = np.unique(t[bank], return_inverse=True)
    ld = ld.ravel()
    rt = rt.ravel()
    one = f.Relation(ld, rt, len(md), len(mt))
    other = f.Relation(ld, rt[order], len(md), len(mt))
    np.testing.assert_array_equal(one.d, other.d)
    np.testing.assert_array_equal(one.t, other.t)
    out = np.empty((len(q), SHAPE[1]), 'f')
    for begin in range(0, len(q), f.BATCH):
        take = slice(begin, begin + f.BATCH)
        x = chem[np.ix_(md, d[q[take]])]
        z = prot[np.ix_(mt, t[q[take]])]
        direct = e.powered(x[ld].T.copy(), z[rt].T.copy(), None, order)
        paths = f.evaluate(x.astype('d'), z.astype('d'), one, other)
        out[take] = np.column_stack((direct.reshape(len(paths), -1), paths.reshape(len(paths), -1)))
    assert np.isfinite(out).all()
    return out


def location(folder, role):
    return folder / ('cross_' + '_'.join(map(str, role)) + '.npy')


def analyze(p, chem, prot, folder, role):
    strict, control, q, meta = r.select(p, role)
    values = np.empty((len(q), 2, *SHAPE), 'f')
    audits = []
    for b, (name, train) in enumerate(zip(r.SETTINGS, (strict, control), strict=True)):
        for outcome in (0, 1):
            keep = train[p['y'][train] == outcome]
            order = r.permutation(len(keep), role, outcome)
            count = r.turnover(p['d'][keep], p['t'][keep], order)
            audits.extend([dict(reference=name, outcome=outcome, **row) for row in count])
            values[:, b, outcome] = class_profile(chem, prot, p['d'], p['t'], q, keep, order)
    file = location(folder, role)
    if not file.exists():
        tmp = file.with_suffix('.part')
        with tmp.open('wb') as out:
            np.save(out, values, allow_pickle=False)
        tmp.replace(file)
    np.testing.assert_array_equal(np.load(file, allow_pickle=False, mmap_mode='r'), values)
    return dict(plan=meta, values=c.vector(values), checks=audits)


def gathered(packet, groups, folder, cell, arms):
    eligible, q, details = r.contexts(packet, groups, cell)
    train = np.full((T, 2, 2, *SHAPE), np.nan, 'f')
    test = []
    counts = []
    sources = {}
    for left, right, rows in details:
        both = []
        for j, role in enumerate((left, right)):
            if role not in sources:
                strict, warm, queries, info = r.select(packet, role)
                assert info == arms[role]['plan']
                data = np.load(location(folder, role), allow_pickle=False, mmap_mode='r')
                assert c.vector(data) == arms[role]['values']
                index = np.full(c.SIZE, -1, dtype='i4')
                index[queries] = np.arange(len(queries))
                sources[role] = (index, data)
            index, fields = sources[role]
            assert index[rows].min() >= 0 and index[q].min() >= 0
            train[rows, j] = fields[index[rows]]
            both.append(fields[index[q]])
        counts.append(len(rows))
        test.append(np.stack(both, axis=1))
    assert len(sources) == 8 * (r.FOLDS - 1) and len(test) == 16 * (r.FOLDS - 1)
    assert sum(counts) == len(eligible)
    assert np.array_equal(np.isfinite(train.reshape(T, -1)).any(1).nonzero()[0], eligible)
    assert np.isfinite(train[eligible]).all()
    forecast = np.concatenate(test, axis=0)
    assert np.isfinite(forecast).all()
    return train[eligible], forecast, eligible, q, np.asarray(counts, 'd') / len(eligible)


def features(v, method):
    assert method in ARMS and v.ndim == 4 and v.shape[1:] == (2, 2, 58)
    if method == 'reports':
        v = v[:, :, 1:2]
    if method == 'sampled':
        v = v[:, :, :1]
    direct = v[:, :, :, :20].reshape(*v.shape[:3], 4, 5)
    paths = v[:, :, :, 20:].reshape(*v.shape[:3], 2, 19)
    dc = {'chemical': [], 'receptor': [], 'marginal': [0], 'rewired': [0, 2, 4]}.get(method, [0, 1, 3])
    pc = {
        'chemical': [0],
        'receptor': [1],
        'marginal': [0, 1, 2],
        'direct': [],
        'rewired': [2, 11, 12, 13, 14, 15, 16, 17, 18],
        'path_null': [2, 3, 4, 13, 14, 15, 16, 17, 18],
    }.get(method, list(range(2, 11)))
    items = []
    for z, indices in [(direct, dc), (paths, pc)]:
        if not indices:
            continue
        part = np.take(z, indices, axis=-1).reshape(len(z), 2, -1)
        items.extend((part.mean(1), abs(part[:, 0] - part[:, 1])))
    x = np.column_stack(items)
    assert x.shape == (len(v), WIDTH[method]) and x.dtype == np.float32
    return x
