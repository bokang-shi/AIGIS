"""Observed, conditionally reassigned and degree-expected edge support within one legal reference."""

import numpy as np

import degree_sources22 as source

c = source.c
T = source.T
POWERS = ((1, 1), (4, 4), (16, 4), (4, 16))
SEED = 631801
SCOPES = ('all', 'distinct')
CLASSES = ('sampled', 'reported')
FIELDS = ('expected', 'observed', 'reassigned', 'adjusted', 'reassigned_adjusted')
SHAPE = (len(CLASSES), len(SCOPES), len(POWERS), len(FIELDS))
BATCH = 48


def permute(z, allowed, order):
    # Filter one frozen, independent permutation. Conditional on each kept record
    # set, this induces a uniform permutation of its receptor endpoints.
    out = z[:, order].copy()
    if allowed is not None:
        rows = np.flatnonzero(~allowed.all(1))
        for j in rows:
            keep = allowed[j]
            out[j] = 0
            out[j, keep] = z[j, order[keep[order]]]
    return out


def moments(x, z, n):
    sx, sz = (a.sum(1, dtype='d') for a in (x, z))
    cx, cz = ((a * a).sum(1, dtype='d') for a in (x, z))
    expectation = sx * sz / n
    variance = (cx - sx * sx / n).clip(min=0) * (cz - sz * sz / n).clip(min=0) / (n - 1)
    return expectation, variance


def powered(x, z, allowed, order):
    n = np.full(len(x), x.shape[1]) if allowed is None else allowed.sum(1)
    assert n.min() > 1
    if allowed is not None:
        x = x * allowed
        z = z * allowed
    random = permute(z, allowed, order)
    estimates = []
    for _ in range(3):
        if _:
            x, z, random = ((a * a) * (a * a) for a in (x, z, random))
        estimates.append((x, z, random))
    output = []
    for i, j in ((0, 0), (1, 1), (2, 1), (1, 2)):
        x = estimates[i][0]
        z, random = estimates[j][1:]
        expected, var = moments(x, z, n)
        actual = (x * z).sum(1, dtype='d')
        null = (x * random).sum(1, dtype='d')
        denom = np.sqrt(var + 0.25)
        output.append(
            np.stack(
                [
                    np.log1p(expected),
                    np.log1p(actual),
                    np.log1p(null),
                    np.arcsinh((actual - expected) / denom),
                    np.arcsinh((null - expected) / denom),
                ],
                axis=-1,
            )
        )
    return np.stack(output, axis=1).astype('f')


def schema(p, i, j):
    a = p['first'] == i
    b = p['second'] == j
    training = np.flatnonzero(~(a | b)[:T])
    query = np.flatnonzero(a ^ b)
    assert not np.intersect1d(p['t'][training], p['t'][query]).size
    expected = np.full((len(query), 4), np.nan, 'f')
    for key, mask, k in [('A', a[query], j), ('B', b[query], i)]:
        expected[mask] = p[key + '_signals'][query[mask]][:, :, np.arange(5) != k].max(2)
    assert np.isfinite(expected).all() and len(training) > 11000
    return training, query, expected


def block(p, chem, prot, q, bank, control):
    d, t, g = p['d'], p['t'], p['g']
    x = chem[np.ix_(d[q], d[bank])]
    z = prot[np.ix_(t[q], t[bank])]
    keep = g[q, None] != g[bank]
    product = x * z
    peaks = (product.max(1), (product * keep).max(1), z.max(1))
    observed = np.stack([powered(x, z, None, control), powered(x, z, keep, control)], axis=1)
    return observed, peaks


def role(p, chem, prot, folder, i, j):
    bank, q, expected = schema(p, i, j)
    mask = p['y'][bank].astype(int)
    controls = [np.random.default_rng([SEED, i, j, k]).permutation((mask == k).sum()) for k in (0, 1)]
    fields = np.empty((len(q), *SHAPE), 'f')
    for start in range(0, len(q), BATCH):
        take = slice(start, start + BATCH)
        measured = []
        for k in (0, 1):
            fields[take, k], peaks = block(p, chem, prot, q[take], bank[mask == k], controls[k])
            measured.append(peaks)
        no, yes = measured
        original = np.stack([yes[0], yes[1], no[0], np.maximum(yes[2], no[2])], axis=1)
        np.testing.assert_array_equal(original, expected[take])
    assert np.isfinite(fields).all()
    target = folder / f'edges_{i}_{j}.npy'
    if not target.exists():
        tmp = target.with_suffix('.part')
        with tmp.open('wb') as f:
            np.save(f, fields, allow_pickle=False)
        tmp.replace(target)
    np.testing.assert_array_equal(values(folder, i, j), fields)
    return dict(
        A=i,
        B=j,
        reference=len(bank),
        predicted=len(q),
        reports=int(mask.sum()),
        peak_checks=len(q) * 4,
        fit=c.vector(bank.astype('i4')),
        query=c.vector(q.astype('i4')),
        values=c.vector(fields),
        permutations=[c.vector(x.astype('i4')) for x in controls],
    )


def values(folder, i, j):
    return np.load(folder / f'edges_{i}_{j}.npy', mmap_mode='r', allow_pickle=False)


def gathered(p, groups, folder, i, j, book):
    receiver = groups[i, j][1]
    used = []
    width = (2, *SHAPE)
    estimates = np.full((T, *width), np.nan, 'f')
    cache = {}
    for entry in book:
        l, k = entry['donor_A'], entry['donor_B']
        rows = groups[l, k][0]
        both = []
        for idx, role in enumerate([(i, k), (l, j)]):
            if role not in cache:
                training, query, expected = schema(p, *role)
                loc = np.full(c.SIZE, -1, dtype='i4')
                loc[query] = np.arange(len(query))
                cache[role] = (loc, values(folder, *role), c.vector(training.astype('i4')))
            loc, vals, sig = cache[role]
            assert sig == entry['left_fit' if not idx else 'right_fit']
            assert loc[rows].min() >= 0 and loc[receiver].min() >= 0
            estimates[rows, idx] = vals[loc[rows]]
            both.append(vals[loc[receiver]])
        used.append(np.stack(both, axis=1))
    calibration = np.flatnonzero((p['first'][:T] != i) & (p['second'][:T] != j))
    assert len(cache) == 8 and len(used) == 16 and np.isfinite(estimates[calibration]).all()
    assert np.array_equal(np.isfinite(estimates.reshape(T, -1)).any(1).nonzero()[0], calibration)
    return estimates[calibration], np.concatenate(used, axis=0)
