"""Rebuild global target exchanges and direct supports under collision controls."""

import numpy as np
import swap_graph22 as q
import path_fields22 as f

e, c = f.e, f.c


def dump(file, data):
    if not file.exists():
        tmp = file.with_suffix('.part')
        with tmp.open('wb') as handle:
            np.save(handle, data, allow_pickle=False)
        tmp.replace(file)
    np.testing.assert_array_equal(np.load(file, mmap_mode='r', allow_pickle=False), data)
    return c.vector(data)


def field(p, chem, prot, trial, rows, perm, direct, paths=None):
    # Exchange receptor slots once over the entire eligible network, then remove
    # matching molecules for conditional direct statistics. Preserve the global
    # receptor histogram. A restricted neighbourhood can have a different histogram.
    d, t, g = p['d'], p['t'], p['g']
    md, ld = np.unique(d[rows], return_inverse=True)
    mt, rt = np.unique(t[rows], return_inverse=True)
    ld, rt = ld.ravel(), rt.ravel()
    changed = rt[perm]
    one = f.Relation(ld, rt, len(md), len(mt))
    other = f.Relation(ld, changed, len(md), len(mt))
    np.testing.assert_array_equal(one.d, other.d)
    np.testing.assert_array_equal(one.t, other.t)
    assert len(one.w) == len(other.w)
    fixed = np.arange(len(rows))
    count = 0
    for begin in range(0, len(trial), e.BATCH):
        block = slice(begin, begin + e.BATCH)
        take = trial[block]
        chem_values = chem[np.ix_(d[take], d[rows])]
        protein = prot[np.ix_(t[take], t[rows][perm])]
        keep = g[take, None] != g[rows]
        pair = e.powered(chem_values, protein, None, fixed)
        direct[block, 0] = pair
        adjusted = pair.copy()
        reduced = ~keep.all(1)
        count += int(reduced.sum())
        if reduced.any():
            adjusted[reduced] = e.powered(chem_values[reduced], protein[reduced], keep[reduced], fixed)
        direct[block, 1] = adjusted
    if paths is not None:
        for begin in range(0, len(trial), f.BATCH):
            block = slice(begin, begin + f.BATCH)
            take = trial[block]
            x = chem[np.ix_(md, d[take])]
            z = prot[np.ix_(mt, t[take])]
            paths[block] = f.evaluate(x.astype('d'), z.astype('d'), one, other)
    return count


def team(p, chem, prot, work, role, rows, trial, permutations, ref, walk=True):
    i, j = role
    signals = np.empty((len(trial), *e.SHAPE), 'f')
    paths = np.empty((len(trial), *f.SHAPE), 'f') if walk else None
    restricted = []
    for label in (0, 1):
        bank = rows[p['y'][rows] == label]
        stats = field(
            p,
            chem,
            prot,
            trial,
            bank,
            permutations[label],
            signals[:, label],
            None if paths is None else paths[:, label],
        )
        restricted.append(stats)
    np.testing.assert_array_equal(signals[..., 1], signals[..., 2])
    np.testing.assert_array_equal(signals[..., 3], signals[..., 4])
    assert np.isfinite(signals).all()
    values = dump(work / f'edges_{i}_{j}.npy', signals)
    if walk:
        old = f.load(ref, i, j)
        assert np.isfinite(paths).all()
        np.testing.assert_array_equal(paths[..., :11], old[..., :11])
        subset = dump(work / f'paths_{i}_{j}.npy', paths)
    else:
        subset = None
    return dict(values=values, paths=subset, restricted=restricted)


def simulate(p, chem, prot, work, role, old, geometry, reference):
    i, j = role
    bank, trial, _ = e.schema(p, i, j)
    exact = c.vector(e.values(geometry, i, j))
    prior = c.vector(f.load(reference, i, j))
    assert exact == old['edges'] and prior == old['paths']
    moves, check = q.audit(p, bank, role)
    material = {}
    for label, perm in enumerate(moves):
        key = 'swap' + str(label)
        material[key] = team(p, chem, prot, work / key, role, bank, trial, perm, reference)
    remove = q.conflicts(p, bank)
    trimmed = bank[~remove]
    assert not q.conflicts(p, trimmed).any()
    identity = [np.arange(np.sum(p['y'][trimmed] == k)) for k in (0, 1)]
    material['clean'] = team(p, chem, prot, work / 'clean', role, trimmed, trial, identity, reference, False)
    # Generate a paired exchange on the retained bank, not a filtered original exchange.
    clean, proof = q.sample(p, trimmed, role, q.SEEDS[0])
    material['clean_swap'] = team(p, chem, prot, work / 'clean_swap', role, trimmed, trial, clean, reference, False)
    if len(trimmed) == len(bank):
        assert material['clean_swap']['values'] == material['swap0']['values']
        a = e.values(work / 'clean', i, j)
        b = e.values(geometry, i, j)
        for col in [0, 1, 3]:
            np.testing.assert_array_equal(a[..., col], b[..., col])
    return dict(
        **check,
        query=c.vector(trial.astype('i4')),
        versions=material,
        original=old,
        filtered=proof,
        discarded=int(remove.sum()),
        retained=c.vector(trimmed.astype('i4')),
    )
