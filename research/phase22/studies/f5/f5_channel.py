"""Whole-protein exclusion and excess chemical / receptor concordance features.

The historical bank contains positive reports and sampled non-reports.
No untreated outcome is inferred from an absent row. Each query only needs
its own identifiers, the historical training bank and the Gram matrices.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from f5_data import TR, log, mats, pack, packet


def witness(d, t, y, P, count, prefix):
    # Direct molecular evidence. Retain multiplicity. A query's target is
    # excluded during every reduction, including normalization.
    offset = np.r_[0, count.cumsum()]
    perm = np.argsort(d[:TR], kind='stable')
    step = np.arange(count.max())
    ii = perm[(offset[d, None] + step).clip(max=TR - 1)]
    eligible = (step < count[d, None]) & (t[ii] != t[:, None])
    assert not (eligible & (t[ii] == t[:, None])).any()
    active = eligible & (y[ii] == 1)
    sampled = eligible & (y[ii] == 0)
    nt = np.unique(t[:TR])
    pieces = {}

    def store(name, vec):
        pieces[prefix + '_' + name] = vec.astype(np.float32)

    n = active.sum(1)
    m = sampled.sum(1)
    store('pos', n)
    store('neg', m)
    store('support', n + m)
    store('propensity', np.log((n + 0.5) / (m + 0.5)))
    for field, H in P.items():
        if prefix == 'aliases' and field not in ('sw', 'domain', 'lang', 'blend', 'context'):
            continue
        sim = H[t[:, None], t[ii]]
        # Count the number of different historical proteins at least this similar.
        ordered = np.sort(H[:, nt], axis=1)
        known = np.isin(t, nt)
        rank_panel = {}
        for label, mask, degree in [('pos', active, n), ('neg', sampled, m)]:
            a = np.where(mask, sim, 0.0)
            pair = np.partition(a, -2, axis=1)[:, -2:]
            first = pair[:, 1]
            second = pair[:, 0]
            s = a.sum(1)
            p2 = np.einsum('ij,ij->i', a, a)
            p4 = np.einsum('ij,ij->i', a * a, a * a)
            near = np.zeros(len(sim), 'f')
            # Batch exact sorted ranks, counting ties. Remove the whole receiver.
            for start in range(0, len(sim), 320):
                sl = slice(start, start + 320)
                near[sl] = (ordered[t[sl]] >= first[sl, None]).sum(1)
            near -= known * (H[t, t] >= first)
            # Chance that at least one of degree independently sampled proteins
            # would be this close. A missing witness provides zero surprise.
            tail = near / np.maximum(1, len(nt) - known.astype(int))
            surprise = -np.log(np.clip(1 - np.maximum(0, 1 - tail) ** np.maximum(degree, 1), 1e-8, 1))
            surprise[degree == 0] = 0.0
            key = field + '_' + label
            store(key + '_max', first)
            store(key + '_second', second)
            store(key + '_mean', s / np.maximum(1, degree))
            store(key + '_energy', p2)
            store(key + '_strong', p4)
            store(key + '_surprise', surprise)
            store(key + '_relative', p4 / (p2 + 0.0001))
            rank_panel[label] = (first, p2, p4, surprise)
        for key, a, b in zip(('max', 'energy', 'strong', 'surprise'), rank_panel['pos'], rank_panel['neg']):
            store(field + '_' + key + '_contrast', a - b)
            if key == 'energy':
                store(field + '_odds', np.log((a + 0.002) / (b + 0.002)))
    return pieces


def coincident(C, P, d, t, y):
    """Conditional overlap above random matching of the two historical margins."""
    sides = [np.flatnonzero(y == s) for s in (1, 0)]

    # For each class a null model reassigns protein scores across eligible
    # historical pairs. Thus first and second moments are conditional on
    # both similarity distributions and their class-specific support size.
    def batch(sl):
        local = {}

        def stage(label, name, v):
            local[f'{label}_{name}'] = v.astype('f')

        for targetset, protein in [('joint', 'blend'), ('motif', 'residue'), ('semantic', 'context')]:
            comparison = {}
            for side, ref in enumerate(sides):
                ligand = d[ref]
                receptor = t[ref]
                hd = d[sl, None]
                ht = t[sl, None]
                allow = (receptor != ht) & (ligand != hd)
                n = allow.sum(1).astype('d')
                assert (n > 1).all()
                x = C[hd, ligand]
                p = P[protein][ht, receptor]
                x[~allow] = 0
                p[~allow] = 0
                # Emphasise unusually specific structural or semantic agreement.
                if targetset == 'motif':
                    p = np.sqrt(p)
                if targetset == 'semantic':
                    p **= 2
                for power in (1, 2, 4) if targetset == 'joint' else (2, 4):
                    if power == 1:
                        u, w = x, p
                    elif power == 2:
                        u = x * x
                        w = p * p
                    else:
                        u *= u
                        w *= w
                    tag = targetset + str(power)
                    suffix = 'pos' if side == 0 else 'neg'
                    mass = u * w
                    idx = mass.argmax(1)
                    peak = mass[np.arange(len(n)), idx]
                    D = x[np.arange(len(n)), idx]
                    T = p[np.arange(len(n)), idx]
                    # Accumulate moments in double precision at rare-support tails.
                    ma = u.sum(1, dtype='d')
                    mb = w.sum(1, dtype='d')
                    sa = np.einsum('ij,ij->i', u, u, dtype='d') - ma * ma / n
                    sb = np.einsum('ij,ij->i', w, w, dtype='d') - mb * mb / n
                    obs = mass.sum(1, dtype='d')
                    power2 = np.einsum('ij,ij->i', mass, mass, dtype='d')
                    null = ma * mb / n
                    sd = np.sqrt(np.maximum(sa * sb / (n - 1), 1.0e-18))
                    z = (obs - null) / sd
                    log_lift = np.log((obs + 1.0e-7) / (null + 1.0e-7))
                    effective = obs**2 / (power2 + 1e-20)
                    for key, field in [
                        ('peak', peak),
                        ('mass', obs),
                        ('z', z),
                        ('lift', log_lift),
                        ('distinct', effective),
                        ('fraction', peak / (obs + 1e-12)),
                        ('chem', D),
                        ('protein', T),
                        ('signal', (obs - null) / (peak + 0.003)),
                    ]:
                        stage(tag + '_' + suffix, key, field)
                        if side == 0:
                            comparison[(tag, key)] = field
                        else:
                            prev = comparison[(tag, key)]
                            stage(tag + '_diff', key, prev - field)
                            if key in ('mass', 'peak', 'distinct'):
                                stage(tag + '_ratio', key, np.log((prev + 1.0e-8) / (field + 1.0e-8)))
                    if targetset == 'joint' and power == 2:
                        stage(tag + '_' + suffix, 'drug_mass', ma)
                        stage(tag + '_' + suffix, 'target_mass', mb)
        return local

    starts = [slice(first, min(first + 112, len(d))) for first in range(0, len(d), 112)]
    out = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for index, (sl, values) in enumerate(zip(starts, pool.map(batch, starts))):
            for key, column in values.items():
                if key not in out:
                    out[key] = np.empty(len(d), 'f')
                out[key][sl] = column
            if index % 40 == 0:
                log('coincidence', index + 1, len(starts))
    return out


def construct():
    d, t, g, y = packet()
    C, P = mats()
    groups = {}
    features = {}

    def extend(tag, data):
        groups[tag] = list(data)
        assert not set(data) & set(features)
        features.update(data)
        log(tag, len(data))

    for key, id in [('direct', d), ('aliases', g)]:
        extend(key, witness(id, t, y, P, np.bincount(id[:TR], minlength=int(id.max() + 1)), key))
    layer = coincident(C, P, d, t, y)
    for key in ('joint', 'motif', 'semantic'):
        extend(key, {k: v for k, v in layer.items() if k.startswith(key)})
    return pack(features)
