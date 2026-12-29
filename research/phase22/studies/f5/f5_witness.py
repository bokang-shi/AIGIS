"""Per-ligand strongest receptor matches, direct support and the frequency control."""

import hashlib

import numpy as np

from f5_data import ALL, TR, VA, check, gram, log, mats, pack, packet

WIDTH = 64
SIZES = (2181, 4510)
SIDES = ('reported', 'sampled')
REGIMES = ('aligned', 'rotated')
CHANNELS = ('blend', 'residue', 'context')
ANGLE = 7324491


def support(d, t, y):
    histories = []
    freq = []
    for flag in (1, 0):
        sub = np.flatnonzero(y == flag)
        exposure = np.zeros(SIZES, dtype='i2')
        np.add.at(exposure, (t[sub], d[sub]), 1)
        total = exposure.sum(0, dtype='i4')
        assert total.sum() == len(sub) and np.max(total) < 32000
        counts = total[None, :].astype('i2') - exposure
        assert np.min(counts) >= 0
        donors = np.flatnonzero(total)
        assert np.min((counts > 0).sum(1)) > WIDTH + 1
        order = sub[np.argsort(d[sub], kind='stable')]
        offsets = np.r_[0, total[donors].cumsum()[:-1]]
        assert np.array_equal(d[order][offsets], donors)
        histories.append((order, donors, offsets))
        freq.append(counts)
    return histories, freq


def matching(d, t, y):
    n = len(y)
    counts = np.bincount(t[:n], minlength=SIZES[0])
    present = np.flatnonzero(counts)
    with np.load(check('core', 'protein.npz'), allow_pickle=False) as archive:
        seq = archive['seq']
    priority = np.array(
        [int.from_bytes(hashlib.sha256((str(ANGLE) + '|' + str(x)).encode()).digest()[:8], 'little') for x in seq],
        dtype='u8',
    )
    bucket = np.floor(np.log2(np.maximum(counts, 1))).astype('i4')
    leaders = []
    for b in np.unique(bucket[present]):
        group = present[bucket[present] == b]
        leaders.append(group[np.argsort(priority[group], kind='stable')])
    # Delete the receiver before reassigning the donor's descriptor. The
    # relative frequency class of any other donor is unchanged by deletion.
    rotation = np.tile(np.arange(SIZES[0], dtype='i4'), (SIZES[0], 1))
    fixed = 0
    total = 0
    for q in range(SIZES[0]):
        for label in leaders:
            effective = label[label != q]
            size = len(effective)
            if size <= 1:
                fixed += size
            rotation[q, effective] = np.roll(effective, max(size // 2, 1))
            total += size
        valid = present[present != q]
        assert np.array_equal(np.sort(rotation[q, valid]), valid)
        assert np.array_equal(bucket[valid], bucket[rotation[q, valid]])
        assert rotation[q, q] == q
    assert fixed / total < 0.02
    return rotation, present, dict(changed=total - fixed, total=total, unchanged=fixed, seed=ANGLE)


def neighbours(C, d, t, history, count, check):
    _, donors, _ = history
    # At most one same-input ligand and all ligands unique to the removed
    # target can be unavailable. Retain enough sorted donors for all queries.
    max_drop = int((count[:, donors] == 0).sum(1).max())
    width = WIDTH + 1 + max_drop
    assert width <= len(donors)
    order = np.empty((len(C), width), dtype='i4')
    for first in range(0, len(C), 256):
        block = slice(first, first + 256)
        order[block] = donors[np.argsort(-C[block][:, donors], axis=1, kind='stable')[:, :width]]
    keep = np.empty((len(d), WIDTH), dtype='i4')
    for i in range(0, len(d), 256):
        idx = slice(i, i + 256)
        bank = order[d[idx]]
        suitable = (d[idx, None] != bank) & (count[t[idx, None], bank] > 0)
        hit = suitable & (np.cumsum(suitable, axis=1) <= WIDTH)
        assert (hit.sum(1) == WIDTH).all()
        keep[idx] = bank[hit].reshape(-1, WIDTH)
    x = C[d[:, None], keep]
    assert np.all(x[:, 1:] <= x[:, :-1]) and not np.any(keep == d[:, None])
    for i in check:
        ok = count[t[i]] > 0
        ok[d[i]] = False
        basis = np.flatnonzero(ok)
        direct = basis[np.argsort(-C[d[i], basis], kind='stable')[:WIDTH]]
        assert np.array_equal(keep[i], direct)
    return keep, x


def best_profile(H, t, history, count, present):
    # H has a negative diagonal sentinel. Every included strength is nonnegative.
    order, donors, offsets = history
    best = np.zeros(SIZES, dtype='f')
    surprise = np.zeros(SIZES, dtype='f')
    warm = np.isin(np.arange(len(H)), present)
    strength = H[:, present]
    ordered = np.sort(strength, axis=1)
    for i in range(0, len(H), 96):
        rows = np.arange(i, min(i + 96, len(H)))
        all_scores = H[np.ix_(rows, t[order])]
        value = np.maximum(0, np.maximum.reduceat(all_scores, offsets, axis=1))
        assert np.max(value) <= 1.00001
        best[np.ix_(rows, donors)] = value
        for j, q in enumerate(rows):
            size = count[q, donors].astype('d')
            degrees = len(present) - int(warm[q])
            close = len(present) - np.searchsorted(ordered[q], value[j], side='left')
            tail = close / degrees
            assert np.all((tail[size > 0] > 0) & (tail[size > 0] <= 1.0))
            chance = 1.0 - (1.0 - tail) ** np.maximum(1.0, size)
            surprise[q, donors] = np.where(size > 0, -np.log(np.maximum(chance, 1.0e-12)), 0.0)
    assert np.isfinite(best).all() and np.isfinite(surprise).all()
    return best, surprise


def chemistry(views, counts, d, t, g, y):
    columns = {}

    def add(name, val):
        columns['chem_' + name] = np.asarray(val, 'f')

    direct = []
    for side, frequency in zip(SIDES, counts):
        values = frequency[t, d].astype('f')
        direct.append(values)
        add(side + '_same', values)
    add('support', direct[0] + direct[1])
    add('odds', np.log((direct[0] + 0.5) / (direct[1] + 0.5)))
    for view, pair in enumerate(views):
        for side, frequency, (lig, s) in zip(SIDES, counts, pair):
            fields = 'v' + str(view) + '_' + side + '_'
            richness = frequency[t[:, None], lig]
            assert np.min(richness) > 0
            add(fields + 'peak', s[:, 0])
            add(fields + 'first4', s[:, :4].mean(1))
            add(fields + 'mean', s.mean(1))
            add(fields + 'relative', s[:, 0] / (s[:, -1] + 0.05))
            add(fields + 'opportunities', np.log1p(richness).mean(1))
            ws = s * s
            add(fields + 'density', (ws * np.log1p(richness)).sum(1) / (ws.sum(1) + 1.0e-6))
            add(fields + 'mass', ws.sum(1))
    return columns


def measurement(d, t, y, views, counts, history, receiver, present, check):
    dest = {}
    n = len(y)
    ops = 0

    def put(name, value):
        assert name not in dest
        col = np.asarray(value, dtype='f')
        assert col.shape == d.shape and np.isfinite(col).all(), name
        dest[name] = col

    for k, side in enumerate(SIDES):
        profile, tail = best_profile(receiver, t, history[k], counts[k], present)
        for key, column in (('direct_peak', profile), ('direct_lift', tail)):
            put(side + '_' + key, column[t, d])
        for j, neighbors in enumerate(views):
            ligand, C = neighbors[k]
            h = profile[t[:, None], ligand]
            z = tail[t[:, None], ligand]
            mass = C * h
            high4 = np.partition(mass, -4, axis=1)[:, -4:]
            winner = np.argmax(mass, axis=1)
            row = np.arange(len(t))
            fields = dict(
                peak=mass[row, winner],
                top4=high4.mean(1),
                touched=h.max(1),
                chem=C[row, winner],
                bio=h[row, winner],
                coverage=mass.sum(1) ** 2 / ((mass * mass).sum(1) + 1.0e-8),
                rank=(C * z).max(1),
                signal=(np.square(C) * z).sum(1) / (np.square(C).sum(1) + 1.0e-8),
                coherent=np.minimum(C, h).max(1),
                strong=np.sum(mass**4, axis=1),
            )
            for part, column in fields.items():
                dest_key = f'v{j}_{side}_{part}'
                put(dest_key, column)
                if k == 1 and part in ('peak', 'top4', 'rank', 'signal', 'coherent'):
                    prev = dest[f'v{j}_{SIDES[0]}_{part}']
                    put(f'v{j}_contrast_{part}', prev - column)
            for a in check:
                q = t[a]
                lid = d[a]
                valid = present[present != q]
                for drug in (lid, ligand[a, 0], ligand[a, 8], ligand[a, 63]):
                    ref = (d[:n] == drug) & (t[:n] != q) & (y == 1 - k)
                    direct = receiver[q, t[:n][ref]]
                    assert np.sum(ref) == counts[k][q, drug]
                    true = direct.max(initial=0.0)
                    surprise = 0.0
                    if ref.any():
                        prob = np.mean(receiver[q, valid] >= true)
                        surprise = -np.log(1.0 - (1 - prob) ** ref.sum())
                    assert abs(true - profile[q, drug]) < 1.0e-6 and abs(surprise - tail[q, drug]) < 1.0e-5
                    ops += 1
        del profile, tail
    return dest, ops


def construct():
    d, t, g, y = packet()
    idx = np.arange(ALL, dtype='i4')
    n = len(y)
    samples = np.unique(
        np.r_[
            0,
            n // 2,
            n - 1,
            n,
            len(idx) - 1,
            np.flatnonzero((idx >= TR) & (idx < TR + VA))[:2],
            np.flatnonzero(idx >= TR + VA)[::509][:3],
        ]
    )
    records, counts = support(d, t, y)
    rotation, known, reassign = matching(d, t, y)
    log('full reference', n, len(d), reassign)
    views = []
    for j in range(5):
        C = gram('c' + str(j))
        assert C.shape == (SIZES[-1], SIZES[-1])
        banks = [neighbours(C, d, t, hist, freq, samples) for hist, freq in zip(records, counts)]
        views.append(banks)
        del C
        log('neighbours', j)
    chem = chemistry(views, counts, d, t, g, y)
    baseline = list(chem)
    _, P = mats()
    del _
    samples0 = 0
    groups = {}
    for kind in REGIMES:
        groups[kind] = []
        for channel in CHANNELS:
            W = P[channel].copy()
            if kind == 'rotated':
                W = np.take_along_axis(W, rotation, axis=1)
            np.fill_diagonal(W, -1.0)
            assert np.all(W.diagonal() == -1.0)
            q, verification = measurement(d, t, y, views, counts, records, W, known, samples)
            samples0 += verification
            for name, x in q.items():
                label = kind + '_' + channel + '_' + name
                assert label not in chem
                chem[label] = x
                groups[kind].append(label)
            log(kind, channel, len(q), verification)
            del W, q
    assert [k.removeprefix('aligned_') for k in groups['aligned']] == [
        k.removeprefix('rotated_') for k in groups['rotated']
    ]
    assert len(baseline) == 74 and len(groups['aligned']) == len(groups['rotated']) == 387
    assert reassign['total'] == 3801920 and reassign['changed'] == 3801918
    assert samples0 == 2160
    return pack(chem)
