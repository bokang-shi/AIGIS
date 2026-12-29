"""Construct paired contexts from the two off-diagonal omitted-group references."""

import numpy as np
import controls_km22 as shared

h, D, c = shared.h, shared.D, shared.c
T, V, N = c.TRAIN, c.VALID, c.ASSESS
ROOT = shared.ROOT / 'reciprocal'
CUT = 3917081
ARMS = ('scores', 'support', 'shuffled', 'rank', 'tail')
UNFIT = ('mean', 'cautious')
COMBINED = ('ensemble', 'lower')
SUPPORT = ('reported', 'distinct', 'unreported', 'protein')
LOSS = ('specific', 'ranking')


def packet():
    raw = h.load()
    assert raw['y'].shape == (T,)
    with np.load(D.check('core', 'protein.npz'), allow_pickle=False) as z:
        order = h.prior.foundation.assign(z['seq'], CUT) % 2 == 0
    t = raw['t']
    return dict(**raw, first=raw['A'][t], second=raw['B'][t], exchange=order[t])


def partitions(p):
    a, b = p['first'], p['second']
    return {
        (i, j): (np.flatnonzero((a[:T] == i) & (b[:T] == j)), T + np.flatnonzero((a[T:] == i) & (b[T:] == j)))
        for i in range(5)
        for j in range(5)
    }


def trace(p, groups, i, j):
    _, target = groups[i, j]
    a, b, t = p['first'], p['second'], p['t']
    assert len(target) > 0 and target.min() >= T and (target < T + V).any() and (target >= T + V).any()
    outer = np.flatnonzero((a[:T] != i) & (b[:T] != j))
    assert not np.intersect1d(t[outer], t[target]).size
    checks = []
    for (l, k), (rows, _) in groups.items():
        if l == i or k == j:
            continue
        assert len(rows) > 0 and rows.max() < T
        left = np.flatnonzero((a[:T] != i) & (b[:T] != k))
        right = np.flatnonzero((a[:T] != l) & (b[:T] != j))
        assert not np.intersect1d(t[rows], t[target]).size
        joint = np.r_[t[rows], t[target]]
        for side in (left, right):
            assert not np.intersect1d(t[side], joint).size
        assert np.all(a[rows] == l) and np.all(b[rows] == k)
        assert np.all(a[target] == i) and np.all(b[target] == j)
        checks.append(
            dict(
                A=i,
                B=j,
                donor_A=l,
                donor_B=k,
                calibration_rows=len(outer),
                context_rows=len(rows),
                validation=int(np.sum(target < T + V)),
                assessment=int(np.sum(target >= T + V)),
                training_proteins=len(np.unique(t[outer])),
                receiving_proteins=len(np.unique(t[target])),
                left_rows=len(left),
                right_rows=len(right),
                outcome_overlap=0,
                calibration=c.vector(outer.astype('i4')),
                destination=c.vector(target.astype('i4')),
                donor=c.vector(rows.astype('i4')),
                left_fit=c.vector(left.astype('i4')),
                right_fit=c.vector(right.astype('i4')),
            )
        )
    assert len(checks) == 16 and sum(x['context_rows'] for x in checks) == len(outer)
    return checks


def element(p, rows, side, omission):
    z = p[side + '_margins'][:, omission][:, :, rows].transpose(2, 0, 1)
    h = p[side + '_signals'][rows][:, :, np.arange(5) != omission].max(2)
    assert z.shape == (len(rows), 2, 3) and h.shape == (len(rows), 4)
    assert np.isfinite(z).all() and h.min() >= 0 and h.max() <= 1.00001
    return z, h


def derive(z, s, exchange):
    # Group, bank, within-bank loss, seed. No input identifies the order of the two banks.
    assert z.ndim == 4 and z.shape[1:] == (2, 2, 3) and s.shape == (len(z), 2, 4)
    assert exchange.shape == (len(z),) and exchange.dtype == bool
    avg = z.mean(3)
    sigma = z.std(3)
    allmean = avg.mean(1)
    allvar = np.square(sigma).mean(1) + np.square(avg[:, 0] - avg[:, 1]) / 4
    base = (allmean - np.sqrt(allvar)).min(1)
    paired = (avg - sigma).min(2)

    def describe(v):
        return v.mean(1), abs(v[:, 0] - v[:, 1])

    core = dict(
        offset=base,
        pooled=allmean.mean(1),
        spread=abs(allmean[:, 0] - allmean[:, 1]),
        lower=paired.min(1),
        upper=paired.max(1),
        discordance=abs(paired[:, 0] - paired[:, 1]),
    )
    for j, loss in enumerate(LOSS):
        for title, pair in (
            ('margin', avg[:, :, j]),
            ('noise', sigma[:, :, j]),
            ('cautious', avg[:, :, j] - sigma[:, :, j]),
        ):
            common, diff = describe(pair)
            core[loss + '_' + title] = common
            core[loss + '_' + title + '_absdiff'] = diff
    q = s.astype('d')
    support = {}
    paired_fields = {}
    directions = [paired, avg[:, :, 0], avg[:, :, 1]]
    for j, label in enumerate(SUPPORT):
        v = q[:, :, j]
        support[label + '_mean'], support[label + '_absdiff'] = describe(v)
        for loss, term in zip(('offset', *LOSS), directions, strict=True):
            paired_fields[label + '_' + loss] = (term[:, 0] - term[:, 1]) * (v[:, 0] - v[:, 1])
    a = np.column_stack(list(core.values())).astype('f')
    b = np.column_stack(list(support.values())).astype('f')
    x = np.column_stack(list(paired_fields.values())).astype('f')
    normal = np.column_stack((a, b, x))
    broken = np.column_stack((a, b, np.where(exchange[:, None], -x, x)))
    assert a.shape[1] == 18 and normal.shape[1] == broken.shape[1] == 38
    assert np.isfinite(normal).all()
    return dict(
        scores=a,
        support=normal,
        shuffled=broken,
        mean=core['pooled'],
        cautious=base,
        fields=list(core) + list(support) + list(paired_fields),
    )


def context(p, groups, i, j):
    proof = trace(p, groups, i, j)
    q = groups[i, j][1]
    calibration = np.flatnonzero((p['first'][:T] != i) & (p['second'][:T] != j))
    train_z = np.full((T, 2, 2, 3), np.nan)
    train_h = np.full((T, 2, 4), np.nan, 'f')
    seen = np.zeros(T, 'i4')
    zq = []
    hq = []
    weights = []
    for record in proof:
        l, k = record['donor_A'], record['donor_B']
        donor = groups[l, k][0]
        # The orientation swaps on purpose. In both cases the first bank excludes
        # A_i and B_k while the second excludes A_l and B_j.
        for column, (src, omit) in enumerate([('B', i), ('A', j)]):
            margin, affinity = element(p, donor, src, omit)
            train_z[donor, column] = margin
            train_h[donor, column] = affinity
        seen[donor] += 1
        left, sa = element(p, q, 'A', k)
        right, sb = element(p, q, 'B', l)
        zq.append(np.stack((left, right), 1))
        hq.append(np.stack((sa, sb), 1))
        weights.append(len(donor))
    assert np.all(seen <= 1)
    np.testing.assert_array_equal(np.flatnonzero(seen), calibration)
    assert np.isnan(train_z[seen == 0]).all() and np.isnan(train_h[seen == 0]).all()
    w = np.asarray(weights, 'd') / len(calibration)
    assert abs(w.sum() - 1) < 1e-14 and w.min() > 0
    train = derive(train_z[calibration], train_h[calibration], p['exchange'][calibration])
    test = derive(np.vstack(zq), np.vstack(hq), np.tile(p['exchange'][q], len(w)))
    assert train['fields'] == test['fields']
    return train, test, calibration, q, w, proof
