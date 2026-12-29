"""Degree-normalised walks and matched receptor permutations on one legal reference bank."""

import numpy as np
from scipy import sparse
import degree_edges22 as e

c = e.c
BATCH = 72
POWERS = (1, 4)
FIELDS = (
    'chemical_density',
    'protein_density',
    'stationary',
    'one',
    'one_excess',
    'three',
    'three_excess',
    'five',
    'five_excess',
    'nonreturn_three',
    'nonreturn_five',
    'null_one',
    'null_one_excess',
    'null_three',
    'null_three_excess',
    'null_five',
    'null_five_excess',
    'null_nonreturn_three',
    'null_nonreturn_five',
)
SHAPE = (2, len(POWERS), len(FIELDS))


def incidence(k, n):
    size = len(k)
    return sparse.csr_matrix((np.ones(size), (k, np.arange(size))), shape=(n, size))


class Relation:
    def __init__(self, left, right, num_left, num_right):
        assert len(left) == len(right) > 0
        a = sparse.csr_matrix((np.ones(len(left)), (left, right)), shape=(num_left, num_right))
        a.sum_duplicates()
        a.sort_indices()
        dep = np.asarray(a.sum(1)).ravel()
        span = np.asarray(a.sum(0)).ravel()
        assert np.all(dep > 0) and np.all(span > 0) and dep.sum() == span.sum() == len(left)
        self.d = dep
        self.t = span
        self.stationary_left = np.sqrt(dep / len(left))
        self.stationary_right = np.sqrt(span / len(left))
        row, col = a.nonzero()
        self.row = row
        self.col = col
        # Ordered endpoint pairs with multiplicity. Non-return excludes immediate
        # reversal to the preceding vertex, including parallel copies.
        a.data /= np.sqrt(dep[row] * span[col])
        self.w = a.data[:, None]
        self.uv = a
        self.vu = a.T.tocsr()
        self.source = incidence(row, len(dep))
        self.target = incidence(col, len(span))

    def expectation(self, x, z):
        l = (self.stationary_left[:, None] * x).sum(0)
        r = (self.stationary_right[:, None] * z).sum(0)
        return l * r

    def walk(self, x, z):
        def score(vector):
            return (vector * z).sum(0)

        a = self.vu @ x
        b = self.vu @ (self.uv @ a)
        d = self.vu @ (self.uv @ b)
        active = self.w * x[self.row]
        result = [score(v) for v in (a, b, d)]
        for _ in range(2):
            # Exclude the edge just traversed from each of the next two steps.
            active = self.w * ((self.target @ active)[self.col] - active)
            active = self.w * ((self.source @ active)[self.row] - active)
            result.append(score(self.target @ active))
        return np.stack(result, axis=-1)


def evaluate(left, right, record, reassigned):
    # Inputs arrive as the unnormalised similarity profiles over unique endpoints.
    def unit(x):
        return x / np.maximum(1e-14, np.sqrt((x * x).sum(0)))[None, :]

    panels = []
    for power in POWERS:
        x = left**power
        z = right**power
        a = np.log1p((record.d[:, None] * x).sum(0))
        b = np.log1p((record.t[:, None] * z).sum(0))
        x, z = unit(x), unit(z)
        expected = record.expectation(x, z)
        parts = [a, b, expected]
        for graph in (record, reassigned):
            first, third, fifth, short, long = graph.walk(x, z).T
            assert (first >= 0).all() and (first <= 1 + 1e-10).all()
            assert (short >= -1e-10).all() and (short <= third + 1e-10).all()
            assert (long >= -1e-10).all() and (long <= fifth + 1e-10).all()
            parts.extend([first, first - expected, third, third - expected, fifth, fifth - expected, short, long])
        panels.append(np.column_stack(parts))
    return np.stack(panels, axis=1).astype('f')


def histories(p, chem, prot, folder, i, j, entry):
    bank, q, expected = e.schema(p, i, j)
    assert c.vector(bank.astype('i4')) == entry['fit']
    assert c.vector(q.astype('i4')) == entry['query']
    fields = np.empty((len(q), *SHAPE), 'f')
    profile = []
    for k in (0, 1):
        rows = bank[p['y'][bank] == k]
        order = np.random.default_rng([e.SEED, i, j, k]).permutation(len(rows))
        assert c.vector(order.astype('i4')) == entry['permutations'][k]
        raw_d, di = np.unique(p['d'][rows], return_inverse=True)
        raw_t, ti = np.unique(p['t'][rows], return_inverse=True)
        di = di.ravel()
        ti = ti.ravel()
        left = Relation(di, ti, len(raw_d), len(raw_t))
        right = Relation(di, ti[order], len(raw_d), len(raw_t))
        np.testing.assert_array_equal(left.d, right.d)
        np.testing.assert_array_equal(left.t, right.t)
        profile.append(
            dict(
                outcome=k,
                training=len(rows),
                molecules=len(raw_d),
                proteins=len(raw_t),
                edges=len(left.w),
                control_edges=len(right.w),
                molecule_degrees=c.vector(left.d.astype('i4')),
                receptor_degrees=c.vector(left.t.astype('i4')),
            )
        )
        for start in range(0, len(q), BATCH):
            use = slice(start, start + BATCH)
            a = chem[np.ix_(raw_d, p['d'][q[use]])].astype('d')
            b = prot[np.ix_(raw_t, p['t'][q[use]])].astype('d')
            fields[use, k] = evaluate(a, b, left, right)
    assert np.isfinite(fields).all()
    k = folder / f'paths_{i}_{j}.npy'
    if not k.exists():
        tmp = k.with_suffix('.part')
        with tmp.open('wb') as f:
            np.save(f, fields, allow_pickle=False)
        tmp.replace(k)
    np.testing.assert_array_equal(load(folder, i, j), fields)
    return dict(A=i, B=j, values=c.vector(fields), profiles=profile, query=entry['query'], fit=entry['fit'])


def load(folder, i, j):
    return np.load(folder / f'paths_{i}_{j}.npy', allow_pickle=False, mmap_mode='r')


def gathered(p, groups, folder, i, j, proof):
    test = groups[i, j][1]
    shape = (2, *SHAPE)
    donor = np.full((e.T, *shape), np.nan, 'f')
    held = []
    reference = {}
    for rec in proof:
        l, k = rec['donor_A'], rec['donor_B']
        rows = groups[l, k][0]
        values = []
        for idx, role in enumerate([(i, k), (l, j)]):
            if role not in reference:
                known, q, _ = e.schema(p, *role)
                ix = np.full(c.SIZE, -1, 'i4')
                ix[q] = np.arange(len(q))
                reference[role] = (ix, load(folder, *role), c.vector(known.astype('i4')))
            ix, data, sig = reference[role]
            assert sig == rec['left_fit' if not idx else 'right_fit']
            assert ix[rows].min() >= 0 and ix[test].min() >= 0
            donor[rows, idx] = data[ix[rows]]
            values.append(data[ix[test]])
        held.append(np.stack(values, axis=1))
    assert len(reference) == 8 and len(held) == 16
    use = np.flatnonzero((p['first'][: e.T] != i) & (p['second'][: e.T] != j))
    assert np.array_equal(np.where(np.isfinite(donor.reshape(e.T, -1)).any(1))[0], use)
    assert np.isfinite(donor[use]).all()
    return donor[use], np.concatenate(held, axis=0)
