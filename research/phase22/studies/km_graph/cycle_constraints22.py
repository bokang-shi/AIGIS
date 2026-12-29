"""Fixed-table sign controls. All degrees are derived from the specified fit bank only."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def incidence(d, t):
    _, a = np.unique(d, return_inverse=True)
    _, b = np.unique(t, return_inverse=True)
    a, b = a.ravel(), b.ravel()
    b += a.max() + 1
    return a, b


def possible(d, t, y):
    a, b = incidence(d, t)
    h = y.astype(bool)
    u = np.where(h, a, b)
    v = np.where(h, b, a)
    n = int(b.max()) + 1
    _, inverse, count = np.unique(a.astype('i8') * n + b, return_counts=True, return_inverse=True)
    keep = count[inverse.ravel()] == 1
    graph = csr_matrix((np.ones(int(keep.sum()), 'i4'), (u[keep], v[keep])), shape=(n, n))
    _, components = connected_components(graph, directed=True, connection='strong')
    active = keep & (components[u] == components[v])
    # Any movable edge lies on a directed alternating cycle of the current table.
    # The converse holds by flipping exactly one such cycle, with every sign degree fixed.
    groups, sizes = np.unique(components[u[active]], return_counts=True)
    stats = dict(
        rows=len(y),
        positive=int(h.sum()),
        frozen=int((~keep).sum()),
        components=len(groups),
        eligible=int(active.sum()),
        mobile_positive=int(h[active].sum()),
        largest=int(np.max(sizes, initial=0)),
        chemicals=len(np.unique(d)),
        receptors=len(np.unique(t)),
        mixed_chemicals=len(np.intersect1d(d[h], d[~h])),
        mixed_receptors=len(np.intersect1d(t[h], t[~h])),
    )
    return active, stats


SEEDS = (73937, 216241, 693661)


def sums(d, t, y):
    return [np.bincount(key.astype('i8'), weights=np.asarray(y, 'd')).astype('i8') for key in (d, t)]


def optimise(d, t, y, active, rng, maximum=False):
    # The unsigned biadjacency incidence is equivalent to a directed incidence
    # after reversing the sign of all receptor constraints. Vertices are integral.
    import warnings
    from scipy.optimize import linprog, OptimizeWarning

    result = y.copy()
    n = int(active.sum())
    if not n:
        return result
    a, b = incidence(d[active], t[active])
    m = int(b.max()) + 1
    mat = csr_matrix((np.ones(2 * n), (np.r_[a, b], np.tile(np.arange(n), 2))), shape=(m, n))
    qty = mat @ y[active]
    cost = rng.uniform(-1.0, 1.0, size=n)
    if maximum:
        # Any one-edge difference dominates the entire tie break.
        cost = 2 * y[active].astype('d') - 1.0 + cost / (4 * n)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options detected.*')
        out = linprog(
            cost, A_eq=mat, b_eq=qty, bounds=(0, 1), method='highs-ds', options={'threads': 1, 'parallel': False}
        )
    if not out.success:
        raise RuntimeError(out.message)
    exact = np.rint(out.x)
    assert np.all(np.isin(exact, [0, 1])) and np.max(abs(exact - out.x)) < 1e-7
    np.testing.assert_array_equal(mat @ exact, qty)
    result[active] = exact.astype(result.dtype)
    return result


def subset_shuffle(signs, free, key, rng):
    result = signs.copy()
    mobile = np.flatnonzero(free)
    if key is None:
        result[mobile] = rng.permutation(signs[mobile])
    else:
        order = mobile[np.argsort(key[mobile], kind='stable')]
        parts = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
        for slots in parts:
            if len(slots) > 1:
                result[slots] = rng.permutation(signs[slots])
    return result


def assignments(d, t, y, key):
    movable, stats = possible(d, t, y)
    link = d.astype('i8') * int(t.max() + 1) + t
    _, inv, counts = np.unique(link, return_inverse=True, return_counts=True)
    free = counts[inv.ravel()] == 1
    assert np.all(free[movable])
    assert not np.intersect1d(link[y == 0], link[y == 1]).size
    original = sums(d, t, y)
    rng = np.random.default_rng([913331, *key])
    fields = {
        'aligned': y.copy(),
        'global': subset_shuffle(y, free, None, rng),
        'ligand': subset_shuffle(y, free, d, rng),
        'receptor': subset_shuffle(y, free, t, rng),
    }
    for h, seed in enumerate(SEEDS):
        fields[f'constrained{h}'] = optimise(d, t, y, movable, np.random.default_rng([seed, *key]))
    fields['maximal'] = optimise(d, t, y, movable, np.random.default_rng([313637, *key]), True)
    moves = {}
    for name, val in fields.items():
        assert np.array_equal(val[~free], y[~free]) and val.sum() == y.sum()
        assert not np.intersect1d(link[val == 0], link[val == 1]).size
        restricted = name.startswith('constrained') or name == 'maximal'
        if restricted:
            np.testing.assert_array_equal(val[~movable], y[~movable])
        current = sums(d, t, val)
        if restricted or name == 'ligand':
            np.testing.assert_array_equal(current[0], original[0])
        if restricted or name == 'receptor':
            np.testing.assert_array_equal(current[1], original[1])
        moves[name] = int(np.sum(y != val))
    for j in range(len(SEEDS)):
        assert moves[f'constrained{j}'] <= moves['maximal'] <= int(movable.sum())
    if movable.sum():
        assert moves['maximal'] >= 4
    else:
        assert moves['maximal'] == 0
    overlap = [int(np.sum(fields[f'constrained{i}'] != fields[f'constrained{j}'])) for i in range(3) for j in range(i)]
    return fields, dict(**stats, changes=moves, independent_distance=overlap)
