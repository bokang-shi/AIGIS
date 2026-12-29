"""Crossed molecular and receptor omissions, density controls, and multiset edge audits."""

import hashlib
import itertools
import numpy as np
import degree_sources22 as a

T, V, N, c = a.T, a.V, a.N, a.c
FOLDS = 5
SALT = 'F5-degree/connection/v1/'
RETAIN_SEED = 1981241
PERMUTE_SEED = 5578013
SETTINGS = ('cold', 'warm')
ROLES = tuple((i, j, h, k) for i in range(5) for j in range(5) for h, k in itertools.combinations(range(FOLDS), 2))
CELLS = tuple(itertools.product(range(5), range(5), range(FOLDS)))


def assignment(g):
    groups, inverse = np.unique(g, return_inverse=True)
    ids = [
        int.from_bytes(hashlib.sha256((SALT + str(int(k))).encode('ascii')).digest()[:8], 'big') % FOLDS for k in groups
    ]
    values = np.asarray(ids, 'i4')[inverse.ravel()]
    assert set(np.unique(values)) == set(range(FOLDS))
    return values


def pack(base, hist):
    prior = a.packet(base, hist)
    data = {k: prior[k] for k in ('d', 'g', 't', 'y', 'first', 'second')}
    data['chemical'] = assignment(data['g'])
    return data


def small(t, y):
    return 2 * t + y.astype(int)


def retained(p, available, strict, role):
    # Select a common number of source examples per receptor and outcome.
    # Within each stratum use a reproducible uniform permutation of candidates.
    group = small(p['t'][:T], p['y'])
    count = np.bincount(group[strict], minlength=4362)
    keys = np.random.default_rng([RETAIN_SEED, *role]).permutation(len(available))
    idx = np.lexsort((keys, group[available]))
    ordered = available[idx]
    n = np.bincount(group[ordered], minlength=len(count))
    positions = np.arange(len(ordered)) - (np.cumsum(n) - n)[group[ordered]]
    result = np.sort(ordered[positions < count[group[ordered]]])
    assert len(result) == len(strict)
    np.testing.assert_array_equal(np.bincount(group[result], minlength=len(count)), count)
    return result


def select(p, role):
    i, j, u, v = role
    assert u < v
    left = p['first'] == i
    right = p['second'] == j
    masked = (p['chemical'] == u) | (p['chemical'] == v)
    available = np.flatnonzero((~(left | right))[:T])
    query = np.flatnonzero((left ^ right) & masked)
    cold = available[~masked[available]]
    warm = retained(p, available, cold, role)
    assert len(cold) > 0 and len(query) > 0 and not np.intersect1d(p['g'][cold], p['g'][query]).size
    for rows in (cold, warm):
        assert not np.intersect1d(p['t'][rows], p['t'][query]).size
        assert rows.max() < T and np.unique(rows).size == len(rows)
    shared = np.intersect1d(cold, warm)
    seen = np.isin(p['g'][query], p['g'][warm])
    event = 2 * p['t'][cold] + p['y'][cold].astype(int)
    info = dict(
        A=i,
        B=j,
        molecule_first=u,
        molecule_second=v,
        pool=len(available),
        train=len(cold),
        report=int(p['y'][cold].sum()),
        retained_proteins=len(np.unique(p['t'][cold])),
        changed=len(cold) - len(shared),
        received=len(query),
        training_received=int(np.sum(query < T)),
        validation_received=int(np.sum((query >= T) & (query < T + V))),
        assessment_received=int(np.sum(query >= T + V)),
        cold_known=0,
        warm_known=int(seen.sum()),
        warm_known_assessment=int(np.sum(seen & (query >= T + V))),
        receiving_proteins_in_train=0,
        cold=c.vector(cold.astype('i4')),
        warm=c.vector(warm.astype('i4')),
        strata=c.vector(np.bincount(event, minlength=4362).astype('i4')),
        query=c.vector(query.astype('i4')),
    )
    return cold, warm, query, info


def groups(p):
    a, b, g = p['first'], p['second'], p['chemical']
    result = {}
    for key in CELLS:
        i, j, k = key
        mask = (a == i) & (b == j) & (g == k)
        fit = np.flatnonzero(mask[:T])
        issue = T + np.flatnonzero(mask[T:])
        assert len(fit) > 0 and len(issue) > 0
        result[key] = (fit, issue)
    return result


def key(i, j, u, v):
    return i, j, min(u, v), max(u, v)


def contexts(p, groups, cell):
    i, j, h = cell
    q = groups[cell][1]
    eligible = np.flatnonzero((p['first'][:T] != i) & (p['second'][:T] != j) & (p['chemical'][:T] != h))
    assert not np.intersect1d(p['g'][eligible], p['g'][q]).size
    assert not np.intersect1d(p['t'][eligible], p['t'][q]).size
    details = []
    checked = []
    for (l, k, m), (rows, _) in groups.items():
        if l == i or k == j or m == h:
            continue
        first = key(i, k, h, m)
        second = key(l, j, h, m)
        details.append((first, second, rows))
        checked.extend(rows)
    assert len(details) == 16 * (FOLDS - 1)
    np.testing.assert_array_equal(np.sort(checked), eligible)
    return eligible, q, details


def permutation(n, role, outcome):
    return np.random.default_rng([PERMUTE_SEED, *role, outcome]).permutation(n)


def strata(degree):
    cutoff = int(np.quantile(degree, 0.9, method='higher'))
    return [('all', 1), ('upper_decile', cutoff), ('largest', int(degree.max()))]


def turnover(d, t, order):
    # Count changed endpoint records and actual multiset changes. Repeated pair
    # instances are interchangeable for the second statistic.
    assert len(d) == len(t) == len(order)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(d)))
    pairs = np.r_[d * 2181 + t, d * 2181 + t[order]].astype('i8')
    keys, inv = np.unique(pairs, return_inverse=True)
    ref, ctrl = np.split(inv.ravel(), 2)
    listed = np.bincount(ref, minlength=len(keys))
    rewired = np.bincount(ctrl, minlength=len(keys))
    both = np.minimum(listed, rewired)
    changed_by_slot = t != t[order]
    rows = []
    for label, entity, idx in [('molecule', d, keys // 2181), ('protein', t, keys % 2181)]:
        degree = np.bincount(entity, minlength=4510 if label == 'molecule' else 2181)
        for subset, cutoff in strata(degree[degree > 0]):
            member = degree >= cutoff
            selection = member[idx]
            count = int(listed[selection].sum())
            assert count == int(rewired[selection].sum()) == int(member[entity].sum())
            fixed = int(both[selection].sum())
            true = int((listed[selection] > 0).sum())
            false = int((rewired[selection] > 0).sum())
            moved = int(changed_by_slot[member[entity]].sum())
            assert fixed <= count and 0 <= moved <= count and count - fixed <= moved
            rows.append(
                dict(
                    axis=label,
                    subset=subset,
                    minimum_degree=cutoff,
                    entities=int(member.sum()),
                    rows=count,
                    changed_slots=moved,
                    changed_pairs=count - fixed,
                    distinct_before=true,
                    distinct_after=false,
                    repeat_before=count - true,
                    repeat_after=count - false,
                )
            )
    assert rows[0]['changed_pairs'] == rows[3]['changed_pairs']
    return rows
