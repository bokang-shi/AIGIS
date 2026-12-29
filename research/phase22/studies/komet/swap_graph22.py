"""Degree-preserving exchange chains on a two-colour bipartite graph.

An existing repeated or cross-outcome connectivity pair cannot move. A proposed
endpoint must be free in both layers, including all immobile slots.
"""

from collections import Counter
import numpy as np
import cold_roles22 as r

SEEDS = (827707, 269131, 581303)
MARKS = (1, 5, 10, 20)
c = r.c


def code(d, t):
    assert d.shape == t.shape and np.min(t) >= 0 and np.max(t) < 2181
    return d.astype('i8') * 2181 + t


def conflicts(packet, bank):
    d, g, t, y = (packet[k][bank] for k in ('d', 'g', 't', 'y'))
    allcodes = code(g, t)
    both = np.intersect1d(allcodes[y == 0], allcodes[y == 1])
    raw = code(d, t)
    assert not np.intersect1d(raw[y == 0], raw[y == 1]).size
    return np.isin(allcodes, both)


def describe(g, t, y):
    keys, inv, n = np.unique(code(g, t), return_inverse=True, return_counts=True)
    freeze = n[inv.ravel()] > 1
    sides = [code(g[y == k], t[y == k]) for k in (0, 1)]
    bad = np.intersect1d(*sides)
    repeat = keys[n > 1]
    records = Counter((int(g[k]), int(t[k]), int(y[k])) for k in np.flatnonzero(freeze))
    clean = dict(
        conflicts=len(bad),
        conflicting_slots=int(np.isin(code(g, t), bad).sum()),
        repeated_pairs=len(repeat),
        frozen_slots=int(freeze.sum()),
        occupied=len(keys),
        multiplicity_surplus=len(t) - len(keys),
    )
    return freeze, records, clean


def distance(source, target):
    a = Counter(source.tolist())
    b = Counter(target.tolist())
    return len(source) - sum((a & b).values())


def sample(p, bank, role, seed):
    d, g, t, y = (p[k][bank] for k in ('d', 'g', 't', 'y'))
    assert len(g) > 0 and set(np.unique(y)) == {0, 1}
    freeze, source, profile = describe(g, t, y)
    occupied = set(code(g, t).tolist())
    assert len(occupied) == profile['occupied']
    rng = np.random.default_rng([seed, *role])
    mobile = [np.flatnonzero((y == k) & ~freeze) for k in (0, 1)]
    groups = [np.flatnonzero(y == k) for k in (0, 1)]
    current = t.tolist()
    root = (g.astype('i8') * 2181).tolist()
    order = list(range(len(t)))
    counts = np.zeros(2, 'i8')
    attempts = np.zeros(2, 'i8')
    touched = np.zeros(len(bank), bool)
    watch = []
    prior = 0
    # Randomised proposals are independent of the current endpoints. Class order
    # alternates by round and seed. Invalid proposals are self-transitions.
    for swept in MARKS:
        for j in range(prior, swept):
            for k in (0, 1) if (seed + j) % 2 else (1, 0):
                subset = mobile[k]
                size = len(subset)
                if size < 2:
                    continue
                pairs = subset[rng.integers(size, size=(size, 2))]
                for left, right in pairs.tolist():
                    a, b = root[left], root[right]
                    x, z = current[left], current[right]
                    if a == b or x == z or a + z in occupied or b + x in occupied:
                        continue
                    occupied.remove(a + x)
                    occupied.remove(b + z)
                    occupied.add(a + z)
                    occupied.add(b + x)
                    order[left], order[right] = order[right], order[left]
                    current[left], current[right] = z, x
                    counts[k] += 1
                    touched[left] = touched[right] = True
                attempts[k] += size
        new = np.asarray(current, dtype=t.dtype)
        assert set(code(g, new).tolist()) == occupied
        for k, rows in enumerate(groups):
            num = len(mobile[k])
            watch.append(
                dict(
                    sweep=swept,
                    outcome=k,
                    proposals=int(attempts[k]),
                    accepted=int(counts[k]),
                    mobile=num,
                    touched=int(touched[rows].sum()),
                    changed_slots=int(np.sum(t[rows] != new[rows])),
                    changed_unique=distance(code(g[rows], t[rows]), code(g[rows], new[rows])),
                    eligible=len(rows),
                )
            )
        prior = swept
    frozen, measured, after = describe(g, new, y)
    np.testing.assert_array_equal(frozen, freeze)
    assert source == measured and after == profile
    assert np.array_equal(new[freeze], t[freeze])
    assert np.array_equal(new, t[order]) and np.array_equal(y, y[order])
    assert not np.intersect1d(code(d[y == 0], new[y == 0]), code(d[y == 1], new[y == 1])).size
    proof = []
    changes = []
    perm = []
    for k, rows in enumerate(groups):
        sub = np.searchsorted(rows, np.asarray(order)[rows])
        np.testing.assert_array_equal(np.sort(sub), np.arange(len(rows)))
        np.testing.assert_array_equal(t[rows][sub], new[rows])
        lengths = [np.bincount(x[rows]).astype('i4') for x in (g, d, t)]
        np.testing.assert_array_equal(lengths[2], np.bincount(new[rows]))
        for identity, x in (('molecule', d), ('connectivity', g)):
            before = code(x[rows], t[rows])
            final = code(x[rows], new[rows])
            assert len(np.unique(final)) == len(np.unique(before))
            stats = r.turnover(x[rows], t[rows], sub)
            changes.extend([dict(outcome=k, unit=identity, **row) for row in stats])
        perm.append(sub)
        proof.append(
            dict(
                outcome=k,
                training=len(rows),
                movable=len(mobile[k]),
                unvisited=len(mobile[k]) - int(touched[rows].sum()),
                frozen=int(freeze[rows].sum()),
                receptor=c.vector(lengths[2]),
                connectivity=c.vector(lengths[0]),
                chemical=c.vector(lengths[1]),
                accepted=int(counts[k]),
                proposed=int(attempts[k]),
                permutation=c.vector(sub.astype('i4')),
            )
        )
    details = dict(seed=seed, plan=profile, gates=proof, trace=watch, turnover=changes)
    return perm, details


def audit(p, bank, role):
    swap = []
    proof = []
    for seed in SEEDS:
        moves, checks = sample(p, bank, role, seed)
        swap.append(moves)
        proof.append(checks)
    pairs = []
    for j in range(len(SEEDS)):
        for k in range(j):
            for label in (0, 1):
                rows = bank[p['y'][bank] == label]
                a, b = swap[j][label], swap[k][label]
                x, t = p['g'][rows], p['t'][rows]
                pairs.append(
                    dict(
                        first=SEEDS[k],
                        second=SEEDS[j],
                        outcome=label,
                        rows=len(rows),
                        changed_pairs=distance(code(x, t[a]), code(x, t[b])),
                        changed_slots=int(np.sum(t[a] != t[b])),
                    )
                )
    return swap, dict(A=role[0], B=role[1], fit=c.vector(bank.astype('i4')), runs=proof, distances=pairs)
