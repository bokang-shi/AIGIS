"""Exhaustive tiny fixed-slate controls."""

import itertools
import numpy as np
import cycle_constraints22 as g


def invariant():
    # A full 3×3 panel including a long alternating cycle.
    d = np.repeat(np.arange(3), 3)
    t = np.tile(np.arange(3), 3)
    total = np.asarray(list(itertools.product([0, 1], repeat=len(d))), dtype='i4')
    rows = total.reshape(-1, 3, 3).sum(2)
    cols = total.reshape(-1, 3, 3).sum(1)
    for j, y in enumerate(total):
        permitted = total[np.all(rows == rows[j], axis=1) & np.all(cols == cols[j], axis=1)]
        possible, info = g.possible(d, t, y)
        truth = (permitted != y).any(0)
        np.testing.assert_array_equal(possible, truth)
        if j % 29 == 0 or j in (84, 98, 273):
            bank, profile = g.assignments(d, t, y, (5, j))
            for k in ('maximal', 'constrained0', 'constrained1', 'constrained2'):
                assert np.any(np.all(permitted == bank[k], axis=1))
            assert profile['changes']['maximal'] == int((permitted != y).sum(1).max())
    # Six-edge ring with no four-edge swap has exactly two valid orientations.
    d = np.array([0, 0, 1, 1, 2, 2])
    t = np.array([0, 1, 1, 2, 2, 0])
    y = np.array([1, 0, 1, 0, 1, 0])
    bank, proof = g.assignments(d, t, y, (2541, 5430))
    np.testing.assert_array_equal(bank['maximal'], 1 - y)
    assert proof['eligible'] == 6
    # A closed edge multiplicity must not become a new contradictory class.
    bank, proof = g.assignments(np.r_[d, 0], np.r_[t, 0], np.r_[y, 1], (52, 4))
    assert proof['frozen'] == 2 and proof['eligible'] == 0


if __name__ == '__main__':
    invariant()
    print('All 512 binary slates and constrained examples passed')
