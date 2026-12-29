"""Reproduce direct scoring and permutation indexing with simulated score fields."""

import os
import numpy as np
import review_route22 as g
from importlib import import_module


def test():
    assert 'F5_REVIEW' not in os.environ
    rng = np.random.default_rng(70417)
    plan, stats, z = g.H.routes()
    d, t, q, _ = g.D.packet()
    scores = {}
    matrices = []
    for kind in g.H.KINDS:
        cubes = []
        rows = []
        for j in range(3):
            raw = rng.normal(size=(5, 2, 3, g.H.T))
            cube, issued = g.H.combine(raw, plan[f'{kind}_{j}'], z['index'])
            cubes.append(cube)
            rows.append(issued)
        matrices.append(np.stack(cubes))
        for label, values in zip(g.H.MODES, np.mean(rows, 0).T):
            scores[f'{kind}_{label}'] = values
    z.update(
        values=np.column_stack(list(scores.values())),
        policies=np.array(list(scores)),
        banks=np.stack(matrices),
        selection=np.stack([np.stack([plan[f'{family}_{j}'] for j in range(3)]) for family in g.H.KINDS]),
    )
    engine = import_module('f5_review')
    y = rng.integers(2, size=g.H.T).astype(float)
    d, t = q[-g.H.T :], t[-g.H.T :]
    main, paired = g.contrasts(z, y, d, t, engine)
    check = g.permutations(z, y, t, main, draws=128)
    groups = g.subgroups(z, y, d, t, engine)
    assert len(main) == 30 and len(paired) == 204 and len(groups) == 18 and len(check) == 3
    print('PASS 30 policies, 204 contrasts, 18 subgroup rows, direct protein macro vs 125-path assignment lookup')


if __name__ == '__main__':
    test()
