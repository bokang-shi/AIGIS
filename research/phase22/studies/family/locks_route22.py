"""Choose legal omission banks using only pre-existing receiver affinities."""

import os
import numpy as np
import retrieve_route22 as R
import assignment_family22 as A

D = R.D
T = D.TE
KINDS = A.KINDS
FOLDER = R.REPORT / 'locked'
MODES = (
    'keep',
    'level2',
    'level3',
    'level4',
    'omit',
    'assigned',
    'hash',
    'consensus',
    'shuffled_keep',
    'shuffled_omit',
)
SEED = 728247
DRAWS = 4096


def draw_ids(groups, rng):
    order = np.arange(len(groups))
    for key in np.unique(groups):
        rows = np.flatnonzero(groups == key)
        order[rows] = rng.permutation(rows)
    assert np.array_equal(groups[order], groups)
    return order


def model_choice(mass, seed):
    order = ((seed[:, None] % 5).astype('i4') + np.arange(5)) % 5
    indices = np.arange(len(seed))
    z = np.take_along_axis(mass, order, axis=1)
    best = order[indices, z.argmin(1)]
    worst = order[indices, z.argmax(1)]
    assert np.all(best != worst)
    targets = np.take_along_axis(order, np.argsort(z, axis=1, kind='stable'), axis=1)
    internal = (targets != best[:, None]) & (targets != worst[:, None])
    policy = np.column_stack([best, targets[internal].reshape(len(seed), 3), worst])
    np.testing.assert_array_equal(np.sort(policy, 1), np.broadcast_to(np.arange(5), policy.shape))
    arranged = np.take_along_axis(mass, policy, axis=1)
    assert np.all(np.diff(arranged, axis=1) >= 0)
    return policy


def routes():
    raw = A.read_rows(R.r.INPUT)
    t = raw[1]
    current = t[-T:]
    receptors, lookup, count = np.unique(current, return_inverse=True, return_counts=True)
    lookup = lookup.ravel()
    assert len(receptors) == 436
    eligible = np.unique(t[: D.TR])
    assert not np.intersect1d(receptors, eligible).size
    affinity = A.kernel()
    weights, donors, strength = A.weights(affinity, eligible)
    close = strength[receptors, 0]
    depth = np.digitize(close, [0.15, 0.45])
    frequency = np.digitize(count, [8, 16])
    groups = 3 * depth + frequency
    shuffled = draw_ids(groups, np.random.default_rng(SEED))
    with np.load(R.PARENT / 'roles.npz', allow_pickle=False) as f:
        labels = {k: f[k] for k in f.files}
    plans = {}
    stat = []
    for family in KINDS:
        for j in range(3):
            name = f'{family}_{j}'
            who = labels[name]
            mass = np.column_stack([weights[receptors][:, who[eligible] == k].sum(1) for k in range(5)])
            np.testing.assert_allclose(mass.sum(1), 1.0)
            priority = raw[-1][j, receptors]
            levels = model_choice(mass, priority)
            assigned = who[receptors]
            neutral = (priority % 5).astype(int)
            expected = {'random': neutral, 'together': levels[:, -1], 'apart': levels[:, 0]}[family]
            np.testing.assert_array_equal(assigned, expected)
            control = np.column_stack(
                [levels, assigned, neutral, np.full(len(receptors), -1), levels[shuffled, 0], levels[shuffled, -1]]
            )
            plans[name] = control.astype('i4')
            nearest = who[donors[receptors, 0]]
            for label, rule in zip(MODES, control.T):
                if label == 'consensus':
                    continue
                omitted = mass[np.arange(len(receptors)), rule]
                blocked = nearest == rule
                stat.append(
                    dict(
                        family=family,
                        repetition=j,
                        route=label,
                        mass_target=float(omitted.mean()),
                        mass_pair=float(omitted[lookup].mean()),
                        blocked_target=float(blocked.mean()),
                        blocked_pair=float(blocked[lookup].mean()),
                        **{f'group{k}': int((rule == k).sum()) for k in range(5)},
                    )
                )
    return (
        plans,
        stat,
        dict(receptors=receptors, index=lookup, count=count, affinity=close, group=groups, shuffled=shuffled),
    )


def combine(raw, plan, ix):
    assert raw.shape == (5, 2, 3, len(ix))
    score = raw.mean(axis=(1, 2))
    pos = plan[ix]
    q = np.arange(len(ix))
    observed = np.column_stack(
        [score.mean(0) if label == 'consensus' else score[c, q] for label, c in zip(MODES, pos.T)]
    )
    return score, observed


def source():
    return {file: D.digest(A.HERE / file) for file in ['ROUTE.md', 'retrieve_route22.py', 'locks_route22.py']}


def lock():
    assert 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    evidence = R.validate()
    plans, reports, meta = routes()
    matrices = []
    scores = {}
    with (
        np.load(R.ROOT / 'models.npz', allow_pickle=False) as raw,
        np.load(R.PARENT / 'models.npz', allow_pickle=False) as locked,
    ):
        for kind in KINDS:
            cubes = []
            rows = []
            for j in range(3):
                name = f'{kind}_{j}'
                cube, observed = combine(raw[name], plans[name], meta['index'])
                np.testing.assert_allclose(
                    locked[name][:, :, -T:].mean((0, 1)), observed[:, MODES.index('assigned')], rtol=0, atol=1e-13
                )
                cubes.append(cube)
                rows.append(observed)
            matrices.append(np.stack(cubes))
            for label, value in zip(MODES, np.mean(rows, axis=0).T):
                scores[kind + '_' + label] = value
    assert len(scores) == 30 and np.isfinite(np.array(list(scores.values()))).all()
    data = dict(
        **meta,
        policies=np.array(list(scores)),
        values=np.column_stack(list(scores.values())),
        banks=np.stack(matrices),
        selection=np.stack([np.stack([plans[f'{k}_{j}'] for j in range(3)]) for k in KINDS]),
    )
    FOLDER.mkdir(parents=True, exist_ok=False)
    D.save_rows(FOLDER / 'design.tsv', reports)
    R.m.s.save(FOLDER / 'routing.npz', data)
    card = dict(
        new_training=False,
        source=source(),
        parent=evidence,
        independent=False,
        reviewed_outcomes=False,
        thresholding=False,
        modes=list(MODES),
        families=list(KINDS),
        primary=['random_keep', 'random_omit'],
        interim=D.digest(FOLDER / 'routing.npz'),
        design=D.digest(FOLDER / 'design.tsv'),
        repeats=DRAWS,
        seed=SEED,
        hashes={k: D.array_digest(v) for k, v in data.items()},
    )
    D.save_json(FOLDER / 'lock.json', card)
    print('Verified routed scores', D.digest(FOLDER / 'lock.json'))


def restore(pin):
    assert D.digest(FOLDER / 'lock.json') == pin
    card = R.m.s.get(FOLDER / 'lock.json')
    assert card['source'] == source() and not card['reviewed_outcomes']
    assert card['interim'] == D.digest(FOLDER / 'routing.npz') and card['design'] == D.digest(FOLDER / 'design.tsv')
    with np.load(FOLDER / 'routing.npz', allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    assert card['hashes'] == {k: D.array_digest(x) for k, x in z.items()}
    return z


if __name__ == '__main__':
    with R.m.s.threadpool_limits(1):
        lock()
