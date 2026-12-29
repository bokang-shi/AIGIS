"""Cross-fit a chemistry-only, direct neural or graph-assisted integrator on the D development groups."""

import argparse
import gc
import time

import numpy as np

import domain_profiles22 as d
import slate_profiles22 as slate

METHODS = ('first', 'structural', 'profile', 'complete')
ROLES = (0, 1, 2, 3, 4)
SEEDS = (301609, 732581, 509549)
HEADS = ('record', 'weighted')
DEST = d.ACTIVE / 'integrator'
TREES = 140
PROGRAM = ('fit_profiles22.py', 'slate_profiles22.py')


def bindings(kind):
    assert kind in METHODS
    key = 'first' if kind == 'first' else 'extend'
    pins = {}
    data = {}
    for stage in (d.FIT, d.APPLY):
        file = slate.OUT / (key + '_' + stage + '.json')
        if not d.lib.FRESH:
            d.guard(file,d.lib.PINS['private_inputs']['profileA/features'][file.name])
        obj = d.get(file)
        assert obj['inputs']['stage'] == stage and obj['inputs']['variant'] == key
        assert not obj['inputs']['probe_outcomes'] and obj['inputs']['historical'] == d.LOCAL[stage]
        assert obj['inputs']['source'] == d.lib.recorded(d.sources(*slate.SIGNATURE))
        if key == 'extend':
            assert obj['inputs']['remote'] == d.sha(d.REPORT / 'audit.json')
        else:
            assert obj['inputs']['remote'] is None
        linked = file.with_suffix('.npz')
        data[stage] = d.old.read(d.guard(linked, obj['packet']))
        assert data[stage]['names'].tolist() == obj['features']
        assert d.sig(data[stage]['slate']) == obj['candidates']
        pins[stage] = d.sha(file)
    a, b = data[d.FIT], data[d.APPLY]
    assert b['labels'].size == 0 and a['labels'].shape == a['slate'].shape
    np.testing.assert_array_equal(a['names'], b['names'])
    cols = {
        'first': ['local_'],
        'structural': ['local_'],
        'profile': ['local_', 'profile_'],
        'complete': ['local_', 'profile_', 'graph_'],
    }[kind]
    keep = np.array([name.startswith(tuple(cols)) for name in a['names']])
    assert int(keep.sum()) == {'first': 30, 'structural': 30, 'profile': 37, 'complete': 49}[kind]
    for item in (a, b):
        if not keep.all():
            item['fields'] = np.ascontiguousarray(item['fields'][:, :, keep])
            item['names'] = item['names'][keep]
        assert np.isfinite(item['fields']).all()
    index = d.guard(d.old.C / 'D/index.npz', d.INDEX)
    with np.load(index, allow_pickle=False) as z:
        groups = z['groups'][z['dev']]
        folds = z['fd']
        total = np.bincount(z['q'])[z['dev']]
    assert len(np.unique(groups)) == 5177 and len(np.unique(np.stack([groups, folds], axis=1), axis=0)) == 5177
    assert total.sum() == 26487 and np.sum(total >= 5) == 692
    return a, b, groups, folds, total, pins


def policy(kind, seed, head, role, pins):
    return dict(
        inputs=pins,
        program=d.lib.recorded(d.sources(*PROGRAM)),
        model=kind,
        head=head,
        seed=seed,
        role=role,
        trees=TREES,
        cpu=3,
        lightgbm=d.old.lg.__version__,
        reads_application_labels=False,
    )


def location(kind, seed, head, role):
    return DEST / (kind + '_' + head + '_' + str(seed) + '_f' + str(role) + '.json')


def verified(kind, seed, head, role, pins):
    path = location(kind, seed, head, role)
    if not d.lib.FRESH:
        d.guard(path,d.lib.PINS['private_inputs']['profileA/integrator'][path.name])
    card = d.get(path)
    assert card['spec'] == policy(kind, seed, head, role, pins)
    d.guard(path.with_suffix('.txt'), card['weights'])
    d.guard(path.with_suffix('.npz'), card['forecast'])
    return d.sha(path)


def fit_one(kind, seed, head, role, payload):
    assert d.lib.FRESH
    tick = time.monotonic()
    a, b, groups, folds, total, pins = payload
    path = location(kind, seed, head, role)
    spec = policy(kind, seed, head, role, pins)
    if path.exists():
        return verified(kind, seed, head, role, pins)
    train = np.flatnonzero(folds != role)
    held = np.flatnonzero(folds == role)
    assert len(np.intersect1d(groups[train], groups[held])) == 0
    assert len(train) + len(held) == 13824
    if role == 4:
        assert not len(held) and len(train) == 13824
        evaluation = np.arange(100)
        features = b['fields']
    else:
        evaluation = held
        features = a['fields'][held]
    X = a['fields'][train]
    n, width, p = X.shape
    labels = a['labels'][train]
    target = labels.ravel()
    lengths = total[train]
    if head == 'weighted':
        strata = (lengths > 1).astype(int) + (lengths >= 5).astype(int)
        weight = np.bincount(strata)[strata] ** (-0.5)
        weight /= weight.mean()
    elif head == 'record':
        weight = np.ones(n)
    else:
        raise ValueError(head)
    config = dict(
        objective='binary',
        learning_rate=0.055,
        num_leaves=22,
        max_depth=7,
        min_data_in_leaf=72,
        lambda_l1=0.08,
        lambda_l2=2.0,
        feature_fraction=0.74,
        bagging_fraction=0.84,
        bagging_freq=1,
        seed=seed,
        verbosity=-1,
        num_threads=3,
        device_type='cpu',
        max_bin=95,
        deterministic=True,
        force_col_wise=True,
        metric='None',
    )
    dataset = d.old.lg.Dataset(
        X.reshape(-1, p),
        label=target,
        weight=np.repeat(weight, width),
        feature_name=a['names'].tolist(),
        free_raw_data=True,
    )
    model = d.old.lg.train(config, dataset, num_boost_round=TREES)
    assert model.current_iteration() == TREES
    array = features.reshape(-1, p)
    forecast = model.predict(array, raw_score=True, num_threads=3)
    assert np.isfinite(forecast).all()
    model_path = path.with_suffix('.txt')
    model.save_model(str(model_path))
    replay = d.old.lg.Booster(model_file=str(model_path))
    assert replay.feature_name() == a['names'].tolist()
    np.testing.assert_allclose(
        replay.predict(array[:64], raw_score=True, num_threads=3), forecast[:64], atol=1.0e-13, rtol=0.0
    )
    output = path.with_suffix('.npz')
    d.old.save(output, index=evaluation, score=forecast.reshape(-1, width))
    d.old.js(
        path,
        dict(
            spec=spec,
            n=n,
            training_groups=len(np.unique(groups[train])),
            held_groups=len(np.unique(groups[held])),
            positive_records=int(target.sum()),
            entries=len(target),
            applied=len(evaluation),
            features=a['names'].tolist(),
            feature_gain=model.feature_importance(importance_type='gain').tolist(),
            weights=d.sha(model_path),
            forecast=d.sha(output),
            seconds=round(time.monotonic() - tick, 3),
        ),
    )
    d.old.log(path.stem, n, len(evaluation), p, round(time.monotonic() - tick, 2))
    return verified(kind, seed, head, role, pins)


def train(kinds, starts, roles):
    assert d.lib.FRESH
    assert all(s in SEEDS for s in starts)
    DEST.mkdir(exist_ok=True, parents=True)
    for kind in kinds:
        payload = bindings(kind)
        for seed in starts:
            for role in roles:
                for head in HEADS:
                    fit_one(kind, seed, head, role, payload)
                    gc.collect()
        del payload
        gc.collect()


def readout(kind):
    a, b, _, fold, total, pins = bindings(kind)
    members = {}
    averaged = {stage: np.zeros(item['slate'].shape, 'd') for stage, item in ((d.FIT, a), (d.APPLY, b))}
    for head in HEADS:
        for seed in SEEDS:
            filled = np.zeros(len(fold), bool)
            for role in ROLES:
                file = location(kind, seed, head, role)
                members[file.name] = verified(kind, seed, head, role, pins)
                q = d.old.read(file.with_suffix('.npz'))
                if role < 4:
                    stage = d.FIT
                    np.testing.assert_array_equal(np.flatnonzero(fold == role), q['index'])
                    assert not filled[q['index']].any()
                    filled[q['index']] = True
                else:
                    stage = d.APPLY
                    np.testing.assert_array_equal(np.arange(100), q['index'])
                averaged[stage][q['index']] += q['score'] / (len(HEADS) * len(SEEDS))
            assert filled.all()
    del a['fields'], b['fields']
    for stage, slots in ((d.FIT, a), (d.APPLY, b)):
        assert np.isfinite(averaged[stage]).all()
        slots['scores'] = averaged[stage]
    return a, b, members


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('models', choices=METHODS, nargs='+')
    cli.add_argument('--starts', type=int, choices=SEEDS, nargs='+', default=SEEDS)
    cli.add_argument('--roles', type=int, choices=ROLES, nargs='+', default=ROLES)
    args = cli.parse_args()
    with d.old.threadpool_limits(1, user_api='blas'):
        train(args.models, args.starts, args.roles)
