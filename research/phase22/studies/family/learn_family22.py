"""Matched whole-protein omissions and two three-start estimators. No outcome reader."""

import gc
import json
import time
from pathlib import Path

from family_bindings import BASE_CODE
import f5_channel as channel
import f5_data as data
import f5_project as project
import lightgbm as lgb
import numpy as np
from f5_models import columns, conditional
from threadpoolctl import threadpool_limits

import assignment_family22 as a

HERE = Path(__file__).resolve().parent
SOURCE = BASE_CODE
ARMS = ('specific', 'ranking')
NTHREADS = 4
ROUNDS = 180
NAMES = tuple(f'{kind}_{j}' for j in range(3) for kind in a.KINDS)
VARIANT = 'matchedA'


def trace(*items):
    print(time.strftime('%H:%M:%S', time.gmtime()), *items, flush=True)


def code():
    names = ['FAMILY.md', 'inputs_family22.py', 'assignment_family22.py', 'learn_family22.py', 'driver_family22.py', 'family_bindings.py']
    pin = {name: data.digest(HERE / name) for name in names}
    for p in ('materials.json', 'f5_data.py', 'f5_project.py', 'f5_channel.py', 'f5_models.py', 'f5_witness.py'):
        pin['base/' + p] = data.digest(SOURCE / p)
    return pin


def save(path, value):
    temp = path.with_suffix('.pending' + path.suffix)
    if path.suffix == '.json':
        temp.write_text(
            json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + '\n', encoding='utf8', newline='\n'
        )
    elif path.suffix == '.npz':
        with temp.open('wb') as stream:
            np.savez_compressed(stream, **value)
    elif path.suffix == '.txt':
        value.save_model(str(temp))
    else:
        raise ValueError(path)
    temp.replace(path)


def get(path):
    return json.loads(path.read_bytes())


def design(folder, inputs):
    folder.mkdir(exist_ok=True, parents=True)
    document = folder / 'design.json'
    path = folder / 'roles.npz'
    _, mapping, record = a.state(inputs)
    for v in record.values():
        assert v['omitted_pairs'] == [3875] * 5
    if document.exists():
        old = get(document)
        assert old['code'] == code() and old['roles'] == data.digest(path) and old['inputs'] == a.FORMAT
        with np.load(path, allow_pickle=False) as z:
            for name, entry in mapping.items():
                np.testing.assert_array_equal(z[name], entry)
    else:
        save(path, mapping)
        save(
            document,
            dict(
                code=code(),
                roles=data.digest(path),
                assignments=record,
                inputs=a.FORMAT,
                extra_outcomes=False,
                eligibility=19375,
                targets=1744,
            ),
        )
    trace('matched', len(mapping), data.digest(document))
    return mapping


def scope(raw, assignment, fold):
    d, t, g, y = raw
    missing = assignment[t] == fold
    retained = np.flatnonzero(~missing[: len(y)])
    omit = np.flatnonzero(missing)
    assert not np.intersect1d(t[retained], t[omit]).size
    assert len(retained) > 0 and len(omit) > 0
    combined = np.r_[retained, omit].astype('i4')
    return d[combined], t[combined], g[combined], y[retained], combined


def build(rows, panel, threads):
    d, t, g, y, index = rows
    parts = []
    fields = []
    pins = {}
    for mod, key, cpu in [(project, 'fields/project.npz', threads), (channel, 'fields/channel.npz', 1)]:
        mod.TR = len(y)
        mod.packet = lambda: (d, t, g, y)
        mod.mats = lambda: panel
        mod.log = lambda *args: None
        with threadpool_limits(cpu, user_api='blas'):
            x, names = mod.construct()
        assert x.shape == (len(d), len(names)) and np.isfinite(x).all()
        assert data.array_digest(names) == data.PINNED['cache'][key]['names_sha256']
        parts.append(x)
        fields.extend(names.tolist())
        pins[key] = data.array_digest(x)
        del x
        gc.collect()
    keep = columns('specific', fields)
    assert keep == columns('ranking', fields)
    matrix = np.ascontiguousarray(np.column_stack(parts)[:, keep])
    keys = [fields[k] for k in keep]
    assert len(keys) == 685 and len(set(keys)) == 685 and matrix.shape == (len(index), 685)
    return matrix, keys, pins


def train(X, names, rows, folder, stem, threads):
    d, t, g, y, index = rows
    n = len(y)
    r = X[:n, names.index('direct_blend_pos_max')]
    q = X[:n, names.index('joint1_pos_peak')]
    factor = (y == 0) * np.clip((np.maximum(r, q) - 0.25) / 0.55, 0, 1)
    margins = np.full((len(ARMS), len(data.SEEDS), len(d) - n), np.nan)
    models = {}
    for k, key in enumerate(ARMS):
        for j, seed in enumerate(data.SEEDS):
            params = dict(
                objective='binary',
                learning_rate=0.045,
                num_leaves=18,
                max_depth=7,
                min_data_in_leaf=48,
                lambda_l2=2.0,
                lambda_l1=0.01,
                feature_fraction=0.62,
                bagging_fraction=0.84,
                bagging_freq=1,
                max_bin=95,
                seed=seed,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
                num_threads=threads,
                device_type='cpu',
                metric='None',
            )
            weights = np.ones(n)
            if key == 'ranking':
                params['objective'] = conditional(d[:n], t[:n], y)
            else:
                weights = 1 + 3 * factor
                weights /= weights.mean()
            model = folder / (stem + f'_{key}_{seed}.txt')
            if not model.exists():
                training = lgb.Dataset(X[:n], label=y, weight=weights, feature_name=names, free_raw_data=True)
                booster = lgb.train(params, training, num_boost_round=ROUNDS)
                assert booster.current_iteration() == ROUNDS and booster.feature_name() == names
                forecast = booster.predict(X[n:], raw_score=True, num_threads=threads)
                save(model, booster)
                del training, booster
            else:
                # Recover a fully written fit within an interrupted cell only
                # when the caller has already verified its exact input receipt.
                forecast = None
            replay = lgb.Booster(model_file=str(model))
            assert replay.current_iteration() == ROUNDS and replay.feature_name() == names
            prediction = replay.predict(X[n:], raw_score=True, num_threads=threads)
            if forecast is not None:
                np.testing.assert_allclose(prediction, forecast, atol=1.0e-13, rtol=0.0)
            margins[k, j] = prediction
            models[model.name] = data.digest(model)
            del replay
            gc.collect()
    assert len(models) == 6 and np.isfinite(margins).all()
    return margins, models


def receipt(cell, slug, definition, indices):
    report = cell / (slug + '.json')
    metadata = get(report)
    assert metadata['definition'] == definition and metadata['output'] == data.digest(report.with_suffix('.npz'))
    parent = cell / (slug + '.before.json')
    assert metadata['before'] == data.digest(parent) and get(parent)['definition'] == definition
    expected = {slug + f'_{arm}_{seed}.txt' for arm in ARMS for seed in data.SEEDS}
    assert set(metadata['weights']) == expected
    for name, tag in metadata['weights'].items():
        assert data.digest(cell / name) == tag
    with np.load(report.with_suffix('.npz'), allow_pickle=False) as z:
        assert set(z.files) == {'index', 'margins'}
        np.testing.assert_array_equal(z['index'], indices)
        assert z['margins'].shape == (2, 3, len(indices)) and np.isfinite(z['margins']).all()
        assert data.array_digest(z['margins']) == metadata['margins']
    return dict(
        card=data.digest(report), output=metadata['output'], before=metadata['before'], weights=metadata['weights']
    )


def define(raw, mapping, name, fold, folder):
    rows = scope(raw, mapping[name], fold)
    n = len(rows[3])
    index = rows[-1]
    assert n == 15500 and int((index[n:] < data.TR).sum()) == 3875
    assert (index[:n] < data.TR).all()
    return rows, dict(
        design=data.digest(folder / 'design.json'),
        kind=name,
        fold=fold,
        train=n,
        applications=len(index) - n,
        training_rows=data.array_digest(index[:n]),
        scored_rows=data.array_digest(index[n:]),
        objectives=list(ARMS),
        seeds=list(data.SEEDS),
        rounds=ROUNDS,
        threads=NTHREADS,
        supervised_on_held=False,
        calibration_or_application_outcomes=False,
        lightgbm=lgb.__version__,
        numpy=np.__version__,
    )


def run(folder, inputs, fold):
    raw = a.read_rows(inputs)[:4]
    plan = get(folder / 'design.json')
    assert plan['code'] == code() and plan['roles'] == data.digest(folder / 'roles.npz') and not plan['extra_outcomes']
    with np.load(folder / 'roles.npz', allow_pickle=False) as packed:
        mapping = {k: packed[k] for k in NAMES}
    panel = data.mats()
    for v in [panel[0], *panel[1].values()]:
        v.setflags(write=False)
    trace('references ready', fold, lgb.__version__, np.__version__)
    for name in NAMES:
        start = time.monotonic()
        rows, definition = define(raw, mapping, name, fold, folder)
        stem = name + '_b' + str(fold)
        dest = folder / 'fits'
        dest.mkdir(exist_ok=True)
        card = dest / (stem + '.json')
        parent = dest / (stem + '.before.json')
        n = definition['train']
        if not card.exists():
            X, keys, pins = build(rows, panel, NTHREADS)
            before = dict(definition=definition, inputs=pins, features=data.array_digest(X), width=len(keys))
            if parent.exists():
                assert get(parent) == before
            else:
                assert not list(dest.glob(stem + '_*.txt'))
                save(parent, before)
            trace('constructed', stem, round(time.monotonic() - start, 2))
            scores, models = train(X, keys, rows, dest, stem, NTHREADS)
            save(card.with_suffix('.npz'), dict(index=rows[-1][n:], margins=scores))
            save(
                card,
                dict(
                    definition=definition,
                    before=data.digest(parent),
                    output=data.digest(card.with_suffix('.npz')),
                    margins=data.array_digest(scores),
                    weights=models,
                    seconds=round(time.monotonic() - start, 3),
                ),
            )
            del X, scores
            gc.collect()
        record = receipt(dest, stem, definition, rows[-1][n:])
        trace('verified', stem, record['card'][:12], round(time.monotonic() - start, 2))


def audit(folder, inputs, mapping):
    raw = a.read_rows(inputs)[:4]
    verified = {}
    by_scheme = {}
    for name in NAMES:
        all_scores = np.full((2, 3, data.ALL), np.nan)
        seen = np.zeros(data.ALL, bool)
        for fold in range(a.BLOCKS):
            rows, definition = define(raw, mapping, name, fold, folder)
            stem = name + '_b' + str(fold)
            indices = rows[-1][definition['train'] :]
            assert not seen[indices].any()
            seen[indices] = True
            verified[stem] = receipt(folder / 'fits', stem, definition, indices)
            with np.load(folder / 'fits' / (stem + '.npz'), allow_pickle=False) as f:
                all_scores[:, :, indices] = f['margins']
        assert seen.all() and np.isfinite(all_scores).all()
        by_scheme[name] = all_scores
    assert len(verified) == 45 and sum(len(item['weights']) for item in verified.values()) == 270
    summary = folder / 'models.npz'
    report = folder / 'receipt.json'
    if summary.exists():
        with np.load(summary, allow_pickle=False) as z:
            assert set(z.files) == set(by_scheme)
            for key, values in by_scheme.items():
                np.testing.assert_array_equal(z[key], values)
    else:
        save(summary, by_scheme)
    metrics = dict(
        design=data.digest(folder / 'design.json'),
        inputs=a.FORMAT,
        output=data.digest(summary),
        digest={k: data.array_digest(v) for k, v in by_scheme.items()},
        cells=verified,
        completed_models=270,
        cells_completed=45,
        training=15500,
        held=3875,
        extra_outcomes=False,
        assigned_per_arm=9,
        versions={'numpy': np.__version__, 'lightgbm': lgb.__version__},
    )
    if report.exists():
        assert get(report) == metrics
    else:
        save(report, metrics)
    trace('complete', data.digest(report), data.digest(summary))
