"""Cross-fit ranking corrections on the signed inner omissions. No evaluation labels."""

import gc
import time
import numpy as np

import support_packet22 as cfg
import near_family22 as near
import rank_loss22 as loss

s = near.s
D = cfg.data
PARENT = 'a0ff1a17dd2388cbdeb1b2f227a05af9ce9b2ec745c0c673648cdcca1bf578a3'
VARIANT = 'rankA'
OUTER = 25
BANKS = 5
VALID = 3720
HOLD = 775
THREADS = 4
CHOICE = 2


def sources():
    here = ('RANK.md', 'support_packet22.py', 'rank_loss22.py', 'rank_train22.py', 'driver_rank22.py')
    return {**near.code(), **{'support/' + k: cfg.sha(cfg.HERE / k) for k in here}}


def parent(base):
    assert cfg.sha(base / 'receipt.json') == PARENT
    old = cfg.load(base / 'receipt.json')
    plan = cfg.load(base / 'design.json')
    assert old['design'] == cfg.sha(base / 'design.json') and old['output'] == cfg.sha(base / 'models.npz')
    assert plan['roles'] == cfg.sha(base / 'roles.npz')
    from support_bindings import family
    family.check_release(base,near.code(),plan['code'])
    assert old['inputs'] == plan['inputs'] == cfg.prior.FORMAT
    assert not plan['extra_outcomes'] and not old['extra_outcomes'] and old['completed_models'] == 900
    with np.load(base / 'roles.npz', allow_pickle=False) as f:
        roles = {k: f[k] for k in ('outer', 'inner')}
    assert cfg.sig(roles['outer']) == cfg.LAYOUT
    return old, roles


def setup(base, dest, inputs):
    old, roles = parent(base)
    d, t, g, y, priority = cfg.prior.read_rows(inputs)
    original = near.assignments(t, priority, D.TR)
    for key, v in roles.items():
        np.testing.assert_array_equal(v, original[key])
    assert CHOICE == 2
    select = (priority[CHOICE, t] % BANKS).astype('i4')
    ids = dest / 'roles.npz'
    if not ids.exists():
        cfg.save(ids, dict(**roles, select=select))
    with np.load(ids, allow_pickle=False) as f:
        for key, v in dict(**roles, select=select).items():
            np.testing.assert_array_equal(v, f[key])
    card = dict(
        inputs=cfg.prior.FORMAT,
        roles=cfg.sha(ids),
        parent=PARENT,
        source=sources(),
        layout=cfg.LAYOUT,
        training=D.TR,
        outer_training=cfg.BANK,
        base_training=cfg.BANK - VALID,
        inner_omission=VALID,
        extra_outcomes=False,
        selection=cfg.sig(select),
        objectives=list(loss.OBJECTIVES),
        seeds=list(cfg.STARTS),
        rounds=loss.STEPS,
        rates=loss.RATES,
        weight=loss.MASS,
        versions=dict(numpy=np.__version__, lightgbm=s.lgb.__version__),
    )
    design = dest / 'design.json'
    if not design.exists():
        cfg.save(design, card)
    assert cfg.load(design) == card and card['versions'] == old['versions']


def references(raw, roles, i):
    fit = roles['outer'][raw[1]] != i
    training = np.flatnonzero(fit[: D.TR]).astype('i4')
    issued = np.flatnonzero(~fit).astype('i4')
    assert len(training) == cfg.BANK and (issued < D.TR).sum() == HOLD
    assert not np.intersect1d(raw[1][training], raw[1][issued]).size
    return training, issued


def append(rows, indices, raw):
    n = len(rows[3])
    original = rows[-1]
    assert not np.intersect1d(indices, original).size
    index = np.r_[original, indices].astype('i4')
    assert len(np.unique(index)) == len(index)
    assert not np.intersect1d(raw[1][index[:n]], raw[1][index[n:]]).size
    return (*[a[index] for a in raw[:3]], rows[3], index)


def columns():
    keys = [
        'direct_pos',
        'direct_neg',
        'direct_support',
        'direct_propensity',
        'aliases_pos',
        'aliases_neg',
        'aliases_support',
        'aliases_propensity',
    ]
    for source in ('direct_blend', 'direct_sw', 'direct_context'):
        keys.extend(
            f'{source}_{kind}_{part}' for kind in ('pos', 'neg') for part in ('max', 'second', 'surprise', 'relative')
        )
        keys.extend(f'{source}_{name}' for name in ('odds', 'surprise_contrast'))
    for source in ('joint1', 'joint4', 'motif2', 'semantic2'):
        keys.extend(
            f'{source}_{kind}_{part}' for kind in ('pos', 'neg') for part in ('peak', 'z', 'fraction', 'distinct')
        )
    for source in ('blend', 'alignment', 'residue', 'language'):
        keys.extend(f'{source}_{kind}_contrast' for kind in ('exact', 'close', 'broad'))
    assert len(set(keys)) == len(keys)
    return keys


def details(x, names, margins, reference, receiver, protein):
    assert margins.shape == (2, 3, len(x))
    mu = margins.mean(1)
    sd = margins.std(1)
    s1, s2 = mu
    donor = np.unique(reference)
    assert not np.intersect1d(donor, receiver).size
    vec = protein[np.ix_(np.unique(receiver), donor)]
    order = np.argsort(-vec, axis=1, kind='stable')[:, :8]
    near_values = np.take_along_axis(vec, order, axis=1)
    index = np.searchsorted(np.unique(receiver), receiver)
    fields = dict(
        parent_mean=mu.mean(0),
        specific=s1,
        ranking=s2,
        specific_sd=sd[0],
        ranking_sd=sd[1],
        lower=(mu - sd).min(0),
        minimum=mu.min(0),
        disagreement=s1 - s2,
        gap=abs(s1 - s2),
        near1=near_values[index, 0],
        near2=near_values[index, 1],
        near_mean=near_values[index].mean(1),
        near_above=(vec >= 0.30).sum(1)[index],
    )
    for k in columns():
        fields[k] = x[:, names.index(k)]
    matrix = np.column_stack(list(fields.values())).astype('f')
    assert np.isfinite(matrix).all()
    return matrix, list(fields)


def replay(base, old, raw, roles, panel, i, j):
    original, spec, slug = near.cell(raw, roles, i, j + 1, base)
    fit, apply = references(raw, roles, i)
    inner = fit[roles['inner'][i, raw[1][fit]] == j]
    assert len(inner) == VALID and spec['train'] == len(fit) - VALID
    n = len(original[3])
    np.testing.assert_array_equal(original[-1][n:], apply)
    report = s.receipt(base / 'fits', slug, spec, apply)
    assert old['cells'][slug] == report
    rows = append(original, inner, raw)
    x, names, _ = s.build(rows, panel, THREADS)
    stamp = s.get(base / 'fits' / (slug + '.before.json'))
    identity = cfg.sig(x[: len(original[-1])]) == stamp['features']
    with np.load(base / 'fits' / (slug + '.npz'), allow_pickle=False) as f:
        target = f['margins']
    out = np.full((2, 3, len(apply) + len(inner)), np.nan)
    for mode, arm in enumerate(s.ARMS):
        for k, seed in enumerate(cfg.STARTS):
            model = s.lgb.Booster(model_file=str(base / 'fits' / f'{slug}_{arm}_{seed}.txt'))
            assert model.current_iteration() == s.ROUNDS and model.feature_name() == names
            score = model.predict(x[n:], raw_score=True, num_threads=THREADS)
            np.testing.assert_array_equal(score[: len(apply)], target[mode, k])
            out[mode, k] = score
            del model
    assert np.isfinite(out).all()
    meta, fields = details(x[n:], names, out, rows[1][:n], rows[1][n:], panel[1]['blend'])
    record = dict(
        parent=report['card'],
        reference=cfg.sig(original[-1][:n]),
        applications=cfg.sig(apply),
        omitted=cfg.sig(inner),
        replayed=int(target.size),
        new=int(out[:, :, len(apply) :].size),
        prefix=bool(identity),
        forecasts=cfg.sig(out),
        basis=cfg.sig(meta),
    )
    return inner, meta, fields, record


def get_panel(base, dest, raw, roles, old, panel, i):
    fit, apply = references(raw, roles, i)
    file = dest / 'panels' / f'block{i}.npz'
    report = file.with_suffix('.json')
    definition = dict(
        fold=i,
        source=sources(),
        parent=PARENT,
        design=cfg.sha(dest / 'design.json'),
        reference=cfg.sig(fit),
        applications=cfg.sig(apply),
    )
    if not report.exists():
        seen = np.zeros(D.TR, 'i4')
        cards = []
        for j in range(BANKS):
            begin = time.monotonic()
            inner, meta, names, record = replay(base, old, raw, roles, panel, i, j)
            if j == 0:
                columns0 = names
                x = np.full((len(fit), len(names)), np.nan, 'f')
                q = np.full((BANKS, len(apply), len(names)), np.nan, 'f')
            assert names == columns0 and not seen[inner].any()
            pos = np.searchsorted(fit, inner)
            np.testing.assert_array_equal(fit[pos], inner)
            x[pos] = meta[len(apply) :]
            q[j] = meta[: len(apply)]
            seen[inner] += 1
            cards.append(record)
            s.trace(
                'replayed',
                i,
                j,
                record['prefix'],
                record['replayed'],
                record['new'],
                round(time.monotonic() - begin, 2),
            )
            del meta
            gc.collect()
        assert (seen[fit] == 1).all() and seen.sum() == len(fit)
        assert np.isfinite(x).all() and np.isfinite(q).all()
        cfg.save(file, dict(x=x, q=q, fit=fit, apply=apply, fields=np.array(columns0)))
        cfg.save(
            report,
            dict(
                definition=definition,
                replays=cards,
                digest=cfg.sha(file),
                training=cfg.sig(x),
                queries=cfg.sig(q),
                width=x.shape[1],
            ),
        )
    entry = cfg.load(report)
    assert entry['definition'] == definition and entry['digest'] == cfg.sha(file) and len(entry['replays']) == BANKS
    with np.load(file, allow_pickle=False) as z:
        x, q, columns0 = z['x'], z['q'], z['fields'].tolist()
        np.testing.assert_array_equal(fit, z['fit'])
        np.testing.assert_array_equal(apply, z['apply'])
    assert entry['training'] == cfg.sig(x) and entry['queries'] == cfg.sig(q)
    return x, q, columns0, fit, apply, cfg.sha(report)


def fit_model(X, Q, keys, d, t, y, name, seed, path, steps=loss.STEPS):
    assert X.dtype == Q.dtype == np.float32
    assert len(X) == len(y) and Q.ndim == 3 and Q.shape[-1] == X.shape[-1] == len(keys)
    assert keys[0] == 'parent_mean' and len(set(keys)) == len(keys)
    if not path.exists():
        trained = s.lgb.Dataset(X, label=y, feature_name=keys, free_raw_data=True)
        params = dict(
            objective=loss.objective(X[:, 0].astype('d'), y.astype('d'), d, t, name),
            learning_rate=0.04,
            num_leaves=12,
            max_depth=5,
            min_data_in_leaf=80,
            lambda_l2=6.0,
            lambda_l1=0.01,
            feature_fraction=0.76,
            bagging_fraction=1.0,
            max_bin=127,
            seed=seed,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            num_threads=THREADS,
            device_type='cpu',
            metric='None',
        )
        model = s.lgb.train(params, trained, num_boost_round=steps)
        assert model.current_iteration() == steps and model.feature_name() == keys
        before = model.predict(Q.reshape(-1, len(keys)), raw_score=True, num_threads=THREADS)
        s.save(path, model)
        del trained, model
    else:
        before = None
    model = s.lgb.Booster(model_file=str(path))
    assert model.current_iteration() == steps and model.feature_name() == keys
    after = model.predict(Q.reshape(-1, len(keys)), raw_score=True, num_threads=THREADS)
    if before is not None:
        np.testing.assert_allclose(after, before, atol=1e-12, rtol=0.0)
    result = after.reshape(Q.shape[:2]) + Q[:, :, 0]
    assert np.isfinite(result).all()
    return result


def stage(raw, payload, home, i, steps=loss.STEPS):
    x, q, keys, fit, apply, pin = payload
    by = home / f'o{i:02d}'
    by.mkdir(exist_ok=True, parents=True)
    role = by / 'scope.json'
    manifest = dict(
        source=sources(),
        outer=i,
        training=cfg.sig(fit),
        application=cfg.sig(apply),
        panel=pin,
        objectives=list(loss.OBJECTIVES),
        seeds=list(cfg.STARTS),
        rounds=steps,
    )
    if not role.exists():
        assert not list(by.glob('*.txt'))
        cfg.save(role, manifest)
    assert cfg.load(role) == manifest
    folder = by / 'issued.json'
    if not folder.exists():
        begin = time.monotonic()
        d, t, y = raw[0][fit], raw[1][fit], raw[3][fit]
        assert not np.intersect1d(t, raw[1][apply]).size
        out = np.full((len(loss.OBJECTIVES), len(cfg.STARTS), len(q), len(apply)), np.nan)
        weights = {}
        for n, name in enumerate(loss.OBJECTIVES):
            for k, seed in enumerate(cfg.STARTS):
                path = by / f'{name}_{seed}.txt'
                out[n, k] = fit_model(x, q, keys, d, t, y, name, seed, path, steps)
                weights[path.name] = cfg.sha(path)
            s.trace('trained', i, name, round(time.monotonic() - begin, 2))
        assert np.isfinite(out).all()
        cfg.save(by / 'scores.npz', dict(positions=apply, values=out))
        cfg.save(
            folder,
            dict(
                role=cfg.sha(role),
                source=pin,
                models=weights,
                digest=cfg.sha(by / 'scores.npz'),
                values=cfg.sig(out),
                seconds=round(time.monotonic() - begin, 2),
            ),
        )
    return inspect(by, apply, pin)


def inspect(folder, apply, pin):
    report = cfg.load(folder / 'issued.json')
    assert report['source'] == pin and report['role'] == cfg.sha(folder / 'scope.json')
    assert report['digest'] == cfg.sha(folder / 'scores.npz')
    assert set(report['models']) == {f'{name}_{seed}.txt' for name in loss.OBJECTIVES for seed in cfg.STARTS}
    for k, h in report['models'].items():
        assert cfg.sha(folder / k) == h
    with np.load(folder / 'scores.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['positions'], apply)
        value = z['values']
    assert cfg.sig(value) == report['values'] and np.isfinite(value).all()
    return value, report


def run(base, dest, inputs, worker):
    assert 0 <= worker < cfg.SHARDS
    receipt, roles = parent(base)
    card = cfg.load(dest / 'design.json')
    assert card['source'] == sources() and card['roles'] == cfg.sha(dest / 'roles.npz') and card['parent'] == PARENT
    raw = cfg.prior.read_rows(inputs)[:4]
    panel = D.mats()
    for field in [panel[0], *panel[1].values()]:
        field.setflags(write=False)
    for i in range(worker, OUTER, cfg.SHARDS):
        batch = get_panel(base, dest, raw, roles, receipt, panel, i)
        stage(raw, batch, dest / 'fits', i)
        s.trace('complete', i)
        del batch
        gc.collect()


def audit(base, dest, inputs):
    receipt, roles = parent(base)
    raw = cfg.prior.read_rows(inputs)[:4]
    cards = []
    reused, additional, seen = 0, 0, np.zeros(D.ALL, 'i4')
    result = np.full((len(loss.OBJECTIVES), len(cfg.STARTS), BANKS, D.ALL), np.nan)
    for i in range(OUTER):
        fit, apply = references(raw, roles, i)
        file = dest / 'panels' / f'block{i}.json'
        parent0 = cfg.load(file)
        assert parent0['digest'] == cfg.sha(file.with_suffix('.npz')) and parent0['definition']['source'] == sources()
        assert parent0['definition']['reference'] == cfg.sig(fit) and parent0['definition']['applications'] == cfg.sig(
            apply
        )
        path = dest / 'fits' / f'o{i:02d}'
        margins, record = inspect(path, apply, cfg.sha(file))
        assert cfg.load(path / 'scope.json')['rounds'] == loss.STEPS
        result[:, :, :, apply] = margins
        seen[apply] += 1
        for j, info in enumerate(parent0['replays']):
            assert info['parent'] == receipt['cells'][f'b{i:02d}_r{j + 1}']['card']
            reused += info['replayed']
            additional += info['new']
        cards.append(
            dict(
                index=i,
                fit=cfg.sig(fit),
                query=cfg.sig(apply),
                source=cfg.sha(file),
                matches=sum(x['prefix'] for x in parent0['replays']),
                width=parent0['width'],
                trained=len(fit),
                predicted=len(apply),
                summary=cfg.sha(path / 'issued.json'),
                models=record['models'],
                scores=cfg.sig(margins),
            )
        )
    assert (seen == 1).all() and np.isfinite(result).all()
    assert reused == D.ALL * BANKS * 6 and additional == cfg.BANK * OUTER * 6
    count = sum(len(row['models']) for row in cards)
    assert count == 375
    out = dest / 'models.npz'
    if not out.exists():
        cfg.save(out, dict(margins=result))
    with np.load(out, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['margins'], result)
    record = dict(
        source=sources(),
        parent=PARENT,
        design=cfg.sha(dest / 'design.json'),
        output=cfg.sha(out),
        digest=cfg.sig(result),
        cells=cards,
        extra_outcomes=False,
        models=count,
        earlier_reloaded=750,
        replayed=reused,
        inner_scored=additional,
        matched_prefixes=sum(v['matches'] for v in cards),
    )
    path = dest / 'receipt.json'
    if not path.exists():
        cfg.save(path, record)
    assert cfg.load(path) == record
    s.trace('combined', count, 'new models', reused, 'matching margins', additional, 'inner scores', cfg.sha(path))
