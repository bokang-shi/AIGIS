"""Issue fixed F5 model counterfactuals. No parameter fitting, validation or application labels."""

import gc
import time
import numpy as np
import assignment_family22 as a
import learn_family22 as s

D = s.data
import family_bindings as local
def parent_signature():
    return D.digest(local.material('matchedA')/'receipt.json')
VARIANT = 'routeA'


def code():
    return {**s.code(), **{k: a.digest(a.HERE / k) for k in ('ROUTE.md', 'route_family22.py', 'driver_route22.py')}}


def setup(base):
    assert D.digest(base / 'receipt.json') == parent_signature()
    receipt = s.get(base / 'receipt.json')
    assert receipt['design'] == a.digest(base / 'design.json') and receipt['output'] == a.digest(base / 'models.npz')
    plan = s.get(base / 'design.json')
    assert plan['roles'] == a.digest(base / 'roles.npz') and plan['inputs'] == a.FORMAT
    local.check_release(base,s.code(),plan['code'])
    assert not plan['extra_outcomes'] and not receipt['extra_outcomes'] and len(receipt['cells']) == 45
    return receipt


def expand(rows, original, start):
    # Preserve the exact order of every pair scored by the original cell.
    d, t, g, y, index = rows
    candidates = np.arange(start, len(original[0]), dtype='i4')
    missing = np.setdiff1d(candidates, index, assume_unique=True)
    ix = np.r_[index, missing].astype('i4')
    assert len(ix) == len(np.unique(ix))
    assert not np.intersect1d(t[: len(y)], original[1][candidates]).size
    assert np.isin(candidates, ix).all()
    back = np.full(len(original[0]), -1, 'i4')
    back[ix] = np.arange(len(ix))
    position = back[candidates]
    assert position.min() >= len(y)
    np.testing.assert_array_equal(ix[position], candidates)
    return (*[x[ix] for x in original[:3]], y, ix), position


def validate(path, stamp):
    record = s.get(path)
    assert record['definition'] == stamp and record['all_original_margins'] and record['jobs'] == 6
    assert record['sha256'] == D.digest(path.with_suffix('.npz'))
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
        data = z['margins']
        assert data.shape == (2, 3, D.TE) and np.isfinite(data).all()
        assert D.array_digest(data) == record['output']
    return data


def process(base, dest, inputs, fold):
    reference = setup(base)
    raw = a.read_rows(inputs)[:4]
    with np.load(base / 'roles.npz', allow_pickle=False) as z:
        roles = {k: z[k] for k in s.NAMES}
    panel = D.mats()
    for v in [panel[0], *panel[1].values()]:
        v.setflags(write=False)
    cards = dest / 'scores'
    cards.mkdir(exist_ok=True, parents=True)
    for name in s.NAMES:
        clock = time.monotonic()
        slug = name + '_b' + str(fold)
        report = reference['cells'][slug]
        original, spec = s.define(raw, roles, name, fold, base)
        indices = original[-1][len(original[3]) :]
        assert report == s.receipt(base / 'fits', slug, spec, indices)
        stamp = dict(source=code(), parent=parent_signature(), key=slug, card=report['card'])
        card = cards / (slug + '.json')
        if not card.exists():
            rows, position = expand(original, raw, D.ALL - D.TE)
            x, names, pins = s.build(rows, panel, s.NTHREADS)
            before = s.get(base / 'fits' / (slug + '.before.json'))
            with np.load(base / 'fits' / (slug + '.npz'), allow_pickle=False) as held:
                target = held['margins']
            output = np.full((2, 3, D.TE), np.nan)
            for k, arm in enumerate(s.ARMS):
                for j, seed in enumerate(D.SEEDS):
                    path = base / 'fits' / f'{slug}_{arm}_{seed}.txt'
                    model = s.lgb.Booster(model_file=str(path))
                    assert model.current_iteration() == s.ROUNDS and model.feature_name() == names
                    margin = model.predict(x[len(original[3]) :], raw_score=True, num_threads=s.NTHREADS)
                    np.testing.assert_array_equal(margin[: len(indices)], target[k, j])
                    output[k, j] = margin[position - len(original[3])]
                    del model
            assert np.isfinite(output).all()
            s.save(card.with_suffix('.npz'), dict(margins=output))
            s.save(
                card,
                dict(
                    definition=stamp,
                    issued=D.TE,
                    all_original_margins=True,
                    jobs=6,
                    checked=int(target.size),
                    original_features_match=D.array_digest(x[: len(original[0])]) == before['features'],
                    scored_features=pins,
                    sha256=a.digest(card.with_suffix('.npz')),
                    output=D.array_digest(output),
                ),
            )
            del output, x
            gc.collect()
        validate(card, stamp)
        s.trace(slug, 'array agreement', s.get(card)['checked'], round(time.monotonic() - clock, 2))


def audit(base, dest, inputs):
    reference = setup(base)
    raw = a.read_rows(inputs)
    records = {}
    values = {}
    with (
        np.load(base / 'roles.npz', allow_pickle=False) as roles,
        np.load(base / 'models.npz', allow_pickle=False) as earlier,
    ):
        for name in s.NAMES:
            choice = roles[name][raw[1][-D.TE :]]
            scored = []
            for fold in range(5):
                slug = name + '_b' + str(fold)
                card = dest / 'scores' / (slug + '.json')
                original = reference['cells'][slug]
                stamp = dict(source=code(), parent=parent_signature(), key=slug, card=original['card'])
                forecast = validate(card, stamp)
                which = choice == fold
                np.testing.assert_array_equal(forecast[:, :, which], earlier[name][:, :, -D.TE :][:, :, which])
                scored.append(forecast)
                item = s.get(card)
                records[slug] = dict(
                    digest=a.digest(card),
                    array=item['sha256'],
                    replayed=item['checked'],
                    features=item['original_features_match'],
                )
            values[name] = np.stack(scored, axis=0)
    assert len(records) == 45 and sum(x['replayed'] for x in records.values()) == 9 * 6 * D.ALL
    arrays = dest / 'models.npz'
    if not arrays.exists():
        s.save(arrays, values)
    with np.load(arrays, allow_pickle=False) as z:
        for name, value in values.items():
            np.testing.assert_array_equal(z[name], value)
    report = dict(
        code=code(),
        parent=parent_signature(),
        inputs=a.FORMAT,
        issued=45 * 6 * D.TE,
        replayed=9 * 6 * D.ALL,
        reviewed_outcomes=False,
        trained=0,
        app_proteins=436,
        output=a.digest(arrays),
        arrays={name: D.array_digest(v) for name, v in values.items()},
        blocks=records,
    )
    path = dest / 'receipt.json'
    if not path.exists():
        s.save(path, report)
    assert s.get(path) == report
    s.trace('issued', report['issued'], 'verified', report['replayed'], a.digest(path))
