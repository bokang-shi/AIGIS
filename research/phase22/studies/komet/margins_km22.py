"""Recover the original order of the F5 receptor predictions and verify every legal role."""

import argparse
from pathlib import Path
import os
import re
import numpy as np

import km_sources22 as c
import controls_km22 as control

ROOT = control.ROOT
D = control.D
TR, V, N = control.TR, control.V, control.N
AXES = ('A', 'B')


def earlier(pack):
    folder = ROOT / 'materialsA'
    base = Path(os.environ.get('F5_FAMILY', D.binding('cache').parent / 'family')) / 'materialsA'
    arrays = c.verify(folder, base)
    expected = c.read(folder / 'plan.json')
    assert expected['source_fingerprints'] == c.digest(D.check('core', 'komet/protein_inputs.npz'))
    d, t, g, y = D.packet()
    for name, value in [('A', pack['A']), ('B', pack['B']), ('drug', d), ('protein', t), ('training_label', y)]:
        np.testing.assert_array_equal(value, arrays[name])
    assert TR + V + N == c.SIZE
    return arrays


def verify(folder, arrays, pilot=False):
    group = 'pilot' if pilot else 'completed'
    plan = c.read(folder / 'design.json')
    required = dict(
        protocol=c.digest(c.HERE / 'MATCH.md'),
        training_source=c.digest(c.HERE / 'km_match22.py'),
        tables=c.digest(c.HERE / 'km_sources22.py'),
        authors=c.METHOD,
        material=c.MATERIAL,
        input=c.SIGNATURE,
        starts=list(c.STARTS),
        exponent=c.EXPONENT,
        steps=c.ROUNDS,
        train=c.TRAIN,
        validation_outcomes=False,
        assessment_outcomes=False,
    )
    assert plan['recipe'] == required
    assert plan['roles'] == c.issuance(arrays)
    file = folder / (group + '.json')
    report = c.read(file)
    assert report['design'] == c.digest(folder / 'design.json')
    assert report['product'] == c.digest(folder / (group + '.npz'))
    descriptor = c.read(folder / 'protein.json')
    assert descriptor['source'] == required and descriptor['axis'] == report['axis']
    starts = c.STARTS[:1] if pilot else c.STARTS
    names = c.NUCLEUS if pilot else c.BANKS
    assert set(report['models']) == {f'{name}_{seed}' for seed in starts for name in names}
    values = {}
    with np.load(folder / (group + '.npz'), allow_pickle=False) as z:
        assert set(z.files) == set(report['models'])
        for name in names:
            fit, q, choice = c.role(arrays, name)
            parts = []
            for seed in starts:
                key = name + '_' + str(seed)
                item = report['models'][key]
                assert all(re.fullmatch('[0-9a-f]{64}', item[k]) for k in ['model', 'receipt', 'scores'])
                x = z[key]
                assert x.dtype == np.float32 and x.shape == (len(q),) and np.isfinite(x).all()
                if pilot:
                    header = folder / (key + '.json')
                    assert c.digest(header) == item['receipt']
                    card = c.read(header)
                    assert card['header'] == dict(plan=required, axis=report['axis'], reference=choice, seed=seed)
                    assert card['estimate'] == c.vector(x) and card['first'] >= card['last'] and card['last'] > 0
                    assert card['dimensions'] == [2181, 1000]
                parts.append(x)
            values[name] = (q, np.stack(parts))
    return values, report


def assemble(values, pack):
    t = pack['t']
    assert set(values) == set(c.BANKS)
    arrays = {k: np.full((6, 3, c.SIZE), np.nan) for k in AXES}
    use = {k: np.zeros((6, c.SIZE), 'i4') for k in AXES}
    for name, (q, forecasts) in values.items():
        if name == 'F':
            continue
        assert forecasts.shape == (3, len(q))
        for arm in AXES:
            if arm not in name:
                continue
            primary = int(name[name.index(arm) + 1])
            hits = pack[arm][t[q]] == primary
            other = 'B' if arm == 'A' else 'A'
            slot = int(name[name.index(other) + 1]) if other in name else 5
            receive = q[hits]
            assert np.isnan(arrays[arm][slot][:, receive]).all()
            arrays[arm][slot][:, receive] = forecasts[:, hits]
            use[arm][slot, receive] += 1
    for arm in AXES:
        assert (use[arm] == 1).all() and np.isfinite(arrays[arm]).all()
    idx = np.arange(c.SIZE)
    np.testing.assert_array_equal(arrays['A'][pack['B'][t], :, idx], arrays['B'][pack['A'][t], :, idx])
    return arrays


def load(pack):
    folder = ROOT / 'completed'
    arrays = earlier(pack)
    values, report = verify(folder, arrays, pilot=False)
    pilot, short = verify(ROOT / 'pilot', arrays, pilot=True)
    assert short['axis'] == report['axis']
    for name, (q, seed) in pilot.items():
        np.testing.assert_array_equal(q, values[name][0])
        np.testing.assert_array_equal(seed[0], values[name][1][0])
        k = name + '_' + str(c.STARTS[0])
        assert short['models'][k] == report['models'][k]
    scores = assemble(values, pack)
    signature = dict(
        payload=report['product'],
        pilot=short['product'],
        design=report['design'],
        card=c.digest(folder / 'completed.json'),
        script=c.digest(c.HERE / 'margins_km22.py'),
    )
    return scores, signature


def direct(pack):
    folder = ROOT / 'completed'
    arrays = earlier(pack)
    values, report = verify(folder, arrays, pilot=False)
    q, forecasts = values['F']
    np.testing.assert_array_equal(q, np.arange(TR, c.SIZE))
    with np.load(D.check('core', 'komet/protein_frozen.npz'), allow_pickle=False) as z:
        earlier_frozen = z['score']
        assert tuple(z['seed']) == c.STARTS and int(z['expo']) == c.EXPONENT
    return forecasts.mean(0).astype('d'), earlier_frozen.mean(0).astype('d'), forecasts, earlier_frozen


def check(pilot):
    assert 'F5_REVIEW' not in os.environ
    pack = control.h.load()
    arrays = earlier(pack)
    folder = ROOT / ('pilot' if pilot else 'completed')
    values, report = verify(folder, arrays, pilot)
    with np.load(D.check('core', 'komet/protein_frozen.npz'), allow_pickle=False) as z:
        expected = z['score'][: len(values['F'][1])]
    residual = values['F'][1] - expected
    print(
        'Full control drift',
        np.abs(residual).mean(),
        np.abs(residual).max(),
        np.corrcoef(values['F'][1].ravel(), expected.ravel())[0, 1],
    )
    seconds = [v['total'] for v in report['models'].values()]
    memory = max(v['peak'] for v in report['models'].values()) / (2**30)
    print(
        'Models',
        len(seconds),
        'seconds',
        round(report['elapsed'], 3),
        'mean',
        round(np.mean(seconds), 3),
        'peak_GiB',
        round(memory, 3),
    )
    if not pilot:
        margins, meta = load(pack)
        print('Verified banks', c.vector(margins['B']), meta['card'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    with control.train.threadpool_limits(1):
        check(parser.parse_args().pilot)
