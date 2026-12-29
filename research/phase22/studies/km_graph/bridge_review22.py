"""Verify every panel and issue the full score set before measuring exposed development performance."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, csv, multiprocessing as mp, os
import numpy as np
from threadpoolctl import threadpool_limits
import bridge_train22 as t
from report22 import prior, ARCHIVE
from pooled22 import scope, compare
import score20 as score

b = t.b
v = t.v
COEF = (0.10, 0.25, 0.60)
FIXED = (
    'all__binary',
    'all__balanced',
    'swapped__balanced',
    'late_null__balanced',
    'direct__balanced',
    'all__drug',
    'all__protein',
    'positive__balanced',
    'negative__balanced',
    'combined',
    'pair_delta',
    'late_delta',
)


def augment(base, values):
    with_all = {'anchor': base, **values}
    anchors = []
    for name in v.PACKS:

        def get(label):
            return values[name + '__' + label]

        combined = 0.50 * get('all__balanced') + 0.25 * (get('all__drug') + get('all__protein'))
        with_all[name + '__combined'] = combined
        with_all[name + '__pair_delta'] = get('all__balanced') - get('swapped__balanced')
        with_all[name + '__late_delta'] = get('all__balanced') - get('late_null__balanced')
        for key in FIXED:
            signal = with_all[name + '__' + key]
            for w in COEF:
                with_all['add_' + name + '__' + key + '__' + format(w, '.2f')] = base + w * signal
        anchors.append(combined)
    with_all['kernel_average'] = np.mean(anchors, axis=0)
    for w in COEF:
        with_all['add_kernel_average__' + format(w, '.2f')] = base + w * with_all['kernel_average']
    assert all(v.shape == base.shape and np.isfinite(v).all() for v in with_all.values())
    return with_all


def confirm(tag, series, pin):
    folder = t.ROOT / series / tag
    assert pin == b.sha(folder / 'issued.json')
    card = b.get(folder / 'issued.json')
    assert card['cohort'] == tag and not card['reviewed'] and card['partitions'] == len(card['jobs']) == 96
    assert card['design'] == b.sha(folder / 'design.json')
    spec = b.get(folder / 'design.json')
    expected = t.metadata()
    assert all(spec[k] == val for k, val in expected.items())
    assert spec['cohort'] == tag and spec['models'] == card['models'] == len(t.SEEN) * len(t.STARTS) * 96
    assert spec['partitions'] == b.SEEDS
    return card, folder


def audit(key):
    sd, cell = key
    z = DATA[sd]
    jname = f'{sd}_{cell:02d}'
    path = DIR / 'fits' / jname
    doc = path.with_suffix('.json')
    assert b.sha(doc) == CARD['jobs'][jname]
    note = b.get(doc)
    assert not note['held_labels'] and note['models'] == len(t.SEEN) * len(t.STARTS)
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    assert note['cfg'] == dict(
        assignment=sd,
        cell=cell,
        training=b.digest(i),
        query=b.digest(j),
        labels=b.digest(z['y'][i]),
        design=CARD['design'],
    )
    forecast = path.with_suffix('.npz')
    model = path.with_name(path.name + '_models.npz')
    assert (
        b.sha(forecast) == note['outputs'] and b.sha(model) == note['weights'] and note['bytes'] == model.stat().st_size
    )
    labels = [f'{name}__{arm}__{obj}' for name, arm, obj in t.SEEN]
    assert set(note['features']) == set(labels)
    raw = b.array(forecast)
    np.testing.assert_array_equal(raw.pop('train'), i)
    np.testing.assert_array_equal(raw.pop('query'), j)
    assert set(raw) == set(labels)
    with np.load(model, allow_pickle=False) as archive:
        assert set(archive.files) == {name + '__' + str(seed) for name in labels for seed in t.STARTS}
    values = {}
    for name, arm, obj in t.SEEN:
        label = f'{name}__{arm}__{obj}'
        assert note['features'][label]['count'] == v.WIDTH[arm]
        assert raw[label].shape == (len(t.STARTS), len(j)) and np.isfinite(raw[label]).all()
        if arm in ('chemical', 'protein'):
            t.exact(raw[label], z['drug' if arm == 'chemical' else 't'][j])
        values[label] = raw[label].mean(0)
    frames = []
    roles = []
    moves = []
    subject = z['fold'][i]
    for role, proof in zip([*np.unique(subject), cell], note['support'], strict=True):
        if role == cell:
            bank, apply = i, j
        else:
            keep, q = b.cut(subject, int(role))
            bank, apply = i[keep], i[q]
            b.disjoint(z, bank, j)
            b.disjoint(z, apply, j)
        b.disjoint(z, bank, apply)
        assert (
            proof['key'] == [sd, cell, role] and proof['train'] == b.digest(bank) and proof['apply'] == b.digest(apply)
        )
        assert proof['train_labels'] == b.digest(z['y'][bank].astype('i4'))
        assert proof['plan']['conflicts'] == 0 and proof['rows'] == len(bank) and proof['score_rows'] == len(apply)
        key = dict(assignment=sd, cell=cell, source=int(role), position='outer' if role == cell else 'inner')
        frames.append(
            dict(
                **key,
                training=len(bank),
                receiving=len(apply),
                positives=proof['positive'],
                molecules=proof['ligands'],
                proteins=proof['receptors'],
                frozen=proof['plan']['frozen_slots'],
                new_conflicts=0,
            )
        )
        for layer in proof['gates']:
            roles.append(dict(**key, **{k: val for k, val in layer.items() if isinstance(val, int)}))
        for row in proof['turnover']:
            moves.append(dict(**key, **row))
    assert len(frames) == 10
    pairs = [
        dict(assignment=sd, cell=cell, axis=k, **a)
        for k, a in zip(('drug', 'target'), note['pair_counts'], strict=True)
    ]
    return sd, cell, j, values, frames, roles, moves, pairs, note['bytes']


def pooled(records, keys, refs, root):
    scores = {k: np.mean([p[k] for z, p in records.values()], axis=0) for k in keys}
    z = next(iter(records.values()))[0]
    for q, _ in records.values():
        for field in ('drug', 't', 'dc', 'tc', 'y'):
            np.testing.assert_array_equal(q[field], z[field])
    point, flux, report = scope(z, scores)
    overview = [
        dict(method=name, **dict(zip(score.METRIC, row, strict=True))) for name, row in zip(keys, point, strict=True)
    ]
    paired = []
    for ref in refs:
        delta, width = compare(z, point, flux, keys.index(ref))
        for name, change, tol in zip(keys, delta, width, strict=True):
            if name == ref:
                continue
            row = dict(method=name, reference=ref)
            for k, d, w in zip(score.METRIC, change, tol, strict=True):
                row.update({k: d, k + '_lo': d - w, k + '_hi': d + w})
            paired.append(row)
    return report, dict(whole=overview, whole_contrasts=paired)


def run(tag, series, output, pin):
    global CARD, DIR, DATA
    assert __debug__ and 'F5_REVIEW' not in os.environ and tag in v.AXES and series.isalnum() and output.isalnum()
    CARD, DIR = confirm(tag, series, pin)
    folder = t.ROOT / output / tag
    folder.mkdir(parents=True, exist_ok=True)
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    jobs = [(sd, cell) for sd in b.SEEDS for cell in range(16)]
    with ProcessPoolExecutor(max_workers=min(20, b.THREADS), mp_context=mp.get_context('fork')) as pool:
        panels = list(pool.map(audit, jobs, chunksize=1))
    old, names, previous, _, expected = prior(tag)
    overlays = {}
    hist = {}
    checks = []
    gates = []
    changes = []
    losses = []
    bytes0 = 0
    for sd in b.SEEDS:
        z = DATA[sd]
        np.testing.assert_array_equal(z['fold'], old['fold' + str(sd)])
        count = np.zeros(len(z['fold']), int)
        data = {}
        base = old[str(sd)][:, names.index(previous)]
        for k, cell, j, values, frames, roles, moves, pairs, size in panels:
            if k != sd:
                continue
            checks.extend(frames)
            gates.extend(roles)
            changes.extend(moves)
            losses.extend(pairs)
            bytes0 += size
            count[j] += 1
            for name, value in values.items():
                data.setdefault(name, np.full(len(count), np.nan))[j] = value
        assert (count == 1).all() and len(data) == len(t.SEEN)
        values = augment(base, data)
        hist[str(sd)] = b.digest(np.column_stack(list(values.values())))
        overlays[sd] = z, values
    keys = list(overlays[b.SEEDS[0]][1])
    refs = [
        'anchor',
        'static__all__balanced',
        'static__swapped__balanced',
        'static__late_null__balanced',
        'static__direct__balanced',
        'static__all__binary',
        'relative__all__balanced',
        'relative__swapped__balanced',
        'relative__late_null__balanced',
        'relative__direct__balanced',
        'add_static__swapped__balanced__0.25',
        'add_static__late_null__balanced__0.25',
    ]
    label = folder / 'issued.json'
    meta = dict(
        tag=tag,
        models=pin,
        design=CARD['design'],
        code=b.sha(Path(__file__)),
        input=ARCHIVE[tag][1],
        responses=hist,
        arms=keys,
        references=refs,
        expected=expected,
        cohort=CARD['rows'],
        anchor=previous,
    )
    if not label.exists():
        b.write(label, meta)
    assert b.get(label) == meta
    b.log('Acquired', tag, len(keys), 'per assignment. Digest', b.sha(label))
    files = b.evaluate(tag, overlays, folder, 'graph_transfer', refs, keys)
    report, tables = pooled(overlays, keys, refs, folder)
    tables.update(eligibility=checks, exchange=gates, movement=changes, training=losses)
    for key, rows in tables.items():
        dst = folder / (key + '.tsv')
        b.table(dst, rows)
        files[dst.name] = b.sha(dst)
    with (folder / 'summary.tsv').open() as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    assert rows[0]['method'] == 'anchor' and abs(float(rows[0]['auroc']) - expected) < 1e-6
    for key in score.METRIC:
        winner = max(rows, key=lambda x: float(x[key]))
        b.log(tag, key, winner['method'], winner[key], 'vs', rows[0][key])
    receipt = dict(
        tag=tag,
        policy='development',
        names=len(keys),
        fitted=CARD['models'],
        weights_bytes=bytes0,
        source=pin,
        locked=b.sha(label),
        queries=CARD['rows'],
        anchor=previous,
        baseline=expected,
        files=files,
        pooled_support=report,
    )
    b.write(folder / 'verified.json', receipt)
    b.log('Closed', tag, receipt['fitted'], bytes0, b.sha(folder / 'verified.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('tag', choices=list(v.AXES))
    p.add_argument('series')
    p.add_argument('output')
    p.add_argument('--seal', required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.tag, args.series, args.output, args.seal)
