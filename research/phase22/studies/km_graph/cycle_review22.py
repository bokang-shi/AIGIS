"""Verify receipt digests, dual degrees and exact occupied-table perturbations before scoring."""

import argparse, csv, multiprocessing as mp, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import cycle_train22 as study
import bridge_review22 as original
from report22 import prior, ARCHIVE
import score20 as score

b, t, v = study.b, study.t, study.v
COSTS = [f'constrained{h}' for h in range(3)]
LOSS = study.LOSSES
NAMES = [arm + '__' + obj for arm in study.ARMS for obj in LOSS]
BASE = 'aligned__balanced'


def confirm(tag, pin):
    folder = t.ROOT / study.SERIES / tag
    assert b.sha(folder / 'issued.json') == pin
    card = b.get(folder / 'issued.json')
    assert card['cohort'] == tag and not card['reviewed'] and card['partitions'] == len(card['jobs']) == 96
    assert b.sha(folder / 'design.json') == card['design']
    spec = b.get(folder / 'design.json')
    assert spec == study.spec(tag) and spec['models'] == card['models'] == len(NAMES) * len(t.STARTS) * 96
    reference = t.ROOT / study.PRIOR / tag
    return folder, card, reference, b.get(reference / 'issued.json')


def audit(key):
    sd, cell = key
    z = DATA[sd]
    i, j = b.cut(z['fold'], cell)
    b.disjoint(z, i, j)
    stem = f'{sd}_{cell:02d}'
    path = DIR / 'fits' / stem
    previous = PREV / 'fits' / stem
    prior = previous.with_suffix('.json')
    doc = path.with_suffix('.json')
    assert b.sha(doc) == CARD['jobs'][stem] and b.sha(prior) == PCARD['jobs'][stem]
    note = b.get(doc)
    before = b.get(prior)
    assert note['reference'] and not note['held_labels'] and note['models'] == len(NAMES) * len(t.STARTS)
    assert note['cfg'] == dict(
        sd=sd,
        cell=cell,
        train=b.digest(i),
        test=b.digest(j),
        training=b.digest(z['y'][i]),
        spec=CARD['design'],
        prior=b.sha(prior),
    )
    assert note['columns'] == {k: (204 if k == 'residual' else 272 if k == 'complete' else 68) for k in study.ARMS}
    weights = path.with_name(stem + '_models.npz')
    forecast = path.with_suffix('.npz')
    old = previous.with_suffix('.npz')
    assert (
        b.sha(weights) == note['weights']
        and note['bytes'] == weights.stat().st_size
        and b.sha(forecast) == note['forecast']
        and b.sha(old) == before['outputs']
    )
    with np.load(weights, allow_pickle=False) as f:
        assert set(f.files) == {k + '__' + str(seed) for k in NAMES for seed in t.STARTS}
    raw = b.array(forecast)
    np.testing.assert_array_equal(raw.pop('train'), i)
    np.testing.assert_array_equal(raw.pop('test'), j)
    assert set(raw) == set(NAMES)
    with np.load(old, allow_pickle=False) as pf:
        for obj in LOSS:
            label = 'relative__all__' + obj
            np.testing.assert_array_equal(raw['aligned__' + obj], pf[label])
            assert note['train']['aligned'] == before['features'][label]['training']
            assert note['test']['aligned'] == before['features'][label]['receiving']
    assert all(x.shape == (len(t.STARTS), len(j)) and np.isfinite(x).all() for x in raw.values())
    voters = {k: raw[k].mean(0) for k in NAMES}
    frames = []
    roles = z['fold'][i]
    for role, proof, proof0 in zip([*np.unique(roles), cell], note['sources'], before['support'], strict=True):
        if role == cell:
            bank, apply = i, j
        else:
            keep, q = b.cut(roles, int(role))
            bank, apply = i[keep], i[q]
            b.disjoint(z, bank, j)
            b.disjoint(z, apply, j)
        b.disjoint(z, bank, apply)
        source = (sd, cell, int(role))
        assert proof['role'] == proof0['key'] == list(source)
        assert (
            proof['fit'] == b.digest(bank) == proof0['train'] and proof['trial'] == b.digest(apply) == proof0['apply']
        )
        assert len(apply) == proof['issued']
        y = z['y'][bank].astype('i4')
        assert proof['signed'] == proof0['train_labels'] == b.digest(y)
        (_, ix), _, (_, jx), _ = v.partition(z, bank, apply)
        signals, meta = study.fixed.assignments(ix.ravel(), jx.ravel(), y, source)
        assert all(proof[k] == val for k, val in meta.items())
        assert proof['interventions'] == {k: b.digest(x) for k, x in signals.items()}
        change = meta.pop('changes')
        distance = meta.pop('independent_distance')
        changed = np.vstack([signals[k] != y for k in COSTS])
        assert max(change[k] for k in COSTS) <= change['maximal'] <= meta['eligible']
        assert not (sum(distance) % 2)
        row = dict(
            assignment=sd,
            cell=cell,
            source=int(role),
            position='outer' if role == cell else 'inner',
            receiving=len(apply),
            **meta,
        )
        row.update({'changed_' + k: n for k, n in change.items()})
        row.update({'distance_' + k: n for k, n in zip(('10', '20', '21'), distance, strict=True)})
        row.update(
            changed_any=int(changed.any(0).sum()),
            changed_all=int(changed.all(0).sum()),
            different=int(np.any(changed[1:] != changed[0], axis=0).sum()),
        )
        assert row['changed_any'] <= meta['eligible'] and row['different'] == sum(distance) // 2
        frames.append(row)
    assert len(frames) == 10
    return sd, j, voters, frames, weights.stat().st_size


def augment(base, raw):
    entries = {'anchor': base, **raw}
    for obj in LOSS:
        entries['constrained_mean__' + obj] = np.mean([raw[k + '__' + obj] for k in COSTS], axis=0)
        for key in ('support', 'global', 'constrained_mean'):
            entries['difference_' + key + '__' + obj] = raw['aligned__' + obj] - entries[key + '__' + obj]
    for key in list(entries):
        if key.endswith('__balanced'):
            for w in original.COEF:
                entries['add_' + key + '__' + format(w, '.2f')] = base + w * entries[key]
    assert all(x.shape == base.shape and np.isfinite(x).all() for x in entries.values())
    return entries


def totals(checks):
    result = []
    for pos in ('outer', 'inner'):
        part = [r for r in checks if r['position'] == pos]
        total = {k: sum(x[k] for x in part) for k in part[0] if k not in ('position', 'assignment', 'cell', 'source')}
        total.update(immobile=sum(not x['eligible'] for x in part), all_same=sum(not x['different'] for x in part))
        result.append(dict(position=pos, contexts=len(part), **total))
    return result


def run(tag, output, pin):
    global CARD, DIR, DATA, PREV, PCARD
    assert __debug__ and 'F5_REVIEW' not in os.environ and tag in v.AXES and output.isalnum()
    DIR, CARD, PREV, PCARD = confirm(tag, pin)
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
    bytes0 = 0
    for sd in b.SEEDS:
        z = DATA[sd]
        np.testing.assert_array_equal(z['fold'], old['fold' + str(sd)])
        count = np.zeros(len(z['fold']), int)
        data = {}
        base = old[str(sd)][:, names.index(previous)]
        for k, j, values, frames, size in panels:
            if k != sd:
                continue
            checks.extend(frames)
            bytes0 += size
            count[j] += 1
            for name, value in values.items():
                data.setdefault(name, np.full(len(count), np.nan))[j] = value
        assert (count == 1).all() and len(data) == len(NAMES)
        values = augment(base, data)
        hist[str(sd)] = b.digest(np.column_stack(list(values.values())))
        overlays[sd] = z, values
    mobility = totals(checks)
    assert mobility[0]['contexts'] == 96 and mobility[1]['contexts'] == 864
    assert (mobility[0]['eligible'], mobility[0]['rows']) == {
        'bindingdb': (148136, 806112),
        'biosnap': (119896, 527364),
    }[tag]
    keys = list(overlays[b.SEEDS[0]][1])
    refs = [
        'anchor',
        BASE,
        'constrained_mean__balanced',
        'maximal__balanced',
        'support__balanced',
        'global__balanced',
        'ligand__balanced',
        'receptor__balanced',
        *[k + '__balanced' for k in COSTS],
        'aligned__binary',
        'constrained_mean__binary',
        'add_aligned__balanced__0.25',
        'add_constrained_mean__balanced__0.25',
        'add_support__balanced__0.25',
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
    files = b.evaluate(tag, overlays, folder, 'fixed_support', refs, keys)
    report, tables = original.pooled(overlays, keys, refs, folder)
    tables.update(exchanges=checks, mobility=mobility)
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
    p.add_argument('output')
    p.add_argument('--seal', required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.tag, args.output, args.seal)
