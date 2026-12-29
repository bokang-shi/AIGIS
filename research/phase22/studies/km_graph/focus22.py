"""Cycle concentration and formal additive controls on the previously signed development panels."""

from pathlib import Path
import argparse, os, csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import fixed_test22 as f
import additive22 as additive

b, t = f.b, f.t
NAMES = [
    *f.ARMS,
    *f.EARLY,
    'historical_rate',
    'historical_policy',
    'historical_history',
    'historical_landmark',
    'historical_exact',
    'historical_permuted',
    'historical_raw',
]


def worker(key):
    sd, cell = key
    z = DATA[sd]
    fold, raw = SCORES[sd]
    assert np.array_equal(fold, z['fold'])
    i, j = b.cut(fold, cell)
    b.disjoint(z, i, j)
    y = z['y'][j].astype('i4')
    d = z['drug'][j]
    target = z['t'][j]
    active, proof, rings, incomplete = f.moves(d, target, y, j)
    assert not incomplete
    assert proof['eligible'] == int(active.sum())
    values = raw[j]
    xx = (values - values.mean(0)) / np.maximum(values.std(0), 1.0e-10)
    responses = {}
    for group, ix in rings:
        yy = y[ix]
        delta = f.verify_differences(d[ix], target[ix], 2 * yy - 1, xx[ix])
        assert np.max(abs(delta[-7:-3])) < 1.0e-7
        delta[-7:-3] = 0.0
        responses[group] = delta
    return sd, cell, responses


def load(tag, control, fit):
    base = t.ROOT / 'marginA' / tag
    card = b.get(base / 'verified.json')
    assert b.sha(base / 'verified.json') == control and b.sha(base / 'issuance.json') == card['locked']
    assert all(b.sha(base / name) == pin for name, pin in card['files'].items())
    prior = card['inputs']
    datasets = f.locked_scores(tag, prior['bridge'], prior['cycle'])
    assert prior['data'] == {str(s): b.digest(x[1]) for s, x in datasets.items()}
    addition = t.ROOT / 'additiveA' / tag
    assert b.sha(addition / 'issued.json') == fit
    rec = b.get(addition / 'issued.json')
    assert not rec['reviewed'] and rec['design'] == b.sha(addition / 'design.json') and rec['cohort'] == tag
    assert b.get(addition / 'design.json') == additive.config(tag)
    names = list(additive.ARMS + additive.INTER)
    slots = [names.index(name.split('_', 1)[1]) for name in NAMES[-7:]]
    combined = {}
    for sd, (fold, initial) in datasets.items():
        scores = np.full((len(fold), len(slots)), np.nan)
        for cell in range(16):
            stem = f'{sd}_{cell:02d}'
            folder = addition / 'fits' / stem
            assert b.sha(folder.with_suffix('.json')) == rec['slots'][stem]
            receipt = b.get(folder.with_suffix('.json'))
            assert b.sha(folder.with_suffix('.npz')) == receipt['predictions']
            i, j = b.cut(fold, cell)
            assert receipt['cfg']['fit'] == b.digest(i) and receipt['cfg']['test'] == b.digest(j)
            with np.load(folder.with_suffix('.npz'), allow_pickle=False) as src:
                matrix = src['values']
                assert b.digest(matrix) == receipt['scores']
                scores[j] = matrix[:, slots]
        assert np.isfinite(scores).all()
        combined[sd] = fold, np.column_stack([initial, scores])
    return card, base, combined


def aggregate(x, w=None):
    if w is None:
        w = np.ones(len(x))
    assert len(x) > 0 and len(w) == len(x) and np.all(w > 0)
    w = w / w.sum()
    y = (x > 1.0e-10).astype(float) + 0.5 * (abs(x) <= 1.0e-10)
    return (w @ x, w @ y)


def diagnose(pools, z):
    keys = list(pools)
    x = np.stack([np.mean(pools[k], axis=0) for k in keys])
    means, concord = aggregate(x)
    vector = (x > 1.0e-10).astype(float) + 0.5 * (abs(x) <= 1.0e-10)
    checks = []
    for kind in ('edges', 'drug', 't', 'dc', 'tc'):
        counts = {}
        for j, k in enumerate(keys):
            members = k if kind == 'edges' else set(z[kind][list(k)])
            for v in members:
                counts.setdefault(int(v), []).append(j)
        weights = np.zeros(len(x))
        # Give each entity one unit split among the cycles that touch it.
        ranked = sorted(counts.values(), key=lambda idx: (-len(idx), idx[0]))
        loses = []
        for ids in ranked:
            weights[ids] += 1.0 / len(ids)
            if len(ids) < len(x):
                loses.append((len(x) * concord - vector[ids].sum(0)) / (len(x) - len(ids)))
        assert len(loses)
        minimum, maximum = np.min(loses, axis=0), np.max(loses, axis=0)
        wmean, wins = aggregate(x, weights)
        for budget in (1, 3, 5):
            deletion = np.unique(np.concatenate(ranked[: min(budget, len(ranked))]))
            keep = np.ones(len(x), bool)
            keep[deletion] = False
            subset, kept = aggregate(x[keep]) if np.any(keep) else (['na'] * len(NAMES), ['na'] * len(NAMES))
            for j, name in enumerate(NAMES):
                checks.append(
                    dict(
                        unit=kind,
                        method=name,
                        removed_units=min(budget, len(ranked)),
                        unique_units=len(counts),
                        cycles=len(x),
                        removed=len(deletion),
                        remaining=int(keep.sum()),
                        average=means[j],
                        concordance=concord[j],
                        unit_average=wmean[j],
                        unit_concordance=wins[j],
                        min_leave_one=minimum[j],
                        max_leave_one=maximum[j],
                        remaining_average=subset[j],
                        remaining_concordance=kept[j],
                    )
                )
    lengths = np.asarray(list(map(len, keys)))
    bysize = []
    for k, keep in [('four', lengths == 4), ('six', lengths == 6), ('long', lengths > 6), ('all', lengths > 0)]:
        if keep.sum() == 0:
            continue
        val, win = aggregate(x[keep])
        for j, arm in enumerate(NAMES):
            bysize.append(dict(size=k, method=arm, cycles=int(keep.sum()), mean=val[j], concordance=win[j]))
    return checks, bysize


def run(tag, control, fit, series):
    global DATA, SCORES
    assert __debug__ and 'F5_REVIEW' not in os.environ and series.isalnum()
    card, base, SCORES = load(tag, control, fit)
    root = t.ROOT / series / tag
    root.mkdir(parents=True, exist_ok=True)
    record = dict(
        control=control,
        models=fit,
        tag=tag,
        code=b.sha(Path(__file__)),
        scores={str(k): b.digest(x[1]) for k, x in SCORES.items()},
    )
    lock = root / 'issuance.json'
    if not lock.exists():
        b.write(lock, record)
    assert b.get(lock) == record
    DATA = {sd: b.pack(tag, sd) for sd in b.SEEDS}
    with ProcessPoolExecutor(max_workers=min(b.THREADS, 20), mp_context=mp.get_context('fork')) as pool:
        results = list(pool.map(worker, [(sd, j) for sd in b.SEEDS for j in range(16)]))
    pools = {}
    for sd, cell, batch in results:
        for key, v in batch.items():
            pools.setdefault(key, []).append(v)
    assert sum(len(x) for x in pools.values()) == card['summary']['complete_cycles']
    assert len(pools) == card['summary']['distinct_cycles']
    checks, sizes = diagnose(pools, DATA[b.SEEDS[0]])
    reference = {r['method']: r for r in sizes if r['size'] == 'all'}
    with (base / 'interactions.tsv').open() as fp:
        for r in csv.DictReader(fp, delimiter='\t'):
            if r['assignment'] == 'combined' and r['condition'] == 'unique':
                row = reference[r['arm']]
                assert abs(float(r['concordance']) - row['concordance']) < 1.0e-9
                assert abs(float(r['margin']) - row['mean']) < 1.0e-9
    files = {}
    for name, rows in [('exposures', checks), ('lengths', sizes)]:
        dest = root / (name + '.tsv')
        b.table(dest, rows)
        files[dest.name] = b.sha(dest)
    b.write(
        root / 'verified.json',
        dict(tag=tag, policy='development', locked=b.sha(lock), files=files, concentration='unique cycles'),
    )
    b.log('Closed', tag, b.sha(root / 'verified.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--control', nargs=2)
    p.add_argument('--fit', nargs=2)
    p.add_argument('--output', default='focusA')
    opts = p.parse_args()
    with threadpool_limits(1):
        for tag, control, fit in zip(('bindingdb', 'biosnap'), opts.control, opts.fit, strict=True):
            run(tag, control, fit, opts.output)
