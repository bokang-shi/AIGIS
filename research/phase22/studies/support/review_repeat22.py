"""Review the pre-locked F5 score-only calibration sensitivity experiment."""

import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
import locks_repeat22 as L
import review_support22 as shared

G, S, I = shared.G, shared.S, shared.inherited
D, V, N = L.D, L.V, L.N
LOOKUPS = ('both', 'starts', 'groups', 'all', 'r0s0')
SCORES = ('full', 'half')
CELLS = [(r, s) for r in range(4) for s in range(4)]


def title(name):
    if name in L.PRIOR:
        return shared.title(name)
    if name == 'H_A_cautious':
        return 'historical'
    if name == L.PRIMARY:
        return 'both_changed'
    if name == L.REPLICATION:
        return 'other_allocation'
    if name == L.SECONDARY:
        return 'half_correction'
    if '_r0s0_' in name:
        return 'same_fit_control'
    if '_r' in name:
        return 'seed_sensitivity'
    return 'consensus_control'


def comparisons():
    core = [f'{arm}_{k}_{scale}' for arm in ('B', 'A') for k in LOOKUPS for scale in SCORES]
    pairs = [(k, 'Komet') for k in core]
    for who in ('B', 'A'):
        for q in ('half', 'full'):
            name = who + '_both_' + q
            pairs.extend([(name, who + '_r0s0_' + q), (name, 'H_' + who + '_cautious')])
    pairs.extend([(L.PRIMARY, L.SECONDARY), (L.PRIMARY, L.REPLICATION)])
    return pairs


def sensitivity(rows):
    z = {r['method']: r for r in rows}
    k = z['Komet']
    summary = []
    for allocation in ('A', 'B'):
        for kind in ('full', 'half'):
            sets = dict(
                all=CELLS,
                both=[(i, j) for i, j in CELLS if i > 0 and j > 0],
                starts=[(0, j) for j in range(1, 4)],
                groups=[(i, 0) for i in range(1, 4)],
            )
            for varied, keys in sets.items():
                points = [z[f'{allocation}_r{i}s{j}_{kind}'] for i, j in keys]
                better = np.array([(r['precision'] > k['precision'], r['recall'] > k['recall']) for r in points])
                for metric in ('precision', 'recall', 'mcc', 'tp', 'fp', 'predicted', 'auc', 'cutoff'):
                    v = [p[metric] for p in points]
                    summary.append(
                        dict(
                            allocation=allocation,
                            correction=kind,
                            varied=varied,
                            values=len(points),
                            precision_above=int(better[:, 0].sum()),
                            recall_above=int(better[:, 1].sum()),
                            both_above=int(better.all(1).sum()),
                            metric=metric,
                            minimum=float(np.min(v)),
                            median=float(np.median(v)),
                            mean=float(np.mean(v)),
                            maximum=float(np.max(v)),
                            stdev=float(np.std(v)),
                        )
                    )
    return summary


def run(pin, bootstrap):
    card, arrays = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    target = L.fit.ROOT / ('intervals' if bootstrap else 'public')
    assert not target.exists()
    pairs = comparisons()
    methods = list(dict.fromkeys(k for p in pairs for k in p))
    tables = {}
    G.PAIRS = pairs
    I.CORE = tuple(card['methods'][len(I.PRIOR) :])
    I.title = title
    I.PAIRTEST = pairs
    if bootstrap:
        tables['uncertainty'] = S.assess(card, arrays, y, methods, pairs, S.B)
        tables['fixed_work'] = G.workload_bootstrap(engine, card, arrays, y, d, t, S.B)
        tables['equal_reports'] = shared.match_tables(card, arrays, y, d, t, pairs)
    else:
        tables['metrics'], tables['pairs'] = I.grade(engine, card, arrays, y, d, t)
        tables['calibration'] = I.diagnostics(card, arrays)
        tables['crossings'] = sensitivity(tables['metrics'])
        tables['crossover'] = shared.crossover(card, arrays, y, pairs)
        tables['subgroups'] = I.strata(card, arrays, y, d, t)
        tables['workload'] = G.threshold_work(engine, card, arrays, y)
        for r in tables['workload']:
            r['role'] = title(r['method'])
        tables['matched'] = shared.match_tables(card, arrays, y, d, t)
        at = {r['method']: r for r in tables['workload'] if r['policy'] == 'fixed_Komet'}
        for row in tables['metrics']:
            who = row['method']
            if who == 'Komet' or who.startswith(('B_both', 'A_both', 'B_starts', 'B_groups', 'B_all', 'B_r0s0')):
                print(
                    who,
                    int(row['tp']),
                    int(row['predicted']),
                    *[round(row[k], 6) for k in ('precision', 'recall', 'mcc', 'auc')],
                    int(at[who]['tp']),
                )
        for row in tables['crossings']:
            if row['metric'] == 'precision' and row['varied'] in ('both', 'all'):
                print(
                    row['allocation'],
                    row['correction'],
                    row['varied'],
                    row['both_above'],
                    row['values'],
                    *[round(row[k], 6) for k in ('minimum', 'median', 'maximum')],
                )
    target.mkdir(exist_ok=False)
    files = {}
    for k, rows in tables.items():
        file = target / (k + '.tsv')
        D.save_rows(file, rows)
        files[file.name] = dict(rows=len(rows), sha256=D.digest(file))
    D.save_json(
        target / 'manifest.json',
        dict(
            seal=pin,
            files=files,
            source=D.digest(Path(__file__)),
            development_only=True,
            primary=L.PRIMARY,
            secondary=L.SECONDARY,
            replication=L.REPLICATION,
            models=3840,
            new_models=3600,
            controls=240,
            application=N,
            positive=int(y.sum()),
            review_source=D.PINNED['review']['test.csv']['sha256'],
            draws=S.B if bootstrap else 0,
        ),
    )
    print('Verified', len(files), D.digest(target / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    p.add_argument('--bootstrap', action='store_true')
    a = p.parse_args()
    with L.threadpool_limits(1):
        run(a.seal, a.bootstrap)
