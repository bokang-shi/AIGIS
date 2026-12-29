"""Grade the preselected upper and lower biological support assignments on the development file."""

import argparse
from pathlib import Path
from importlib import import_module
import numpy as np
import locks_routekm22 as M
import review_support22 as study

S, G, I = study.S, study.G, study.inherited
D, c = M.D, M.c
V, N = M.V, M.N
TITLE = study.title


def title(name):
    if name in M.prior.PRIOR:
        return TITLE(name)
    if name in M.PREVIOUS:
        return 'existing_control'
    if name == M.MAIN:
        return 'primary'
    if name in M.COMPARISON:
        return 'direct_assignment_contrast'
    if name.endswith('two_routes'):
        return 'two_reference_collections'
    return 'single_choice_control'


def contrasts():
    pairs = []
    for prefix, (a, b) in M.ROLES.items():
        for x, y in [('nearest', 'further'), ('eight', 'opposite_eight'), ('prefer', 'avoid'), ('nearest', 'hash')]:
            pairs.append((prefix + '_' + x, prefix + '_' + y))
        pairs.extend(
            [
                (prefix + '_rescue_B', b),
                (prefix + '_rescue_A', a),
                (prefix + '_nearest', b),
                (prefix + '_prefer', b),
                (prefix + '_two_routes', b),
            ]
        )
    for k in (
        'full_rescue_B',
        'full_nearest',
        'full_prefer',
        'full_eight',
        'full_two_routes',
        'half_rescue_B',
        'half_nearest',
        'earlier_nearest',
    ):
        pairs.append((k, 'Komet'))
    return list(dict.fromkeys(pairs))


def conditional(engine, card, arrays, y, d, t):
    subset = arrays['challenge'][V:] != 0
    selected = [(k + '_prefer', k + '_avoid') for k in M.ROLES]
    selected.extend([(k + '_rescue_B', b) for k, (_, b) in M.ROLES.items()])
    keys = list(dict.fromkeys(k for pair in selected for k in pair))
    order = [card['methods'].index(k) for k in keys]
    cut = np.array([card['policies']['validation_cutoffs'][k] for k in keys])
    x = arrays['scores'][V:, order][subset]
    stats, errors, sizes, flags = engine.get_stats(x, cut, y[subset], d[subset], t[subset])
    np.testing.assert_array_equal(flags, arrays['decisions'][:, 0, order][subset])
    rows = G.signs(keys, stats, errors, sizes, flags, selected, group='absolute_affinity_gap_at_least_005')
    for q in rows:
        q.update(
            proteins=len(np.unique(t[subset])),
            connectivities=len(np.unique(d[subset])),
            reports=int(y[subset].sum()),
            sampled=int((1 - y[subset]).sum()),
        )
    by = []
    for label, ind in [('A_gain', 1), ('B_gain', -1), ('similar', 0)]:
        used = arrays['challenge'][V:] == ind
        for key in keys:
            i = card['methods'].index(key)
            by.append(
                dict(
                    stratum=label,
                    method=key,
                    proteins=len(np.unique(t[used])),
                    groups=len(np.unique(d[used])),
                    **G.simple_class(y[used], arrays['scores'][V:, i][used], arrays['decisions'][:, 0, i][used]),
                )
            )
    return rows, by


def run(pin, bootstrap):
    card, arrays = M.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    out = M.study.ROOT / 'route' / ('intervals' if bootstrap else 'public')
    assert not out.exists()
    pairs = contrasts()
    methods = list(dict.fromkeys(v for p in pairs for v in p))
    G.PAIRS = pairs
    I.CORE = tuple(card['methods'][len(I.PRIOR) :])
    I.title = title
    I.PAIRTEST = pairs
    study.title = title
    result = {}
    if bootstrap:
        result['uncertainty'] = S.assess(card, arrays, y, methods, pairs, S.B)
        result['fixed_work'] = G.workload_bootstrap(engine, card, arrays, y, d, t, S.B)
        result['equal_reports'] = study.match_tables(card, arrays, y, d, t, pairs)
    else:
        result['roles'] = card['roles']
        result['metrics'], result['pairs'] = I.grade(engine, card, arrays, y, d, t)
        result['calibration'] = I.diagnostics(card, arrays)
        result['subgroups'] = I.strata(card, arrays, y, d, t)
        result['crossover'] = study.crossover(card, arrays, y, pairs)
        result['workload'] = G.threshold_work(engine, card, arrays, y)
        result['costs'] = study.match_tables(card, arrays, y, d, t)
        for r in result['workload']:
            r['role'] = title(r['method'])
        result['assignment'], result['conditional'] = conditional(engine, card, arrays, y, d, t)
        at = {row['method']: row for row in result['workload'] if row['policy'] == 'fixed_Komet'}
        for row in result['metrics']:
            name = row['method']
            if name in (
                'B_both_full',
                'A_both_full',
                'Komet',
                'half_rescue_B',
                'earlier_nearest',
                'half_nearest',
            ) or name.startswith('full'):
                print(
                    name,
                    int(row['tp']),
                    int(row['predicted']),
                    *[round(row[k], 6) for k in ('precision', 'recall', 'auc', 'protein_macro')],
                    int(at[name]['tp']),
                )
        for row in result['assignment']:
            if row['method'] == 'full_prefer' and row['metric'] in ('auc', 'ap', 'protein_macro'):
                print(row['rows'], row['metric'], *[round(row[k], 5) for k in ('difference', 'low', 'high')])
    out.mkdir(parents=True)
    files = {}
    for k, data in result.items():
        path = out / (k + '.tsv')
        D.save_rows(path, data)
        files[path.name] = dict(rows=len(data), sha256=c.digest(path))
    D.save_json(
        out / 'manifest.json',
        dict(
            seal=pin,
            source=c.digest(Path(__file__)),
            files=files,
            development_only=True,
            primary=M.MAIN,
            intervention=list(M.COMPARISON),
            review_sha256=D.PINNED['review']['test.csv']['sha256'],
            draws=S.B if bootstrap else 0,
            choices=30,
        ),
    )
    print('Verified', len(files), c.digest(out / 'manifest.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--seal', required=True)
    cli.add_argument('--bootstrap', action='store_true')
    args = cli.parse_args()
    with M.study.train.threadpool_limits(1):
        run(args.seal, args.bootstrap)
