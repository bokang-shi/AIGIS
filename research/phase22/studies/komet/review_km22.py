"""Paired outcomes on the single previously inspected F5 held-protein challenge."""

import argparse
from pathlib import Path
from importlib import import_module
import numpy as np

import locks_km22 as L
import review_support22 as shared

D, c = L.D, L.c
TR, V, N = L.TR, L.V, L.N
S, I, G = shared.S, shared.inherited, shared.G
EARLY = (
    'Komet',
    'Komet_fresh',
    'B_komet_mean',
    'B_komet_full',
    'B_both_full',
    'B_both_half',
    'A_both_full',
    'A_komet_mean',
    'A_komet_full',
)
LABEL = shared.title


def title(key):
    if key in L.study.old.PRIOR:
        return LABEL(key)
    if key == 'H_A_cautious':
        return 'original_reference'
    if key == 'Komet_fresh':
        return 'same_full_training_new_runtime'
    if '_both_' in key:
        return 'two_AIGIS_objectives'
    if '_komet_' in key:
        return 'matched_Komet_plus_transferred_calibration' if key.endswith(('_full', '_half')) else 'matched_Komet'
    return 'single_objective_AIGIS'


def pairs_for():
    pairs = [('Komet_fresh', 'Komet'), *L.EQUAL]
    for who in ('B', 'A'):
        raw = who + '_komet_mean'
        cal = who + '_komet_full'
        primary = who + '_both_full'
        pairs.extend(
            [
                (raw, 'Komet'),
                (cal, 'Komet'),
                (raw, 'Komet_fresh'),
                (cal, raw),
                (who + '_komet_half', raw),
                (who + '_komet_conservative', raw),
                (who + '_komet_outer', raw),
            ]
        )
        for model in (primary, who + '_both_half'):
            for ref in ('Komet', 'Komet_fresh', raw, cal, who + '_komet_half'):
                pairs.append((model, ref))
        pairs.extend(
            [
                (who + '_both_mean', raw),
                (who + '_both_outer', who + '_komet_outer'),
                ('H_' + who + '_cautious', who + '_komet_conservative'),
                (primary, who + '_specific_full'),
                (primary, who + '_ranking_full'),
            ]
        )
        for k in ('specific', 'ranking'):
            pairs.append((who + '_' + k + '_full', who + '_' + k + '_mean'))
    pairs.extend([('B_komet_mean', 'A_komet_mean'), ('B_komet_full', 'A_komet_full'), ('B_both_full', 'A_both_full')])
    assert L.MATCH in pairs and all(p in pairs for p in L.EQUAL)
    return list(dict.fromkeys(pairs))


def selected(key):
    if key in L.study.old.PRIOR and key != 'Komet':
        return False
    return key in ('H_A_cautious', 'Komet', 'Komet_fresh') or key.startswith(('A_', 'B_'))


def budgets(key):
    assert selected(key)
    if key in ('Komet', 'Komet_fresh'):
        return dict(direction='full', references=1, base_learners=3, calibrators=0, training_rows_per_calibrator=0)
    both = '_both_' in key or key.startswith('H_')
    full = key.endswith(('_full', '_half'))
    direction = key.split('_')[1] if key.startswith('H_') else key[0]
    banks = 1 if key.endswith('_outer') else 6
    return dict(
        direction=direction,
        references=banks,
        base_learners=banks * (6 if both else 3),
        calibrators=27 if full else 0,
        training_rows_per_calibrator=2560 if full else 0,
    )


def snapshot(tables):
    by = {r['method']: r for r in tables['metrics']}
    equal = {r['method']: r for r in tables['workload'] if r['policy'] == 'fixed_Komet'}
    spent = {r['method']: r for r in tables['yield']}
    rows = []
    for key, row in by.items():
        if not selected(key) or key == 'H_A_cautious':
            continue
        primary = key in L.MATCH
        rows.append(
            dict(
                method=key,
                role=title(key),
                primary=primary,
                **budgets(key),
                pairs=N,
                reports=2578,
                connectivity_groups=2882,
                proteins=436,
                **{
                    q: row[q]
                    for q in (
                        'cutoff',
                        'predicted',
                        'tp',
                        'fp',
                        'precision',
                        'recall',
                        'mcc',
                        'auc',
                        'ap',
                        'drug_macro',
                        'protein_macro',
                    )
                },
                reports_at_1629=equal[key]['tp'],
                calls_to_1540=spent[key]['first_calls'],
            )
        )
    models = set(by)
    for a, b in L.EQUAL:
        assert a in models and b in models and budgets(a) == budgets(b)
    return rows


def group_sensitivity(card, arrays, y):
    import contrast_guard22 as probe

    probe.METHODS = list(EARLY[1:]) + ['B_ranking_full', 'B_specific_full']
    probe.PAIRS = [
        L.MATCH,
        ('B_both_full', 'B_komet_full'),
        ('B_both_half', 'B_komet_half'),
        ('B_both_full', 'Komet'),
        ('B_komet_mean', 'Komet'),
        ('A_both_full', 'A_komet_mean'),
        ('A_both_full', 'A_komet_full'),
        ('B_specific_full', 'B_komet_full'),
        ('B_ranking_full', 'B_komet_full'),
        ('Komet_fresh', 'Komet'),
    ]
    if 'B_komet_half' not in probe.METHODS:
        probe.METHODS.append('B_komet_half')
    _, t, g, _ = D.packet()
    return probe.deletion(card, arrays, y, {'protein': t[TR:], 'connectivity': g[TR:]})


def run(pin, action):
    card, arrays = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(np.unique(d)) == 2882 and len(np.unique(t)) == 436 and int(y.sum()) == 2578
    pairs = pairs_for()
    methods = list(dict.fromkeys(k for p in pairs for k in p))
    G.PAIRS = pairs
    I.CORE = tuple(card['methods'][len(I.PRIOR) :])
    I.title = title
    I.PAIRTEST = pairs
    shared.title = title
    folder = L.study.ROOT / action
    assert not folder.exists()
    tables = {}
    if action == 'intervals':
        tables['uncertainty'] = S.assess(card, arrays, y, methods, pairs, S.B)
        tables['fixed_work'] = G.workload_bootstrap(engine, card, arrays, y, d, t, S.B)
        tables['equal_reports'] = shared.match_tables(card, arrays, y, d, t, pairs)
    elif action == 'sensitivity':
        tables['group_deletion'] = group_sensitivity(card, arrays, y)
    else:
        assert action == 'public'
        tables['drift'] = card['drift']
        tables['metrics'], tables['pairs'] = I.grade(engine, card, arrays, y, d, t)
        tables['calibration'] = I.diagnostics(card, arrays)
        tables['subgroups'] = I.strata(card, arrays, y, d, t)
        tables['workload'] = G.threshold_work(engine, card, arrays, y)
        tables['yield'] = shared.match_tables(card, arrays, y, d, t)
        tables['crossover'] = shared.crossover(card, arrays, y, pairs)
        for row in tables['workload']:
            row['role'] = title(row['method'])
        tables['summary'] = snapshot(tables)
        for r in tables['summary']:
            k = r['method']
            if k in EARLY or k.startswith(('B_specific_', 'B_ranking_', 'B_komet_')):
                print(
                    k,
                    int(r['tp']),
                    int(r['predicted']),
                    *[round(r[x], 6) for x in ('precision', 'recall', 'mcc', 'auc', 'ap')],
                    int(r['reports_at_1629']),
                )
    folder.mkdir()
    files = {}
    for name, values in tables.items():
        path = folder / (name + '.tsv')
        D.save_rows(path, values)
        files[path.name] = dict(rows=len(values), sha256=c.digest(path))
    D.save_json(
        folder / 'manifest.json',
        dict(
            seal=pin,
            files=files,
            source=c.digest(Path(__file__)),
            development_only=True,
            records=N,
            reports=int(y.sum()),
            review=D.PINNED['review']['test.csv']['sha256'],
            primary=list(L.MATCH),
            threshold='per-model validation maximum MCC',
            comparison_pairs=len(pairs),
            equal_count_pairs=len(L.EQUAL),
            draws=S.B if action == 'intervals' else 0,
        ),
    )
    print('Verified', len(files), c.digest(folder / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('public', 'intervals', 'sensitivity'))
    p.add_argument('--seal', required=True)
    opt = p.parse_args()
    with L.study.train.threadpool_limits(1):
        run(opt.seal, opt.action)
