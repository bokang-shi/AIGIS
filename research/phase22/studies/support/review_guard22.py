"""Grade transferred corrections and deletion-policy comparisons on the reviewed F5 development panel."""

import argparse
from importlib import import_module
from pathlib import Path
import locks_guard22 as L
import review_support22 as shared

G, S, I = shared.G, shared.S, shared.inherited
D, V, N = L.D, L.V, L.N


def title(name, card):
    tag = {L.PRIMARY: 'paired_veto', L.REPLICATION: 'allocation_replication', L.STRESS: 'direct_challenge'}
    if name in tag:
        return tag[name]
    if name in L.PRIOR:
        return shared.title(name)
    if name == 'H_A_cautious':
        return 'historical'
    if name in card['winners'].values():
        return 'grouped_validation'
    if 'rotated' in name or name.endswith('_sampled'):
        return 'negative_control'
    return 'sensitivity'


def pairs_for(card):
    current = list(
        dict.fromkeys(
            [
                L.PRIMARY,
                L.REPLICATION,
                L.STRESS,
                *card['winners'].values(),
                'H_B_cautious',
                'H_A_cautious',
                'B_rotated_removed',
                'B_removed_sampled',
                'B_removed_protein',
                'B_worst',
                'B_depend',
                'B_tail',
                'B_scores_veto',
                'B_marginal_veto',
                'B_rotated_veto',
                'B_paired_caution',
                'B_paired_full',
                'A_marginal_veto',
                'A_rotated_veto',
            ]
        )
    )
    pairs = [(m, 'Komet') for m in current]
    for k in current:
        if k not in ('H_A_cautious', 'H_B_cautious'):
            pairs.append((k, 'H_B_cautious' if k.startswith('B_') else 'H_A_cautious'))
    pairs.extend(
        [
            ('B_removed', 'B_rotated_removed'),
            ('B_removed', 'B_removed_sampled'),
            ('B_removed', 'B_removed_protein'),
            ('B_paired_veto', 'B_marginal_veto'),
            ('B_paired_veto', 'B_rotated_veto'),
            ('B_paired_veto', 'B_scores_veto'),
            ('B_paired_veto', 'B_paired_full'),
            ('A_paired_veto', 'A_rotated_veto'),
            ('A_paired_veto', 'A_marginal_veto'),
        ]
    )
    return list(dict.fromkeys(pairs))


def run(pin, bootstrap):
    card, arrays = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    out = L.train.ROOT / ('intervals' if bootstrap else 'public')
    assert not out.exists()
    pairs = pairs_for(card)
    methods = list(dict.fromkeys(k for p in pairs for k in p))
    tables = {}
    G.PAIRS = pairs
    I.CORE = tuple(card['methods'][len(I.PRIOR) :])
    I.title = lambda k: title(k, card)
    I.PAIRTEST = pairs
    if bootstrap:
        tables['uncertainty'] = S.assess(card, arrays, y, methods, pairs, S.B)
        tables['fixed_work'] = G.workload_bootstrap(engine, card, arrays, y, d, t, S.B)
        tables['equal_reports'] = shared.match_tables(card, arrays, y, d, t, pairs)
    else:
        tables['selection'] = card['selection']
        fit = L.cfg.load(L.train.ROOT / 'receipt.json')
        tables['partitions'] = [v['evidence'] for v in fit['references'].values()]
        tables['metrics'], tables['pairs'] = I.grade(engine, card, arrays, y, d, t)
        tables['calibration'] = I.diagnostics(card, arrays)
        tables['crossover'] = shared.crossover(card, arrays, y, pairs)
        tables['subgroups'] = I.strata(card, arrays, y, d, t)
        tables['workload'] = G.threshold_work(engine, card, arrays, y)
        for row in tables['workload']:
            row['role'] = title(row['method'], card)
        tables['matched'] = shared.match_tables(card, arrays, y, d, t)
        at = {row['method']: row for row in tables['workload'] if row['policy'] == 'fixed_Komet'}
        for i, q in enumerate(sorted(tables['metrics'], key=lambda v: -v['precision'])):
            k = q['method']
            if (
                k
                in (
                    'Komet',
                    L.PRIMARY,
                    L.REPLICATION,
                    L.STRESS,
                    'B_rotated_veto',
                    'B_marginal_veto',
                    'H_A_cautious',
                    'H_B_cautious',
                    *card['winners'].values(),
                )
                or i < 10
            ):
                print(
                    k,
                    q['role'],
                    int(q['tp']),
                    int(q['predicted']),
                    *[round(q[n], 6) for n in ('precision', 'recall', 'mcc', 'auc', 'ap')],
                    at[k]['tp'],
                )
        print(
            'Interventions except negative controls above Komet on precision and recall',
            sum(
                row['method'].startswith(('A_', 'B_'))
                and row['method'] != 'A_support'
                and 'sampled' not in row['method']
                and 'rotated' not in row['method']
                and row['precision'] > 1540 / 1629
                and row['recall'] > 1540 / 2578
                for row in tables['metrics']
            ),
        )
    out.mkdir(exist_ok=False)
    files = {}
    for k, rows in tables.items():
        f = out / (k + '.tsv')
        D.save_rows(f, rows)
        files[f.name] = dict(rows=len(rows), sha256=D.digest(f))
    D.save_json(
        out / 'manifest.json',
        dict(
            seal=pin,
            task='F5_group_deletion_interventions',
            source=D.digest(Path(__file__)),
            files=files,
            reviewed=True,
            application=N,
            development_only=True,
            winners=card['winners'],
            primary=L.PRIMARY,
            replication=L.REPLICATION,
            stress=L.STRESS,
            review_source=D.PINNED['review']['test.csv']['sha256'],
            models=960,
            new_transforms=48,
            selection='validation grouped by receptor with lower precision criterion',
            threshold='highest MCC maximum',
            resampling=dict(draws=S.B, threshold_seed=S.SEED, work_seed=G.SEED, report_seed=shared.SEED)
            if bootstrap
            else None,
        ),
    )
    print('Verified', len(files), D.digest(out / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    p.add_argument('--bootstrap', action='store_true')
    args = p.parse_args()
    with L.threadpool_limits(1):
        run(args.seal, args.bootstrap)
