"""Conditional grades for locked near-complete six-reference predictions."""

import argparse
from importlib import import_module
import numpy as np

import locks_near22 as K
import review_family22 as G
import decision_uncertainty22 as S

D = K.D
V, N = D.VA, D.TE
PRIOR = (
    'Komet',
    'AIGIS',
    'A_support',
    'H_B_cautious',
    'D_eligible_cautious',
    'random_mean',
    'apart_lower',
    'apart_mean',
)
CORE = (
    'nested_lower',
    'nested_mean',
    'nested_within',
    'nested_between',
    'large_lower',
    'lower_tail',
    'lower_guarded',
    'lower_credible',
    'mean_tail',
)
PAIRTEST = [(m, 'Komet') for m in CORE] + [(m, 'H_B_cautious') for m in (K.CHOICE, K.CAL)]
PAIRTEST.extend(
    [
        (K.CHOICE, 'D_eligible_cautious'),
        (K.CHOICE, 'apart_lower'),
        (K.CHOICE, 'AIGIS'),
        (K.CHOICE, 'nested_within'),
        (K.CHOICE, 'large_lower'),
        (K.CAL, K.CHOICE),
        ('mean_tail', 'nested_mean'),
    ]
)


def title(m):
    if m == K.CHOICE:
        return 'primary_classifier'
    if m == K.CAL:
        return 'primary_calibration'
    if m in PRIOR:
        return G.choice(m)
    if m.startswith(('mean_', 'lower_')):
        return 'calibration_sensitivity'
    return 'penalty_sensitivity'


def grade(engine, card, arrays, y, d, t):
    names = card['methods']
    cutoffs = card['policies']['validation_cutoffs']
    all_pairs = [(key, baseline) for key in names if key not in PRIOR for baseline in ('Komet', 'H_B_cautious')]
    all_pairs.extend(p for p in PAIRTEST if p not in all_pairs)
    score = arrays['scores'][V:]
    cut = np.array([cutoffs[k] for k in names])
    metrics, errors, sizes, flags = engine.get_stats(score, cut, y, d, t)
    np.testing.assert_array_equal(flags, arrays['decisions'][:, 0])
    base = [
        dict(
            method=m,
            role=title(m),
            n=N,
            positive=int(y.sum()),
            cutoff=c,
            drug_mixed=sizes['drug_macro'][0],
            protein_mixed=sizes['protein_macro'][0],
        )
        for m, c in zip(names, cut)
    ]
    observed = G.add_metrics(base, {**engine.classifier_rates(flags, y), **metrics})
    anchors = [
        (1540, 1629),
        (1973, 2148),
        (2045, 2255),
        (1795, 1905),
        (1790, 1872),
        (1998, 2197),
        (2045, 2277),
        (2088, 2346),
    ]
    assert tuple(names[: len(PRIOR)]) == PRIOR
    for row, (tp, n) in zip(observed, anchors):
        assert row['predicted'] == n and row['tp'] == tp
    paired = G.signs(names, metrics, errors, sizes, flags, all_pairs)
    return observed, paired


def strata(card, values, y, d, t):
    rows = []
    for key, labels in [('frequency', K.L.FREQUENCY), ('affinity', K.L.AFFINITY)]:
        b = values[key][-N:]
        for j, label in enumerate(labels):
            group = b == j
            for m in (*PRIOR, *CORE):
                k = card['methods'].index(m)
                s = values['scores'][V:, k][group]
                flags = values['decisions'][:, 0, k][group]
                rows.append(
                    dict(
                        method=m,
                        axis=key,
                        stratum=label,
                        proteins=len(np.unique(t[group])),
                        connectivity=len(np.unique(d[group])),
                        **G.simple_class(y[group], s, flags),
                    )
                )
    return rows


def diagnostics(card, values):
    rows = []
    validation = D.validation()
    training = D.packet()[-1]
    cut = card['policies']['validation_cutoffs']
    for k, name in enumerate(card['methods']):
        s = values['scores'][:V, k]
        rows.append(
            dict(
                method=name,
                role=title(name),
                data='validation',
                cutoff=cut[name],
                **G.simple_class(validation, s, s >= cut[name]),
            )
        )
    for k, name in enumerate(values['grouped'].tolist()):
        s = values['oof'][:, k]
        rows.append(
            dict(
                method=name,
                role=title(name),
                data='omitted_training',
                cutoff=cut[name],
                **G.simple_class(training, s, s >= cut[name]),
            )
        )
    return rows


def assessment(pin, bootstrap):
    card, arrays = K.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    tables = {}
    if bootstrap:
        folder = K.R.REPORT / 'intervals'
        names = list(dict.fromkeys(k for p in PAIRTEST for k in p))
        tables['uncertainty'] = S.assess(card, arrays, y, names, PAIRTEST, S.B)
        # Share the same fixed workload bootstrap engine with frozen predictors.
        G.PAIRS = PAIRTEST
        tables['fixed_work'] = G.workload_bootstrap(engine, card, arrays, y, d, t)
    else:
        folder = K.R.REPORT / 'public'
        tables['metrics'], tables['pairs'] = grade(engine, card, arrays, y, d, t)
        for row in tables['metrics']:
            if row['method'] in CORE or row['method'] in PRIOR[:5]:
                print(
                    row['method'],
                    int(row['tp']),
                    int(row['predicted']),
                    *[round(row[key], 6) for key in ['precision', 'recall', 'mcc', 'auc', 'ap']],
                    flush=True,
                )
        tables['subgroups'] = strata(card, arrays, y, d, t)
        tables['workload'] = G.threshold_work(engine, card, arrays, y)
        for row in tables['workload']:
            row['role'] = title(row['method'])
        tables['calibration'] = diagnostics(card, arrays)
        G.MAIN = PRIOR + CORE
        tables['conformal'], tables['coverage'] = G.conformal(card, arrays, y)
    folder.mkdir(exist_ok=False)
    files = {}
    for key, rows in tables.items():
        p = folder / (key + '.tsv')
        D.save_rows(p, rows)
        files[p.name] = dict(rows=len(rows), sha256=D.digest(p))
    sources = {
        k: D.digest(K.N.a.HERE / k) for k in ('review_near22.py', 'review_family22.py', 'decision_uncertainty22.py')
    }
    D.save_json(
        folder / 'manifest.json',
        dict(
            task='F5_25_outer_blocks',
            models=900,
            public_application=True,
            development_only=True,
            paired_records=N,
            review_source=D.PINNED['review']['test.csv']['sha256'],
            seal=pin,
            margin_source=D.digest(K.R.ROOT / 'models.npz'),
            inputs=K.N.a.FORMAT,
            code=sources,
            files=files,
        ),
    )
    print('Verified', len(files), D.digest(folder / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    parser.add_argument('--bootstrap', action='store_true')
    args = parser.parse_args()
    with K.R.S.threadpool_limits(1):
        assessment(args.seal, args.bootstrap)
