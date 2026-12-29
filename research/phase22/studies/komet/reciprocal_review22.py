"""Read the exact F5 development assessment after all reciprocal forecasts are closed."""

import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
import reciprocal_issue22 as L
import reciprocal_rates22 as common
import review_family22 as family

S, D, c = L.S, L.D, L.c
V, N = L.V, L.N


def strata(card, array, y, d, t):
    p = L.train.f.packet()
    groups = p['first'][-N:] * 5 + p['second'][-N:]
    with np.load(L.a.old.FOLDER / 'choices.npz', allow_pickle=False) as z:
        item = [
            ('frequency', S.L.FREQUENCY, z['frequency'][-N:]),
            ('affinity', S.L.AFFINITY, z['affinity'][-N:]),
            ('recipient_cell', [f'{i // 5}_{i % 5}' for i in range(25)], groups),
        ]
    rows = []
    for axis, names, bins in item:
        assert all(np.any(bins == j) for j in range(len(names)))
        for j, label in enumerate(names):
            use = bins == j
            for k, name in enumerate(card['names']):
                row = family.simple_class(y[use], array['scores'][V:, k][use], array['flags'][k, V:][use])
                rows.append(
                    dict(
                        method=name,
                        axis=axis,
                        stratum=label,
                        receptors=len(np.unique(t[use])),
                        connectivity=len(np.unique(d[use])),
                        **row,
                    )
                )
    return rows


def observed(card, arrays, y, d, t, engine):
    tables = common.assessment(card, arrays, y, d, t, engine, pairs=L.comparisons())
    tables.update(common.confidence(card, arrays, y, D.validation()))
    tables['subgroups'] = strata(card, arrays, y, d, t)
    records = c.read(L.ROOT / 'receipt.json')['records']
    tables['eligibility'] = [r for i in range(5) for j in range(5) for r in records[f'{i}{j}']['proof']]
    assert len(tables['eligibility']) == 400
    for row in tables['summary']:
        print(
            row['method'],
            row['calls'],
            row['tp'],
            *[
                round(row[k], 6)
                for k in ('precision', 'recall', 'mcc', 'auc', 'ap', 'drug_macro', 'protein_macro', 'reports_1629')
            ],
        )
    return tables


def run(pin, action):
    card, arrays = L.check(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and y.sum() == 2578 and len(np.unique(t)) == 436 and len(np.unique(d)) == 2882
    output = L.ROOT / action
    assert not output.exists()
    if action == 'public':
        tables = observed(card, arrays, y, d, t, engine)
    else:
        tables = common.product(card, arrays, y, engine, pairs=L.comparisons())
    assert all(all(list(v) == list(rows[0]) for v in rows) for rows in tables.values())
    output.mkdir(exist_ok=False)
    files = {}
    for name, rows in tables.items():
        path = output / (name + '.tsv')
        D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=c.digest(path))
    record = dict(
        source=c.digest(Path(__file__)),
        reader=c.digest(c.HERE / 'reciprocal_rates22.py'),
        review=D.PINNED['review']['test.csv']['sha256'],
        decision=pin,
        primary=card['primary'],
        files=files,
        draws=S.B if action == 'intervals' else 0,
        development_only=True,
    )
    D.save_json(output / 'manifest.json', record)
    print('Closed', len(files), c.digest(output / 'manifest.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=['public', 'intervals'])
    cli.add_argument('--seal', required=True)
    args = cli.parse_args()
    with L.a.train.threadpool_limits(1):
        run(args.seal, args.action)
