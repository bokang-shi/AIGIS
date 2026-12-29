"""Grade sealed path models on the development-only receipt used by the prior graph study."""

import argparse
from pathlib import Path
from importlib import import_module
import numpy as np
import path_issue22 as L
import degree_review22 as parent

common = parent.common
S, D, c, T, V, N = L.S, L.D, L.c, L.T, L.V, L.N


def run(pin, stage):
    card, arr = L.check(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and y.sum() == 2578 and len(np.unique(t)) == 436 and len(np.unique(d)) == 2882
    dst = L.ROOT / stage
    assert not dst.exists()
    pairs = L.comparisons()
    draws = S.B if stage == 'intervals' else 0
    if stage == 'public':
        tables = common.assessment(card, arr, y, d, t, engine, pairs=pairs)
        tables.update(common.confidence(card, arr, y, D.validation()))
        tables['subgroups'] = parent.prior.strata(card, arr, y, d, t)
        tables['novelty'] = parent.novel(card, arr, y, d, t)
        roles = c.read(L.ROOT / 'topologies.json')['roles']
        tables['edges'] = [dict(A=r['A'], B=r['B'], **v) for r in roles for v in r['profiles']]
        estimate = {v['method']: v for v in tables['summary']}
        assert abs(estimate['receptor']['protein_macro'] - 0.5) < 1e-12
        for name in ('graph', 'dual'):
            assert card['scores'][name] == c.read(L.previous.ROOT / 'locked/lock.json')['scores'][name]
        for r in tables['summary']:
            print(
                r['method'],
                r['calls'],
                r['tp'],
                *[
                    round(r[k], 6)
                    for k in ('precision', 'recall', 'mcc', 'auc', 'ap', 'drug_macro', 'protein_macro', 'reports_1629')
                ],
            )
    else:
        tables = common.product(card, arr, y, engine, pairs=pairs)
    tables.update(parent.calibration(card, arr, y, pairs, draws))
    assert all(all(list(v) == list(rows[0]) for v in rows) for rows in tables.values())
    dst.mkdir()
    files = {}
    for name, rows in tables.items():
        file = dst / (name + '.tsv')
        D.save_rows(file, rows)
        files[file.name] = dict(rows=len(rows), sha256=c.digest(file))
    D.save_json(
        dst / 'manifest.json',
        dict(
            source=c.digest(Path(__file__)),
            reader=c.digest(Path(common.__file__)),
            primary=card['primary'],
            files=files,
            draws=draws,
            decision=pin,
            review=D.PINNED['review']['test.csv']['sha256'],
            development_only=True,
        ),
    )
    print('Verified', len(files), 'tables', c.digest(dst / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('public', 'intervals'))
    p.add_argument('--seal', required=True)
    args = p.parse_args()
    with L.L.a.train.threadpool_limits(1):
        run(args.seal, args.action)
