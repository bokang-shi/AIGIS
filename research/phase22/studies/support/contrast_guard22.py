"""Post-inspection uncertainty and sensitivity for the score-only correction that crossed the historical point."""

import argparse
from pathlib import Path
from importlib import import_module
import numpy as np
import review_guard22 as R

L, G, S, D = R.L, R.G, R.S, R.D
V, N = L.V, L.N
METHODS = [
    'B_scores_full',
    'B_scores_half',
    'A_scores_full',
    'A_scores_half',
    'H_B_cautious',
    'H_A_cautious',
    'B_paired_veto',
]
PAIRS = [(k, 'Komet') for k in METHODS] + [
    ('B_scores_full', 'B_scores_half'),
    ('B_scores_full', 'H_B_cautious'),
    ('B_scores_full', 'B_paired_veto'),
    ('A_scores_full', 'H_A_cautious'),
]


def deletion(card, values, y, labels):
    v = D.validation()
    t = values['scores']
    methods = card['methods']
    results = []
    for kind, z in labels.items():
        assert len(z) == V + N
        vi, ai = z[:V], z[V:]
        hold = np.unique(ai)
        earlier = np.unique(vi)
        strategies = [('assessment', hold), ('validation', earlier), ('both', np.union1d(earlier, hold))]
        for scope, keys in strategies:
            outcome = {}
            for k in ['Komet', *METHODS]:
                j = methods.index(k)
                x = t[:, j]
                u = S.Order(x[:V])
                before = values['decisions'][:, 0, j]
                origin = u.cutoff(np.ones((1, V)), v)[0]
                np.testing.assert_array_equal(before, x[V:] >= origin)
                pieces = []
                for i in range(0, len(keys), 48):
                    group = keys[i : i + 48, None]
                    if scope == 'assessment':
                        cut = np.full(len(group), origin)
                    else:
                        usable = (vi != group).astype('d')
                        cut = u.cutoff(usable, v)
                    ok = (ai != group) if scope != 'validation' else np.ones((len(group), len(ai)), bool)
                    scored = ok & (x[V:] >= cut[:, None])
                    positive = ok @ y
                    calls = scored.sum(1)
                    hits = scored @ y
                    assert positive.min() > 0 and calls.min() > 0
                    pieces.append(
                        np.column_stack([hits / calls, hits / positive, hits, calls - hits, calls, cut != origin])
                    )
                outcome[k] = np.vstack(pieces)
            for left, right in PAIRS:
                change = outcome[left] - outcome[right]
                win = (change[:, 0] > 0) & (change[:, 1] > 0)
                for j, name in enumerate(('precision', 'recall', 'reports', 'nonreports', 'calls')):
                    a = change[:, j]
                    results.append(
                        dict(
                            method=left,
                            reference=right,
                            group=kind,
                            deletion=scope,
                            metric=name,
                            groups=len(keys),
                            up=int((a > 0).sum()),
                            flat=int((a == 0).sum()),
                            lower=int((a < 0).sum()),
                            both_win=int(win.sum()),
                            min=float(a.min()),
                            median=float(np.median(a)),
                            max=float(a.max()),
                            left_change=int(outcome[left][:, -1].sum()),
                            right_change=int(outcome[right][:, -1].sum()),
                        )
                    )
    return results


def run(pin):
    card, values = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    _, p, g, _ = D.packet()
    target = L.train.ROOT / 'extra'
    assert not target.exists()
    G.PAIRS = PAIRS
    tables = {}
    tables['study_uncertainty'] = S.assess(card, values, y, ['Komet', *METHODS], PAIRS, S.B)
    tables['study_workload'] = G.workload_bootstrap(engine, card, values, y, d, t, S.B)
    tables['study_coverage'] = R.shared.match_tables(card, values, y, d, t, PAIRS)
    tables['group_deletion'] = deletion(card, values, y, {'protein': p[L.TR :], 'connectivity': g[L.TR :]})
    target.mkdir(exist_ok=False)
    files = {}
    for k, rows in tables.items():
        path = target / (k + '.tsv')
        D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=D.digest(path))
    D.save_json(
        target / 'manifest.json',
        dict(
            seal=pin,
            files=files,
            source=D.digest(Path(__file__)),
            development_only=True,
            inspection='posthoc full correction, A and B under same six-bank controls',
            draws=S.B,
            threshold_seed=S.SEED,
            work_seed=G.SEED,
            report_seed=R.shared.SEED,
        ),
    )
    for r in tables['study_uncertainty']:
        if (
            r['method'] == 'B_scores_full'
            and r['reference'] == 'Komet'
            and r['policy'] in ('fixed_MCC', 'reestimated_MCC')
            and r['metric'] in ('precision', 'recall')
        ):
            print(r['policy'], r['metric'], *[round(r[k], 6) for k in ['difference', 'low', 'high', 'fraction_both']])
    for r in tables['group_deletion']:
        if r['method'] == 'B_scores_full' and r['reference'] == 'Komet' and r['metric'] == 'precision':
            print(r['group'], r['deletion'], r['both_win'], r['groups'], round(r['min'], 6), round(r['max'], 6))
    print('Verified', len(files), D.digest(target / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with L.threadpool_limits(1):
        run(p.parse_args().seal)
