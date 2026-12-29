"""Compare availability-selected folds of the identical F5 model bank."""

import argparse
from importlib import import_module
import numpy as np
import locks_route22 as H
import review_family22 as G

D = H.D


def contrasts(z, y, d, t, engine):
    names = z['policies'].tolist()
    x = z['values']
    points, errors, sizes = G.derivative_1d(engine, x, np.zeros_like(x), y, d, t)
    for label, axis, other in [('within_molecule', d, t), ('within_protein', t, d)]:
        mean, grad, mixed, n = engine.one_side(axis, other, x, y)
        points[label] = mean
        errors[label] = grad
        sizes[label] = (mixed, n)
    rows = []
    for i, name in enumerate(names):
        kind = name.split('_', 1)[0]
        label = name.split('_', 1)[1]
        rows.append(
            dict(
                family=kind,
                route=label,
                rows=len(y),
                reports=int(y.sum()),
                drug_mixed=sizes['within_molecule'][0],
                protein_mixed=sizes['within_protein'][0],
                **{k: v[i] for k, v in points.items()},
            )
        )
    pairs = []
    for family in H.KINDS:
        for x0, x1 in [
            ('keep', 'omit'),
            ('keep', 'hash'),
            ('keep', 'level2'),
            ('keep', 'level3'),
            ('keep', 'level4'),
            ('keep', 'consensus'),
            ('hash', 'omit'),
            ('keep', 'shuffled_keep'),
            ('shuffled_keep', 'shuffled_omit'),
            ('shuffled_omit', 'omit'),
            ('consensus', 'omit'),
            ('consensus', 'hash'),
        ]:
            pairs.append((family + '_' + x0, family + '_' + x1))
    for route in ('keep', 'omit', 'consensus', 'hash', 'assigned'):
        pairs.extend(
            [
                (f'{k}_{route}', f'{base}_{route}')
                for k, base in [('apart', 'together'), ('apart', 'random'), ('random', 'together')]
            ]
        )
    diff = G.signs(names, points, errors, sizes, np.zeros_like(x), pairs)
    for item in diff:
        del item['changed_calls']
    return rows, diff


def permutations(z, y, t, rows, draws=H.DRAWS):
    # One receptor receives one entire assignment recipe. Every receptor has equal macro weight.
    # Permute the whole three-repetition pair of favourable and adverse choices, retaining dependence.
    unique = z['receptors']
    where = z['index']
    np.testing.assert_array_equal(t, unique[where])
    positive = np.bincount(where, weights=y, minlength=len(unique))
    count = np.bincount(where, minlength=len(unique))
    mixed = np.flatnonzero((positive > 0) & (positive < count))
    groups = z['group'][mixed]
    rng = np.random.default_rng(H.SEED + 1)
    perms = np.stack([H.draw_ids(groups, rng) for _ in range(draws)])
    exp = np.arange(len(mixed))
    results = []
    lookup = {(r['family'], r['route']): r['within_protein'] for r in rows}
    for family, kind in enumerate(H.KINDS):
        choice = z['selection'][family][:, mixed, :]
        bank = z['banks'][family]
        # Reduce 422 assignment donors to at most 5^3 possible routes for this family.
        possible = np.array(np.unravel_index(np.arange(125), (5, 5, 5))).T
        table = np.zeros((len(mixed), 125))
        for i, r in enumerate(mixed):
            idx = np.flatnonzero(where == r)
            pred = np.mean([bank[j, possible[:, j, None], idx[None, :]] for j in range(3)], axis=0)
            p = pred[:, y[idx] == 1]
            n = pred[:, y[idx] == 0]
            delta = p[:, :, None] - n[:, None, :]
            table[i] = ((delta > 0) + 0.5 * (delta == 0)).mean((1, 2))
        select = {name: np.ravel_multi_index(choice[:, :, H.MODES.index(name)], (5, 5, 5)) for name in ('keep', 'omit')}
        score = {}
        for key, code in select.items():
            score[key] = table[exp, code]
            assert abs(score[key].mean() - lookup[kind, key]) < 1e-11
        diff = table[:, select['keep']] - table[:, select['omit']]
        expected = float(np.diag(diff).mean())
        observations = diff[exp[None, :], perms].mean(1)
        lo, median, hi = np.quantile(observations, [0.025, 0.5, 0.975])
        null = np.zeros(len(mixed))
        for i, group in enumerate(groups):
            null[i] = float(diff[i, groups == group].mean())
        results.append(
            dict(
                family=kind,
                draws=draws,
                mixed=len(mixed),
                cells=len(np.unique(groups)),
                keep=float(np.mean(score['keep'])),
                omit=float(np.mean(score['omit'])),
                observed=expected,
                exact_shuffle_mean=float(null.mean()),
                excess=expected - float(null.mean()),
                shuffle_mean=float(observations.mean()),
                low=lo,
                median=median,
                high=hi,
                at_least=int(np.sum(observations >= expected)),
                one_sided=(1 + int(np.sum(observations >= expected))) / (draws + 1),
            )
        )
    return results


def subgroups(z, y, d, t, engine):
    names = z['policies'].tolist()
    pairs = [(k + '_keep', k + '_omit') for k in H.KINDS]
    labels = ('below_015', '015_to_below_045', '045_or_above')
    a = np.digitize(z['affinity'][z['index']], [0.15, 0.45])
    out = []
    for j, key in enumerate(labels):
        take = a == j
        s = z['values'][take]
        metrics, errors, sizes = G.derivative_1d(engine, s, np.zeros_like(s), y[take], d[take], t[take])
        arr = G.signs(names, metrics, errors, sizes, np.zeros_like(s), pairs, group=key)
        for row in arr:
            del row['changed_calls']
            row['receptors'] = len(np.unique(t[take]))
            row['reports'] = int(y[take].sum())
        out.extend(arr)
    return out


def grade(pin):
    z = H.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    rows0, paired = contrasts(z, y, d, t, engine)
    sub = subgroups(z, y, d, t, engine)
    perm = permutations(z, y, t, rows0)
    folder = H.R.REPORT / 'public'
    folder.mkdir(exist_ok=False)
    files = {}
    for name, rows in [('metrics', rows0), ('paired', paired), ('affinity', sub), ('shuffle', perm)]:
        path = folder / (name + '.tsv')
        D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=D.digest(path))
    sources = {k: D.digest(H.A.HERE / k) for k in ('locks_route22.py', 'review_route22.py', 'review_family22.py')}
    D.save_json(
        folder / 'manifest.json',
        dict(
            eligible=436,
            pairs=len(y),
            development=True,
            seal=pin,
            source=sources,
            application=D.PINNED['review']['test.csv']['sha256'],
            files=files,
        ),
    )
    for row in rows0:
        if row['route'] in ('keep', 'omit', 'consensus', 'hash'):
            print(
                row['family'],
                row['route'],
                *[round(row[k], 6) for k in ('auc', 'ap', 'within_molecule', 'within_protein')],
            )
    for p in perm:
        print(p['family'], p['observed'], p['exact_shuffle_mean'], p['one_sided'])
    print('Verified routes', D.digest(folder / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    with H.R.m.s.threadpool_limits(1):
        grade(parser.parse_args().seal)
