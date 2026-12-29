"""Rank, budget and probability diagnostics on the single already reviewed development panel."""

from importlib import import_module
from pathlib import Path
import argparse
import numpy as np

import degree_issue22 as L
import reciprocal_review22 as prior

common = prior.common
S, D, c, T, V, N = L.S, L.D, L.c, L.T, L.V, L.N
REL = ('brier', 'log_loss', 'ece10', 'mean_error')


def probabilistic(p, y):
    assert p.shape == (len(y),) and p.min() > 0 and p.max() < 1
    error = p - y
    brier = error * error
    log = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    b = np.minimum(np.floor(10 * p).astype(int), 9)
    signed = (np.arange(10)[None, :] == b[:, None]) * error[:, None]
    per_row = np.column_stack((brier, log, error, signed))
    return b, per_row


def evaluate(weight, rows):
    total = weight @ rows
    n = weight.sum(1)
    return np.column_stack((total[:, 0], total[:, 1], abs(total[:, 3:]).sum(1), total[:, 2])) / n[:, None]


def calibration(card, arr, y, pairs, draws):
    # The historical Komet margin is unbounded. Do not treat it as a probability.
    names = [k for k in card['names'] if k != 'Komet']
    metrics = []
    groups = []
    report = {}
    for source, labels, s in [('validation', D.validation(), slice(0, V)), ('development', y, slice(V, None))]:
        for method in names:
            p = arr['scores'][s, card['names'].index(method)]
            b, design = probabilistic(p, labels)
            if source == 'development':
                report[method] = design
            score = evaluate(np.ones((1, len(p))), design)[0]
            metrics.append(
                dict(
                    method=method,
                    source=source,
                    rows=len(p),
                    reports=int(labels.sum()),
                    mean_score=p.mean(),
                    **dict(zip(REL, score.tolist(), strict=True)),
                )
            )
            for j in range(10):
                use = b == j
                if not np.any(use):
                    continue
                groups.append(
                    dict(
                        method=method,
                        source=source,
                        lower=j / 10,
                        upper=(j + 1) / 10,
                        count=int(use.sum()),
                        reports=int(labels[use].sum()),
                        average=p[use].mean(),
                        frequency=labels[use].mean(),
                        error=p[use].mean() - labels[use].mean(),
                    )
                )
    tables = dict(calibration=metrics, reliability=groups)
    if not draws:
        return tables
    rng = np.random.default_rng(S.SEED)
    _, target, molecule, _ = D.packet()
    base = {k: evaluate(np.ones((1, N)), rows)[0] for k, rows in report.items()}
    samples = {k: [] for k in report}
    assert draws % S.BLOCK == 0
    for _ in range(0, draws, S.BLOCK):
        weight = S.product(molecule[T:], target[T:], rng)[:, V:]
        for k, rows in report.items():
            samples[k].append(evaluate(weight, rows))
    values = {k: np.concatenate(v, axis=0) for k, v in samples.items()}
    output = []
    for left, right in pairs:
        if right not in values or left not in values:
            continue
        delta = values[left] - values[right]
        lo, mid, hi = np.quantile(delta, [0.025, 0.5, 0.975], axis=0)
        for j, metric in enumerate(REL):
            output.append(
                dict(
                    method=left,
                    reference=right,
                    metric=metric,
                    observed=base[left][j],
                    baseline=base[right][j],
                    difference=base[left][j] - base[right][j],
                    low=lo[j],
                    median=mid[j],
                    high=hi[j],
                    draws=draws,
                )
            )
    return dict(calibration_paired=output)


def mechanism(card, arr, y, d, t):
    p = L.L.train.f.packet()
    positions = p['first'][-N:] * 5 + p['second'][-N:]
    roles = c.read(L.ROOT / 'roles.json')['membership']
    exposure = c.read(L.ROOT / 'receipt.json')['cells']
    paired = []
    memberships = []
    for role in roles:
        i, j = role['A'], role['B']
        memberships.append({k: v for k, v in role.items() if k != 'permutations'})
        for proof in exposure[f'{i}_{j}']['reference']:
            paired.append(proof)
    assert len(memberships) == 25 and len(paired) == 400
    scores = arr['scores'][V:]
    old = scores[:, card['names'].index('support')]
    new = scores[:, card['names'].index('reference')]
    control = []
    for role in range(-1, 25):
        keep = positions == role if role >= 0 else np.ones(len(d), bool)
        diff = abs(old[keep] - new[keep])
        control.append(
            dict(
                cell=str(role) if role >= 0 else 'all',
                rows=int(keep.sum()),
                proteins=len(np.unique(t[keep])),
                changed=int(np.sum(diff > 0)),
                maximum=diff.max(),
                mean=diff.mean(),
            )
        )
    return dict(materials=memberships, eligibility=paired, drift=control)


def novel(card, arr, y, d, t):
    drugs, targets, groups, _ = D.packet()
    exact = ~np.isin(drugs[-N:], drugs[:T])
    gc = ~np.isin(groups[-N:], groups[:T])
    unseen = ~np.isin(groups[-N:], groups[:-N])
    models = card['names']
    panels = {
        'same_training_smiles': ~exact,
        'novel_training_smiles': exact,
        'new_connectivity_training': gc,
        'new_connectivity_train_and_validation': unseen,
    }
    assert np.array_equal(t, targets[-N:])
    rows = []
    for group, mask in panels.items():
        for j, method in enumerate(models):
            scores = arr['scores'][V:, j][mask]
            use = arr['flags'][j, V:][mask]
            base = prior.family.simple_class(y[mask], scores, use)
            item = dict(
                method=method, group=group, proteins=len(np.unique(t[mask])), molecules=len(np.unique(d[mask])), **base
            )
            for pos, cost in enumerate(card['budgets']):
                calls = arr['weights'][j, pos][mask]
                size = (int(mask.sum()) * cost + N // 2) // N
                local = S.L.calls(scores, size)
                item['calls_' + str(cost)] = calls.sum()
                item['reports_' + str(cost)] = calls @ y[mask]
                item['local_budget_' + str(cost)] = size
                item['local_reports_' + str(cost)] = local @ y[mask]
            rows.append(item)
    return rows


def run(seal, stage):
    card, arr = L.check(seal)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and y.sum() == 2578 and len(np.unique(d)) == 2882 and len(np.unique(t)) == 436
    dst = L.ROOT / stage
    assert not dst.exists()
    pairs = L.comparisons()
    draws = S.B if stage == 'intervals' else 0
    if stage == 'public':
        tables = common.assessment(card, arr, y, d, t, engine, pairs=pairs)
        tables.update(common.confidence(card, arr, y, D.validation()))
        tables.update(mechanism(card, arr, y, d, t))
        tables['subgroups'] = prior.strata(card, arr, y, d, t)
        tables['novelty'] = novel(card, arr, y, d, t)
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
    tables.update(calibration(card, arr, y, pairs, draws))
    assert all(all(list(v) == list(rows[0]) for v in rows) for rows in tables.values())
    dst.mkdir()
    files = {}
    for name, rows in tables.items():
        path = dst / (name + '.tsv')
        D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=c.digest(path))
    D.save_json(
        dst / 'manifest.json',
        dict(
            source=c.digest(Path(__file__)),
            reader=c.digest(Path(common.__file__)),
            primary=card['primary'],
            files=files,
            draws=draws,
            decision=seal,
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
