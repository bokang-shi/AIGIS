"""Measure how selective receptor assignment transfers to matched decision families."""

from importlib import import_module
from pathlib import Path
import argparse

import numpy as np
import lock_transfer22 as policy
import route_random22 as original

c, D, V, N = policy.c, policy.D, policy.V, policy.N
ARMS, SCHEMES = policy.ARMS, policy.SCHEMES
PAIRS = (
    ('komet_full', 'komet_mean'),
    ('komet_full', 'komet_conservative'),
    ('both_full', 'both_mean'),
    ('both_full', 'komet_full'),
    ('both_mean', 'komet_mean'),
    ('specific_mean', 'komet_mean'),
    ('ranking_mean', 'komet_mean'),
    ('specific_full', 'komet_full'),
    ('ranking_full', 'komet_full'),
    ('ranking_full', 'ranking_mean'),
    ('specific_full', 'specific_mean'),
)


def assessment(card, values, y, d, t, engine):
    X = values['scores'][V:]
    names = card['methods']
    metrics, errors, sizes, flags = engine.get_stats(X, values['cut'], y, d, t)
    assert sizes['protein_macro'][0] == 422 and sizes['drug_macro'][0] == 770
    np.testing.assert_array_equal(flags, values['outcome'].T)
    summary = []
    for j, name in enumerate(names):
        model, choice = name.split('--')
        data = dict(
            model=model,
            choice=choice,
            rows=N,
            reported=int(y.sum()),
            cutoff=values['cut'][j],
            calls=int(flags[:, j].sum()),
            tp=int(flags[:, j] @ y),
            **{k: x[j] for k, x in metrics.items()},
        )
        for i, budget in enumerate(policy.COSTS):
            selection = values['weights'][j, i]
            hit = float(selection @ y)
            data['reports_' + str(budget)] = hit
            data['precision_' + str(budget)] = hit / budget
            data['recall_' + str(budget)] = hit / y.sum()
        summary.append(data)

    def pos(method, choice):
        return names.index(method + '--' + choice)

    effects = []
    comparisons = []
    higher = []
    for kind in SCHEMES:
        for method in ARMS:
            a = pos(method, kind + '_high')
            for against in (kind + '_low', *policy.ANCHORS):
                b = pos(method, against)
                for metric, scores in metrics.items():
                    g = errors[metric]
                    delta = scores[a] - scores[b]
                    half = 1.96 * np.linalg.norm(g[:, a] - g[:, b])
                    group, combos = sizes[metric]
                    row = dict(
                        model=method,
                        selector=kind,
                        reference=against,
                        metric=metric,
                        rows=N,
                        mixed=group,
                        comparisons=combos,
                        high_support=scores[a],
                        baseline=scores[b],
                        difference=delta,
                        low=delta - half,
                        high=delta + half,
                    )
                    (effects if against.endswith('_low') else comparisons).append(row)
        for first, second in PAIRS:
            u, v = [pos(first, kind + '_' + x) for x in ('high', 'low')]
            w, z = [pos(second, kind + '_' + x) for x in ('high', 'low')]
            for metric in ('auc', 'ap', 'protein_macro', 'drug_macro'):
                points, loss = metrics[metric], errors[metric]
                left = points[u] - points[v]
                right = points[w] - points[z]
                delta = left - right
                span = 1.96 * np.linalg.norm(loss[:, u] - loss[:, v] - loss[:, w] + loss[:, z])
                higher.append(
                    dict(
                        selector=kind,
                        left=first,
                        right=second,
                        metric=metric,
                        rows=N,
                        mixed=sizes[metric][0],
                        left_effect=left,
                        right_effect=right,
                        difference=delta,
                        low=delta - span,
                        high=delta + span,
                    )
                )
    return dict(metrics=summary, effects=effects, comparisons=comparisons, interactions=higher)


def shuffle(card, values, y, t, reference, replay=True):
    names = card['methods']
    x = values['scores'][V:]
    positions = [[names.index(k + '--' + arm) for k in ARMS] for arm in ('A', 'B')]
    base = []
    affinity = values['means'][V:]
    signs = values['signs'][V:]
    for receptor in np.unique(t):
        keep = t == receptor
        truth = y[keep]
        if truth.max() == truth.min():
            continue
        assert np.ptp(affinity[keep]) == 0 and np.ptp(signs[keep], axis=0).max() == 0
        score = affinity[keep][0]
        stratum = int(score >= 0.15) + int(score >= 0.45) + 3 * int(keep.sum() > 10)
        one = x[keep]
        a, b = [np.array([original.concordance(one[:, j], truth) for j in js]) for js in positions]
        base.append([stratum, *signs[keep][0], *(a - b)])
    raw = np.array(base)
    assert raw.shape == (422, 1 + len(SCHEMES) + len(ARMS))
    orders = {(r['selector'], r['model']): r['difference'] for r in reference if r['metric'] == 'protein_macro'}
    rng = np.random.default_rng(original.SEED)
    out = []
    for ix, kind in enumerate(SCHEMES):
        mask = raw[:, ix + 1] != 0
        choice = raw[mask, ix + 1].astype('i4')
        scores = raw[mask, -len(ARMS) :]
        measured = scores * choice[:, None]
        n = len(scores)
        assert n > 5
        # Use the original draw sequence for the first three rules, including unconditional controls.
        for method, strata in [('plain', np.zeros(n, 'i4')), ('stratified', raw[mask, 0].astype('i4'))]:
            null, exp, sd, movable = original.shuffled(scores, choice, strata, rng)
            for j, arm in enumerate(ARMS):
                g = measured[:, j]
                delta = g.sum() / len(raw)
                assert abs(delta - orders[(kind, arm)]) < 1e-12
                observed = g.mean()
                count = int((null[:, j] >= observed - 1e-12).sum())
                if replay and arm == 'both_full' and method == 'stratified' and kind in ('gap', 'eight'):
                    assert count == {'gap': 176, 'eight': 7}[kind]
                lo, hi = np.quantile(null[:, j], [0.025, 0.975])
                out.append(
                    dict(
                        selector=kind,
                        model=arm,
                        procedure=method,
                        full_mixed=len(raw),
                        affected=n,
                        chose_A=int((choice > 0).sum()),
                        chose_B=int((choice < 0).sum()),
                        permutable=movable,
                        all_mixed_effect=delta,
                        affected_effect=observed,
                        wins=int((g > 0).sum()),
                        losses=int((g < 0).sum()),
                        ties=int((g == 0).sum()),
                        omit_one_min=(g.sum() - g.max()) / (n - 1),
                        omit_one_max=(g.sum() - g.min()) / (n - 1),
                        omit_five_largest=np.sort(g)[:-5].mean(),
                        expected=exp[j],
                        sd=sd[j],
                        null_low=lo,
                        null_high=hi,
                        draws=len(null),
                        at_least=count,
                        tail=(1 + count) / (1 + len(null)),
                    )
                )
    return out


def run(seal):
    card, values = policy.check(seal)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and int(y.sum()) == 2578 and len(np.unique(t)) == 436 and len(np.unique(d)) == 2882
    target = policy.FOLDER.parent / 'public'
    assert not target.exists()
    result = assessment(card, values, y, d, t, engine)
    result['randomisation'] = shuffle(card, values, y, t, result['effects'])
    target.mkdir(exist_ok=False)
    files = {}
    for label, entries in result.items():
        path = target / (label + '.tsv')
        D.save_rows(path, entries)
        files[path.name] = dict(rows=len(entries), sha256=c.digest(path))
    c.save(
        target / 'manifest.json',
        dict(
            files=files,
            review=D.PINNED['review']['test.csv']['sha256'],
            seal=seal,
            source=c.digest(Path(__file__)),
            assignment=c.digest(c.HERE / 'route_random22.py'),
            primary=card['primary'],
            metric=card['metric'],
            draws=original.DRAWS,
            seed=original.SEED,
            development_only=True,
        ),
    )
    for row in result['effects']:
        if row['metric'] == 'protein_macro' and row['model'] in ('komet_mean', 'komet_full', 'both_full'):
            print(row['selector'], row['model'], *[round(row[k], 6) for k in ('difference', 'low', 'high')])
    print('Checked', len(files), c.digest(target / 'manifest.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seal', required=True)
    with policy.prior.study.train.threadpool_limits(1):
        run(p.parse_args().seal)
