"""Grade the signed, predeclared F5 matched-omission study on its inspected development panel."""

import argparse
from importlib import import_module

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import locks_family22 as L

data = L.data
T, V, N = data.TR, data.VA, data.TE
ANCHORS = ('Komet', 'AIGIS', 'A_support', 'H_B_cautious', 'D_eligible_cautious')
FOCUS = ('apart_lower', 'apart_mean', 'random_lower', 'random_mean', 'together_lower', 'together_mean')
SENS = ('confirmed', 'all_confirm', 'pooled_lower', 'support_pool', 'support_joint', 'H_pool', 'preserve_only')
MAIN = ANCHORS + FOCUS + SENS
PAIRS = [
    ('apart_lower', 'Komet'),
    ('apart_lower', 'AIGIS'),
    ('apart_lower', 'A_support'),
    ('apart_lower', 'H_B_cautious'),
    ('apart_mean', 'together_mean'),
    ('apart_mean', 'random_mean'),
    ('random_mean', 'together_mean'),
    ('apart_lower', 'together_lower'),
    ('apart_lower', 'random_lower'),
    ('apart_lower', 'apart_mean'),
    ('apart_mean', 'Komet'),
    ('apart_lower', 'D_eligible_cautious'),
    ('confirmed', 'apart_lower'),
    ('confirmed', 'Komet'),
    ('H_pool', 'H_B_cautious'),
    ('H_pool', 'Komet'),
    ('support_pool', 'A_support'),
    ('support_joint', 'A_support'),
]
PAIRSET = [
    ('apart_mean', 'together_mean'),
    ('apart_mean', 'random_mean'),
    ('apart_lower', 'Komet'),
    ('apart_lower', 'H_B_cautious'),
]
SEED = 172021
B = 4096


def choice(name):
    if name == 'Komet':
        return 'historical_competitor'
    if name == 'D_eligible_cautious':
        return 'historical_unequal_opportunity'
    if name in ANCHORS:
        return 'historical'
    if name == L.CHOICE:
        return 'primary_classifier'
    if name in ('apart_mean', 'random_mean', 'together_mean'):
        return 'primary_ranking'
    if name.startswith(('support_', 'H_')):
        return 'different_sources'
    return 'sensitivity'


def add_metrics(fields, measures):
    return [dict(row, **{key: float(value[j]) for key, value in measures.items()}) for j, row in enumerate(fields)]


def signs(names, metrics, errors, sizes, flags, pairs, group='overall'):
    out = []
    for left, right in pairs:
        u, v = names.index(left), names.index(right)
        for item, vals in metrics.items():
            delta = vals[u] - vals[v]
            half = 1.96 * np.linalg.norm(errors[item][:, u] - errors[item][:, v])
            out.append(
                dict(
                    cohort=group,
                    method=left,
                    reference=right,
                    metric=item,
                    rows=len(flags),
                    observed=float(vals[u]),
                    baseline=float(vals[v]),
                    difference=float(delta),
                    low=float(delta - half),
                    high=float(delta + half),
                    mixed_groups=sizes[item][0],
                    mixed_pairs=sizes[item][1],
                    changed_calls=int(np.sum(flags[:, u] != flags[:, v])),
                )
            )
    return out


def grades(engine, record, vectors, labels, d, t):
    methods = record['methods']
    x = vectors['scores'][V:]
    actual = record['policies']['validation_cutoffs']
    cut = np.array([actual[k] for k in methods])
    vals, errors, sizes, flags = engine.get_stats(x, cut, labels, d, t)
    np.testing.assert_array_equal(flags, vectors['decisions'][:, 0])
    base = [
        dict(
            method=m,
            role=choice(m),
            n=N,
            positive=int(labels.sum()),
            cutoff=c,
            drug_mixed=sizes['drug_macro'][0],
            protein_mixed=sizes['protein_macro'][0],
        )
        for m, c in zip(methods, cut)
    ]
    naive = engine.classifier_rates(flags, labels)
    report = add_metrics(base, {**naive, **vals})
    assert report[0]['predicted'] == 1629 and report[0]['tp'] == 1540
    # The archived AIGIS score differs from the historical relation-only component.
    assert report[1]['predicted'] == 2148 and report[1]['tp'] == 1973
    assert report[2]['predicted'] == 2255 and report[2]['tp'] == 2045
    paired = signs(methods, vals, errors, sizes, flags, PAIRS)
    for suffix in ('specific', 'ranking', 'minimum', 'within', 'between'):
        pairs = [(f'apart_{suffix}', f'together_{suffix}'), (f'apart_{suffix}', f'random_{suffix}')]
        paired.extend(signs(methods, vals, errors, sizes, flags, pairs))
    return report, paired


def simple_class(y, s, call):
    n = len(y)
    pos = int(y.sum())
    tp = float(y @ call)
    pp = float(call.sum())
    den = np.sqrt(pp * (n - pp) * pos * (n - pos))
    return dict(
        n=n,
        positive=pos,
        negative=n - pos,
        calls=pp,
        reports=tp,
        unreported=pp - tp,
        precision=tp / pp if pp else '',
        recall=tp / pos if pos else '',
        mcc=(tp * n - pos * pp) / den if den else '',
        auc=roc_auc_score(y, s) if 0 < pos < n else '',
        ap=average_precision_score(y, s) if 0 < pos < n else '',
    )


def threshold_work(engine, record, values, y):
    out = []
    methods = record['methods']
    for j, key in enumerate(record['policies']['policies']):
        selected = values['decisions'][:, j]
        base = [
            dict(
                method=m,
                role=choice(m),
                policy=key,
                rows=N,
                positives=int(y.sum()),
                fractional=int(((call > 1e-9) & (call < 1 - 1e-9)).sum()),
                changed_vs_Komet=float(abs(call - selected[:, 0]).sum()),
            )
            for m, call in zip(methods, selected.T)
        ]
        out.extend(add_metrics(base, engine.classifier_rates(selected, y)))
    return out


def conformal(record, values, y):
    summary = []
    conditional = []
    frequency = values['frequency'][-N:]
    for j, model in enumerate(record['methods']):
        for probe, name in enumerate(record['policies']['conformal']):
            p = values['calibrated_sets'][probe, :, :, j]
            for alpha in record['policies']['levels']:
                keep = p > alpha
                reports = keep[:, 1] & ~keep[:, 0]
                excluded = keep[:, 0] & ~keep[:, 1]
                ambiguous = keep.all(1)
                empty = ~keep.any(1)
                assert (reports | excluded | ambiguous | empty).all()
                for subgroup in ['all', 0, 1, 2, 3]:
                    if subgroup != 'all' and (model not in MAIN or alpha != 0.05):
                        continue
                    take = np.ones(len(y), bool) if subgroup == 'all' else frequency == subgroup
                    pos = take & (y == 1)
                    neg = take & (y == 0)
                    npos = int(pos.sum())
                    nneg = int(neg.sum())
                    count = int((take & reports).sum())
                    hits = int((pos & reports).sum())
                    target = summary if subgroup == 'all' else conditional
                    row = dict(
                        method=model,
                        mode=name,
                        tolerance=alpha,
                        stratum='all' if subgroup == 'all' else L.FREQUENCY[subgroup],
                        n=int(take.sum()),
                        reported=npos,
                        unreported=nneg,
                        singleton_report=count,
                        singleton_nonreport=int((take & excluded).sum()),
                        both=int((take & ambiguous).sum()),
                        neither=int((take & empty).sum()),
                        true_calls=hits,
                        false_calls=count - hits,
                        precision=hits / count if count else '',
                        recall=hits / npos if npos else '',
                        coverage_report=float(keep[pos, 1].mean()) if npos else '',
                        coverage_nonreport=float(keep[neg, 0].mean()) if nneg else '',
                        coverage=float((keep[take, y[take].astype(int)]).mean()),
                    )
                    assert row['n'] == sum(
                        row[k] for k in ('singleton_report', 'singleton_nonreport', 'both', 'neither')
                    )
                    target.append(row)
    return summary, conditional


def derivative_1d(engine, score, flags, y, d, t):
    metrics = {
        'auc': np.array([roc_auc_score(y, s) for s in score.T]),
        'ap': np.array([average_precision_score(y, s) for s in score.T]),
    }
    err = engine.influence(y, score)
    grads = dict(auc=err[:, :, 0], ap=err[:, :, 1])
    calls = flags.sum(0)
    if calls.min() > 0:
        metrics['precision'] = y @ flags / calls
        metrics['recall'] = y @ flags / y.sum()
        grads['precision'] = flags * (y[:, None] - metrics['precision']) / calls
        grads['recall'] = y[:, None] * (flags - metrics['recall']) / y.sum()
    errors = {}
    sizes = {key: (0, 0) for key in grads}
    for key, grad in grads.items():
        assert np.max(abs(grad.sum(0))) < 1e-8
        cross = []
        for axis in [d, t]:
            ids = np.unique(axis, return_inverse=True)[1].ravel()
            m = int(ids.max()) + 1
            grouped = np.zeros((m, grad.shape[1]))
            np.add.at(grouped, ids, grad)
            cross.append(grouped * np.sqrt(m / (m - 1)))
        errors[key] = np.vstack(cross)
    return metrics, errors, sizes


def stratify(engine, record, vectors, y, d, t):
    table = []
    differences = []
    methods = record['methods']
    chosen = [methods.index(m) for m in MAIN]
    for key, labels in [('frequency', L.FREQUENCY), ('affinity', L.AFFINITY)]:
        definition = vectors[key][-N:]
        for j, label in enumerate(labels):
            take = definition == j
            x = vectors['scores'][V:][take][:, chosen]
            flags = vectors['decisions'][:, 0][take][:, chosen]
            obs = y[take]
            for m, s, b in zip(MAIN, x.T, flags.T):
                table.append(
                    dict(
                        axis=key,
                        stratum=label,
                        method=m,
                        role=choice(m),
                        molecules=len(np.unique(d[take])),
                        proteins=len(np.unique(t[take])),
                        **simple_class(obs, s, b),
                    )
                )
            out = derivative_1d(engine, x, flags, obs, d[take], t[take])
            differences.extend(signs(MAIN, *out, flags, PAIRSET, key + '_' + label))
    return table, differences


def learning(engine, record, vectors, y):
    _, _, _, training = data.packet()
    validation = data.validation()
    cut = record['policies']['validation_cutoffs']
    tables = []
    shifts = []
    for k, m in enumerate(record['methods']):
        val = vectors['scores'][:V, k]
        tables.append(
            dict(dataset='validation', method=m, threshold=cut[m], **simple_class(validation, val, val >= cut[m]))
        )
    for j, m in enumerate(vectors['grouped'].tolist()):
        x = vectors['oof'][:, j]
        tables.append(
            dict(dataset='training_omissions', method=m, threshold=cut[m], **simple_class(training, x, x >= cut[m]))
        )
    plan = L.l.get(L.r.ROOT / 'design.json')
    for j, name in enumerate(vectors['separate_keys'].tolist()):
        row = plan['assignments'][name]
        for population, index, truth in [
            ('eligible', slice(None, T), training),
            ('validation', slice(T, T + V), validation),
            ('scored', slice(T + V, None), y),
        ]:
            margin = vectors['separate'][index, j]
            tab = dict(
                population=population,
                scheme=row['kind'],
                repetition=row['repetition'],
                seed=row['seed'],
                n=len(truth),
                positive=int(truth.sum()),
                assignment=row['assignment'],
                **row['removed'][population],
                auc=float(roc_auc_score(truth, margin)),
                ap=float(average_precision_score(truth, margin)),
                mean_score=float(margin.mean()),
            )
            shifts.append(tab)
    return tables, shifts


def workload_bootstrap(engine, record, values, y, d, t, draws=B):
    # Preserve prior RNG stream across anchors. Use one product replicate for every score and prefix.
    rng = np.random.default_rng(SEED)

    def make(axis):
        states, g = np.unique(axis, return_inverse=True)
        m = len(states)

        def sample():
            take = rng.integers(m, size=(48, m)) + m * np.arange(48)[:, None]
            cnt = np.bincount(take.ravel(), minlength=48 * m).reshape(48, m)
            return cnt[:, g.ravel()].astype('d')

        return sample

    molecule = make(d)
    protein = make(t)
    order = [p.removeprefix('fixed_') for p in record['policies']['policies'] if p.startswith('fixed_')]
    quotas = {p: record['policies']['work'][p] for p in order}
    assert sorted(quotas) == sorted(record['policies']['work'])
    fractions = np.array(list(quotas.values())) / N
    roster = list(dict.fromkeys([m for pair in PAIRS for m in pair]))
    orders = {}
    point = {}
    for name in roster:
        col = record['methods'].index(name)
        orders[name] = engine.rank(values['scores'][V:, col])
        point[name] = engine.allocation(orders[name], np.ones((1, N)), y, fractions)[0]
        for k in range(len(quotas)):
            tp = float(values['decisions'][:, k + 1, col] @ y)
            assert abs(point[name][k, 2] - tp) < 1.0e-6
    boot = {name: [] for name in roster}
    for i in range(0, draws, 48):
        w = (molecule() * protein())[: draws - i]
        for name in roster:
            boot[name].append(engine.allocation(orders[name], w, y, fractions))
    arrays = {name: np.concatenate(values, axis=0) for name, values in boot.items()}
    out = []
    for left, right in PAIRS:
        delta = point[left] - point[right]
        samples = arrays[left] - arrays[right]
        assert samples.shape == (draws, len(quotas), 3)
        ci = np.quantile(samples, [0.025, 0.5, 0.975], axis=0)
        for j, (tag, amount) in enumerate(quotas.items()):
            for k, key in enumerate(engine.AXES):
                lo, median, hi = ci[:, j, k]
                out.append(
                    dict(
                        method=left,
                        reference=right,
                        rule=tag,
                        calls=amount,
                        metric=key,
                        draws=draws,
                        observed=point[left][j, k],
                        baseline=point[right][j, k],
                        difference=delta[j, k],
                        low=lo,
                        median=median,
                        high=hi,
                    )
                )
    return out


def grade(pin, bootstrap):
    rules, values = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    print('Correct order and labels', len(y), int(y.sum()), len(np.unique(d)), len(np.unique(t)), flush=True)
    if bootstrap:
        directory = L.r.REPORT / 'intervals'
        outputs = {'workload_pairs': workload_bootstrap(engine, rules, values, y, d, t)}
    else:
        directory = L.r.REPORT / 'public'
        outputs = {}
        outputs['metrics'], outputs['paired'] = grades(engine, rules, values, y, d, t)
        for row in outputs['metrics']:
            if row['method'] in MAIN:
                print(
                    row['method'],
                    f'{row["tp"]:.0f}/{row["predicted"]:.0f}',
                    *[
                        round(row[k], 6)
                        for k in ('precision', 'recall', 'mcc', 'auc', 'ap', 'drug_macro', 'protein_macro')
                    ],
                    flush=True,
                )
        outputs['workload'] = threshold_work(engine, rules, values, y)
        outputs['conformal'], outputs['coverage'] = conformal(rules, values, y)
        outputs['subgroups'], outputs['subgroup_pairs'] = stratify(engine, rules, values, y, d, t)
        outputs['calibration'], outputs['design'] = learning(engine, rules, values, y)
    directory.mkdir(exist_ok=False, parents=True)
    manifest = {}
    for name, rows in outputs.items():
        path = directory / (name + '.tsv')
        data.save_rows(path, rows)
        manifest[path.name] = dict(rows=len(rows), sha256=data.digest(path))
    summary = dict(
        task='F5_matched_neighbour_omissions',
        classification=rules['classifier'],
        source=data.digest(L.a.HERE / 'review_family22.py'),
        labels=data.PINNED['review']['test.csv']['sha256'],
        lock=pin,
        development_only=True,
        margins=data.digest(L.r.ROOT / 'models.npz'),
        pbs_receipt=data.digest(L.r.ROOT / 'receipt.json'),
        new_fits=270,
        outputs=manifest,
    )
    data.save_json(directory / 'manifest.json', summary)
    print('Aggregate tables', len(manifest), data.digest(directory / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    parser.add_argument('--bootstrap', action='store_true')
    options = parser.parse_args()
    with L.l.threadpool_limits(1):
        grade(options.seal, options.bootstrap)
