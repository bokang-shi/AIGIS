"""Public development reader. Only use after the score + threshold lock has passed."""

import csv

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from f5_data import BUDGET, PINNED, TE, VA, check, digest, require, save_json, save_rows

ALIGNED = 'ordinary__ligand_aligned_k180'
SUPPORT = 'ordinary__support_log_180'
FRACTION = np.array([BUDGET / TE])
AXES = ('precision', 'recall', 'recovered')


def grouping(x, y, unit, other):
    # One macro weight per group containing at least one case of each class.
    # Conditional risks use the opposite-axis clusters across all mixed groups.
    _, ids = np.unique(unit, return_inverse=True)
    order = np.argsort(ids, kind='stable')
    units = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
    profile = []
    magnitude = []
    derivative = np.zeros_like(x)
    retained = np.zeros(len(y), bool)
    checked = False
    for g in units:
        pos = g[y[g] > 0]
        neg = g[y[g] == 0]
        if not len(pos) * len(neg):
            continue
        retained[g] = True
        diff = x[pos, None, :] - x[None, neg, :]
        hit = (diff > 0).astype('d') + 0.5 * (diff == 0)
        value = hit.mean((0, 1))
        profile.append(value)
        magnitude.append(len(pos) * len(neg))
        derivative[pos] = (hit.mean(1) - value) / len(pos)
        derivative[neg] = (hit.mean(0) - value) / len(neg)
        if not checked and len(pos) > 1 and len(neg) > 1:
            eps = 1.0e-5
            for idx, side in ((pos, 0), (neg, 1)):
                incremental = []
                for scale in (-1.0, 1.0):
                    q = np.ones(len(idx))
                    q[0] += scale * eps
                    incremental.append(np.average(hit.mean(1 - side), weights=q, axis=0))
                numerical = (incremental[1] - incremental[0]) / (2 * eps)
                np.testing.assert_allclose(numerical, derivative[idx[0]], rtol=0, atol=1.0e-9)
            checked = True
    assert checked
    count = len(profile)
    values = np.stack(profile)
    means = values.mean(0)
    principal = (values - means) / count
    weighted = np.average(values, axis=0, weights=magnitude)
    derivative /= count
    _, reverse = np.unique(other[retained], return_inverse=True)
    block = np.zeros((reverse.max() + 1, x.shape[1]))
    np.add.at(block, reverse.ravel(), derivative[retained])
    assert np.max(np.abs(block.sum(0))) < 1.0e-12
    assert np.max(np.abs(principal.sum(0))) < 1.0e-12
    return means, weighted, count, int(sum(magnitude)), principal, block, int(retained.sum())


def influence(y, x):
    # Derivatives wrt individual observation weights, including ties.
    order = np.argsort(-x, axis=0, kind='stable')
    obs = y[order].astype('d')
    n, p = len(y), int(y.sum())
    m = x.shape[1]
    assert 0 < p < n
    result = np.zeros((n, m, 2), 'd')

    def right_wins(left, right):
        a = np.sort(right)
        return 0.5 * (np.searchsorted(a, left, 'left') + np.searchsorted(a, left, 'right')) / len(a)

    for j, a in enumerate(x.T):
        hit = y == 1
        for g, z in ((hit, a), (~hit, -a)):
            win = right_wins(z[g], z[~g])
            result[g, j, 0] = (win - win.mean()) / len(win)
        ix = order[:, j]
        v = a[ix]
        positive = obs[:, j]
        _, g, count = np.unique(-v, return_counts=True, return_inverse=True)
        g = g.ravel()
        mass = np.bincount(g, weights=positive, minlength=len(count))
        total = count.cumsum()
        pr = mass.cumsum() / total
        avg = mass @ pr / p
        rev = lambda v: np.cumsum(v[::-1])[::-1]
        u = (positive * (pr[g] - avg + rev(mass / total)[g]) - rev(pr * mass / total)[g]) / p
        result[ix, j, 1] = u
    assert np.max(np.abs(result.sum(0))) < 2.0e-8
    return result


def classifier_rates(v, y):
    tp = y @ v
    pp = v.sum(0)
    pos = y.sum()
    n = len(y)
    return dict(
        predicted=pp,
        tp=tp,
        fp=pp - tp,
        fn=pos - tp,
        precision=tp / np.maximum(pp, 1.0),
        recall=tp / pos,
        mcc=(tp * n - pp * pos) / np.sqrt((pp * (n - pp) * pos * (n - pos)).clip(1.0)),
        F05=1.25 * tp / (0.25 * pos + pp),
        F1=2 * tp / (pos + pp),
        F2=5 * tp / (4 * pos + pp),
    )


def one_side(unit, partner, x, y):
    mean, weighted, count, total, primary, secondary, n = grouping(x, y, unit, partner)
    return (
        mean,
        np.vstack(
            [
                primary * np.sqrt(len(primary) / (len(primary) - 1)),
                secondary * np.sqrt(len(secondary) / (len(secondary) - 1)),
            ]
        ),
        count,
        total,
    )


def get_stats(x, cut, y, d, t):
    n = len(y)
    total = y.sum()
    metrics = {}
    errors = {}
    size = {}
    flags = (x >= cut[None, :]).astype('d')
    classifier = classifier_rates(flags, y)
    residuals = influence(y, x)
    calls = flags.sum(0)
    a = calls / n
    b = total / n
    tp = (flags * y[:, None]).mean(0)
    denom = np.sqrt(a * (1.0 - a) * b * (1.0 - b))
    assert np.all(denom > 0)
    numerator = flags * y[:, None] - tp - b * (flags - a) - a * (y[:, None] - b)
    shift = 0.5 * (1.0 - 2 * a) / (a * (1.0 - a)) * (flags - a) + 0.5 * (1.0 - 2 * b) / (b * (1.0 - b)) * (
        y[:, None] - b
    )
    residual = (numerator / denom - shift * classifier['mcc']) / n
    measures = {
        'auc': ([roc_auc_score(y, z) for z in x.T], residuals[:, :, 0]),
        'ap': ([average_precision_score(y, z) for z in x.T], residuals[:, :, 1]),
        'precision': (classifier['precision'], flags * (y[:, None] - classifier['precision']) / calls),
        'recall': (classifier['recall'], y[:, None] * (flags - classifier['recall']) / total),
        'mcc': (classifier['mcc'], residual),
    }
    for label, (points, grad) in measures.items():
        groups = []
        for axis in (d, t):
            labels, ids = np.unique(axis, return_inverse=True)
            terms = np.zeros((len(labels), x.shape[1]))
            np.add.at(terms, ids.ravel(), grad)
            groups.append(terms * np.sqrt(len(labels) / (len(labels) - 1)))
        metrics[label] = np.asarray(points)
        errors[label] = np.vstack(groups)
        size[label] = (0, 0)
    for label, unit, other in (('drug_macro', d, t), ('protein_macro', t, d)):
        p, q, m, k = one_side(unit, other, x, y)
        metrics[label] = p
        errors[label] = q
        size[label] = (m, k)
    return metrics, errors, size, flags


def rank(s):
    o = np.argsort(-s, kind='stable')
    end = np.flatnonzero(np.r_[np.diff(s[o]) != 0, True])
    return o, end


def allocation(engine, w, y, fraction):
    idx, last = engine
    weight = w[:, idx]
    count = np.cumsum(weight, axis=1)[:, last]
    positive = np.cumsum(weight * y[idx], axis=1)[:, last]
    size = count[:, -1:] * fraction[None, :]
    first = np.array([np.searchsorted(row, limit) for row, limit in zip(count, size)])
    i = np.arange(len(w))[:, None]
    upper = count[i, first]
    a = positive[i, first]
    initial = np.where(first > 0, count[i, first - 1], 0.0)
    b = np.where(first > 0, positive[i, first - 1], 0.0)
    assert (upper > initial).all() and (positive[:, -1] > 0).all()
    q = b + (a - b) * (size - initial) / (upper - initial)
    precision = q / size
    recall = q / positive[:, -1:]
    return np.stack([precision, recall, precision * fraction[None, :] * len(y)], axis=-1)


def reviewed():
    """Open the single pinned, already-reviewed BioSNAP unseen_protein development file."""
    table = check('review', 'test.csv')
    frame = pd.read_csv(table, usecols=['SMILES', 'Target Sequence', 'Label'], na_filter=False)
    require(len(frame) == TE, 'unexpected reviewed row count')
    with np.load(check('core', 'protein.npz'), allow_pickle=False) as z:
        q = z['drug'][-TE:]
        t = z['t'][-TE:]
        for column, key, indices in (('SMILES', 'sm', q), ('Target Sequence', 'seq', t)):
            values = z[key]
            for i in range(0, TE, 256):
                require(
                    frame[column].iloc[i : i + 256].tolist() == values[indices[i : i + 256]].tolist(),
                    f'{column} order mismatch at block {i}',
                )
        d = z['connect'][q]
    y = frame['Label'].to_numpy(dtype=float)
    require(np.isin(y, [0.0, 1.0]).all() and y.sum() == 2578, 'unexpected reviewed outcomes')
    require(len(np.unique(t)) == 436 and len(np.unique(d)) == 2882, 'unexpected cluster counts')
    return y, d, t


def fixed_calls(s, n):
    """Fractional inclusion only inside the boundary tie block."""
    require(1 <= n <= len(s), 'invalid number of calls')
    cut = np.partition(s, len(s) - n)[len(s) - n]
    strict = s > cut
    tied = s == cut
    result = strict.astype(float) + tied * ((n - strict.sum()) / tied.sum())
    require(abs(result.sum() - n) < 1.0e-8, 'incorrect workload')
    return result


def classifications(names, x, cuts, y, d, t):
    values, errors, sizes, flags = get_stats(x, cuts, y, d, t)
    counts = classifier_rates(flags, y)
    reports = []
    for j, name in enumerate(names):
        row = dict(method=name, cutoff=cuts[j], n=TE, positive=int(y.sum()))
        row.update({k: a[j] for k, a in counts.items()})
        row.update({k: a[j] for k, a in values.items()})
        for group in ('drug', 'protein'):
            row[group + '_mixed'], row[group + '_pairs'] = sizes[group + '_macro']
        reports.append(row)
    comparisons = []
    pairs = [('aligned', key) for key in ('rotated', 'chemical', 'direct', 'distinct')]
    pairs.extend((key, 'chemical') for key in ('direct', 'distinct', 'rotated'))
    for key, anchor in pairs:
        method = 'ordinary__ligand_' + key + '_k180'
        reference = 'ordinary__ligand_' + anchor + '_k180'
        j = names.index(method)
        h = names.index(reference)
        for metric, points in values.items():
            delta = points[j] - points[h]
            half = 1.96 * np.linalg.norm(errors[metric][:, j] - errors[metric][:, h])
            groups, total = sizes[metric]
            comparisons.append(
                dict(
                    method=method,
                    reference=reference,
                    metric=metric,
                    n=TE,
                    mixed_groups=groups,
                    mixed_pairs=total,
                    estimate=points[j],
                    anchor=points[h],
                    delta=delta,
                    lo=delta - half,
                    hi=delta + half,
                    changed_calls=int(np.sum(flags[:, j] != flags[:, h])),
                )
            )
    return reports, comparisons


def matched(names, x, y):
    orders = {name: rank(s) for name, s in zip(names, x.T, strict=True)}
    estimates = {}
    equal = []
    for name, s in zip(names, x.T, strict=True):
        weights = fixed_calls(s, BUDGET)
        stats = allocation(orders[name], np.ones((1, TE)), y, FRACTION)[0, 0]
        precision, recall, tp = stats
        require(abs(float(weights @ y) - tp) < 1.0e-7, 'boundary tie mismatch')
        estimates[name] = stats
        equal.append(
            dict(
                method=name,
                n=TE,
                positive=int(y.sum()),
                calls=BUDGET,
                precision=precision,
                recall=recall,
                reports=tp,
                nonreports=BUDGET - tp,
                fractional=int(((weights > 1.0e-5) & (weights < 0.99999)).sum()),
            )
        )
    return orders, estimates, equal


def resample(orders, estimates, y, d, t):
    # Match the archived block size, cluster ordering and random-number stream.
    rng = np.random.default_rng(172021)

    def sample(axes):
        states, ids = np.unique(axes, return_inverse=True)
        n = len(states)
        samples = rng.integers(n, size=(48, n)) + (n * np.arange(48))[:, None]
        bins = np.bincount(samples.ravel(), minlength=48 * n).reshape(48, n)
        return bins[:, ids.ravel()].astype('d')

    bases = ('Komet', 'AIGIS', 'with_relation', 'with_drug_edges')
    other = ('ordinary__ligand_chemical_k180', 'ordinary__ligand_rotated_k180', ALIGNED)
    lengths = {name: 8192 for name in (*bases, SUPPORT)}
    lengths.update({name: 4096 for name in other})
    boot = {name: [] for name in lengths}
    for i in range(0, 8192, 48):
        w = sample(d) * sample(t)
        for name, count in lengths.items():
            if i < count:
                boot[name].append(allocation(orders[name], w[: count - i], y, FRACTION)[:, 0])
    values = {key: np.concatenate(blocks) for key, blocks in boot.items()}
    comparisons = [(SUPPORT, name) for name in bases] + [(name, 'Komet') for name in other]
    rows = []
    for method, base in comparisons:
        n = lengths[method]
        delta = estimates[method] - estimates[base]
        samples = values[method] - values[base][:n]
        require(samples.shape == (n, 3), 'wrong replicate count')
        summary = np.quantile(samples, [0.025, 0.5, 0.975], axis=0)
        for j, metric in enumerate(AXES):
            lo, median, hi = summary[:, j]
            rows.append(
                dict(
                    method=method,
                    base=base,
                    calls=BUDGET,
                    group='product',
                    metric=metric,
                    draws=n,
                    delta=delta[j],
                    lo=lo,
                    median=median,
                    hi=hi,
                    share_positive=float((samples[:, j] > 0).mean()),
                )
            )
    return rows


def compare(classification, contrasts, equal, paired):
    """Require exact coverage of the selected rows and numerical agreement within rounding."""
    by_file = {}
    for name in PINNED['reference']:
        with check('reference', name).open(encoding='utf8', newline='') as table:
            by_file[name] = list(csv.DictReader(table, delimiter='\t'))
    checked = {}

    def compare_row(path, fields, row, rename=None, **filters):
        selected = [v for v in by_file[path] if all(v[k] == value for k, value in filters.items())]
        require(len(selected) == 1, f'expected one {path} entry for {filters}')
        expected = selected[0]
        for name in fields.split():
            label = (rename or {}).get(name, name)
            difference = abs(float(expected[label]) - float(row[name]))
            require(difference < 1.0e-8, f'{path} {name} mismatch for {filters}')
        checked[path] = checked.get(path, 0) + 1

    work = {'Komet', 'AIGIS', 'with_relation', 'with_drug_edges', SUPPORT}
    for row in classification:
        key = row['method']
        fields = 'cutoff predicted tp fp fn precision recall mcc F05 F1 F2'
        if key in work:
            compare_row('work/classification.tsv', fields, row, method=key, rule='validation_mcc')
        if key not in ('with_drug_edges', 'with_relation'):
            phase = 'prior' if key in ('Komet', 'AIGIS') else ('A' if key == SUPPORT else 'I')
            compare_row(
                'ledger/rules.tsv',
                fields
                + ' n positive ap auc drug_mixed drug_pairs drug_macro protein_mixed protein_pairs protein_macro',
                row,
                {'cutoff': 'threshold'},
                experiment=phase,
                method=key,
                rule='mcc',
            )
    for row in contrasts:
        compare_row(
            'contrasts/paired.tsv',
            'n mixed_groups mixed_pairs estimate anchor delta lo hi changed_calls',
            row,
            experiment='witness',
            method='I.' + row['method'],
            reference='I.' + row['reference'],
            metric=row['metric'],
        )
    fields = 'calls precision recall reports nonreports'
    for row in equal:
        key = row['method']
        if key in work:
            compare_row('work/equal.tsv', fields + ' fractional', row, method=key, budget='count_Komet')
        if key in ('Komet', 'AIGIS', ALIGNED, 'ordinary__ligand_chemical_k180', 'ordinary__ligand_rotated_k180'):
            compare_row(
                'budget_witness/points.tsv',
                fields,
                row,
                {'reports': 'positives', 'nonreports': 'sampled'},
                method=key,
                budget='Komet_count',
            )
    for row in paired:
        fields = 'calls delta lo median hi share_positive'
        if row['method'] == SUPPORT:
            compare_row(
                'work/paired.tsv', fields, row, method=SUPPORT, base=row['base'], metric=row['metric'], group='product'
            )
        else:
            compare_row(
                'budget_witness/changes.tsv',
                fields,
                row,
                method=row['method'],
                anchor=row['base'],
                budget='Komet_count',
                metric=row['metric'],
                grouping='product',
            )
    require(sum(checked.values()) == 72 + len(paired), 'incomplete reference check')
    return checked


def evaluate(folder, scores, thresholds, seal, bootstrap, comparison):
    require(not folder.exists(), 'review directory already exists')
    y, d, t = reviewed()
    names = list(scores)
    x = np.column_stack([scores[name][VA:] for name in names])
    cutoff = np.array([thresholds[name] for name in names])
    classification, contrasts = classifications(names, x, cutoff, y, d, t)
    orders, estimates, equal = matched(names, x, y)
    paired = resample(orders, estimates, y, d, t) if bootstrap else []
    checks = compare(classification, contrasts, equal, paired) if comparison else {}
    outputs = {'classification.tsv': classification, 'contrasts.tsv': contrasts, 'equal.tsv': equal}
    if paired:
        outputs['paired.tsv'] = paired
    folder.mkdir()
    for name, rows in outputs.items():
        save_rows(folder / name, rows)
    record = {
        'seal_sha256': seal,
        'review_sha256': PINNED['review']['test.csv']['sha256'],
        'rows': TE,
        'reported': int(y.sum()),
        'drug_groups': len(np.unique(d)),
        'protein_groups': len(np.unique(t)),
        'aggregate_rows_compared': checks,
        'files': {name: digest(folder / name) for name in outputs},
    }
    save_json(folder / 'receipt.json', record)
    return record
