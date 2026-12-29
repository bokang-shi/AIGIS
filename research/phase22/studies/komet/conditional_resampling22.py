"""Independent crossed-bootstrap check for prespecified mechanism and selection contrasts."""

import numpy as np

MEASURES = ('auc', 'ap', 'precision', 'recall', 'mcc', 'brier', 'reports_1629')
GROUP = 16
REPLICATES = 4096
SEED = 76301


def grouped(labels, rng, size=GROUP):
    groups, classes = np.unique(labels, return_inverse=True)
    n = len(groups)
    r = rng.integers(n, size=(size, n)) + n * np.arange(size)[:, None]
    return np.bincount(r.ravel(), minlength=size * n).reshape(size, n)[:, classes.ravel()].astype(float)


def take(s):
    order = np.argsort(-s, kind='stable')
    last = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])
    return order, last


def count_at(total, pos, size):
    idx = np.array([np.searchsorted(x, y) for x, y in zip(total, size, strict=True)])
    rows = np.arange(len(total))
    upper = total[rows, idx]
    success = pos[rows, idx]
    lower = np.where(idx > 0, total[rows, idx - 1], 0)
    initial = np.where(idx > 0, pos[rows, idx - 1], 0)
    assert np.all(upper > lower)
    return initial + (success - initial) * ((size - lower) / (upper - lower))


def metrics(packed, y, w, cost=1629):
    prediction, order, flags = packed
    n = len(y)
    idx, last = order
    weight = w[:, idx]
    count = weight.cumsum(1)[:, last]
    cases = (weight * y[idx]).cumsum(1)[:, last]
    total = count[:, -1]
    positive = cases[:, -1]
    sampled = total - positive
    assert positive.min() > 0 and sampled.min() > 0
    adj = np.diff(cases, axis=1, prepend=0)
    auc = np.sum(np.diff(count - cases, axis=1, prepend=0) * (cases - 0.5 * adj), axis=1) / (positive * sampled)
    ap = np.sum(adj * cases / np.maximum(count, 1.0), axis=1) / positive
    predicted = w @ flags
    true = w @ (flags * y)
    assert predicted.min() > 0 and np.all(predicted < total)
    mcc = (true * total - positive * predicted) / np.sqrt(predicted * (total - predicted) * positive * sampled)
    brier = w @ np.square(prediction - y) / total
    hits = count_at(count, cases, total * (cost / n)) * n / total
    return np.column_stack((auc, ap, true / predicted, true / positive, mcc, brier, hits))


def population(scores, flags, y, axes, validated):
    g, t = axes
    rng = np.random.default_rng(SEED)
    bank = {k: (x, take(x), flags[k].astype(float)) for k, x in scores.items()}

    def draw(w):
        return {k: metrics(v, y, w) for k, v in bank.items()}

    original = {k: v[0] for k, v in draw(np.ones((1, len(y)))).items()}
    blocks = {k: [] for k in bank}
    for n in range(0, REPLICATES, GROUP):
        values = draw((grouped(g, rng) * grouped(t, rng))[:, validated:])
        for k, v in values.items():
            blocks[k].append(v)
        if (n + GROUP) % 1024 == 0:
            print('Checked', n + GROUP, flush=True)
    return original, {k: np.concatenate(v) for k, v in blocks.items()}


def table(scores, flags, y, axes, validated, contrasts):
    base, panel = population(scores, flags, y, axes, validated)
    records = []
    for left, right in contrasts:
        change = panel[left] - panel[right]
        lo, med, hi = np.quantile(change, [0.025, 0.50, 0.975], axis=0)
        for i, k in enumerate(MEASURES):
            if k == 'brier' and 'Komet' in (left, right):
                continue
            records.append(
                dict(
                    method=left,
                    reference=right,
                    metric=k,
                    draws=REPLICATES,
                    observed=base[left][i],
                    baseline=base[right][i],
                    difference=base[left][i] - base[right][i],
                    low=lo[i],
                    median=med[i],
                    high=hi[i],
                )
            )
    return records
