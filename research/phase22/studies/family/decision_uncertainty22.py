"""Crossed drug/protein product uncertainty for held-protein score and budget policies."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import locks_family22 as L

D = L.data
TR, VA, TE = D.TR, D.VA, D.TE
B = 4096
BLOCK = 32
SEED = 76301
DESIGN = [
    'fixed_MCC',
    'reestimated_MCC',
    'fixed_bin_thresholds',
    'reestimated_bin_thresholds',
    'fixed_bin_fractions',
    'varying_bin_calls',
]
COLUMNS = ['precision', 'recall', 'reports', 'nonreports', 'calls']
KEYS = ['Komet', 'AIGIS', 'A_support', 'H_B_cautious', 'apart_lower', 'apart_mean', 'random_mean', 'together_mean']
PAIRS = [(name, 'Komet') for name in KEYS[1:]] + [('apart_mean', 'together_mean'), ('apart_mean', 'random_mean')]


class Order:
    def __init__(self, s):
        self.s = np.asarray(s)
        self.i = np.argsort(-s, kind='stable')
        self.end = np.flatnonzero(np.r_[np.diff(s[self.i]) != 0, True])
        self.threshold = s[self.i[self.end]]
        assert np.all(np.diff(self.threshold) < 0)

    def cumulative(self, weight):
        return weight[:, self.i].cumsum(1)[:, self.end]

    def cutoff(self, w, y):
        q = self.cumulative(w)
        tp = self.cumulative(w * y[None, :])
        n = q[:, -1:]
        p = tp[:, -1:]
        score = (tp * n - p * q) / np.sqrt(np.maximum(q * (n - q) * p * (n - p), 1.0))
        present = np.diff(q, axis=1, prepend=0.0) > 0
        score = np.where(present, score, -np.inf)
        assert np.isfinite(score.max(1)).all()
        return self.threshold[score.argmax(1)]

    def prefix(self, w, counts):
        # Fractionally include only the current boundary group.
        values = self.cumulative(w)
        assert np.all(counts >= 0) and np.all(counts <= values[:, -1] + 1e-6)
        group = np.array([np.searchsorted(row, k) for row, k in zip(values, counts)])
        ig = np.arange(len(w))
        positive = counts > 0
        before = np.where(group > 0, values[ig, np.maximum(group - 1, 0)], 0.0)
        step = values[ig, group] - before
        assert np.all(step[positive] > 0)
        fraction = (counts - before) / np.maximum(step, 1.0)
        threshold = np.where(positive, self.threshold[group], np.inf)
        assert np.all((fraction >= 0) & (fraction <= 1 + 1e-8))
        return threshold, fraction

    def evaluate(self, policy, calls):
        p, v = policy
        return (calls > p[:, None]) + v[:, None] * (calls == p[:, None])


def draw(axis, rng):
    labels, idx = np.unique(axis, return_inverse=True)
    n = len(labels)
    z = rng.integers(n, size=(BLOCK, n)) + n * np.arange(BLOCK)[:, None]
    return np.bincount(z.ravel(), minlength=n * BLOCK).reshape(BLOCK, n)[:, idx.ravel()].astype(float)


def product(d, t, rng):
    return draw(d, rng) * draw(t, rng)


def stats(w, y, pred):
    n = w.sum(1)
    pos = w @ y
    call = (w * pred).sum(1)
    tp = (w * pred) @ y
    assert n.min() > 0 and pos.min() > 0 and call.min() > 0
    mass = TE / n
    return np.column_stack([tp / call, tp / pos, mass * tp, mass * (call - tp), mass * call])


def construct(values, methods, names):
    frequency = values['frequency'][TR:]
    vi = frequency[:VA]
    ai = frequency[VA:]
    val = values['scores'][:VA]
    app = values['scores'][VA:]
    bank = {}
    for name in names:
        x = methods.index(name)
        train, probe = val[:, x], app[:, x]
        groups = []
        for b in range(4):
            take = np.flatnonzero(vi == b)
            use = np.flatnonzero(ai == b)
            groups.append((take, use, Order(train[take]), Order(probe[use])))
        bank[name] = dict(
            val=Order(train),
            app=probe,
            groups=groups,
            threshold=values['decisions'][:, 0, x],
            conditional=values['decisions'][:, -2, x],
        )
    return bank


def pipeline(bank, w, validation, y):
    wv, wa = w[:, :VA], w[:, VA:]
    cp = bank['Komet']
    common = cp['val'].cutoff(wv, validation)
    base_val = cp['val'].s >= common[:, None]
    base_app = cp['app'] >= common[:, None]
    base = cp['threshold']
    output = {}
    for name, study in bank.items():
        cutoff = study['val'].cutoff(wv, validation)
        decision = study['app'] >= cutoff[:, None]
        calibrated = np.zeros_like(wa)
        conditional = np.zeros_like(wa)
        traced = np.zeros_like(wa)
        for val, probe, left, right in study['groups']:
            vy = wv[:, val]
            ay = wa[:, probe]
            wanted = (vy * base_val[:, val]).sum(1)
            current = left.prefix(vy, wanted)
            calls = left.evaluate(current, right.s)
            assert np.allclose((vy * left.evaluate(current, left.s)).sum(1), wanted, atol=1e-7)
            calibrated[:, probe] = calls
            rate = base[probe].mean()
            capacity = ay.sum(1) * rate
            frozen = right.prefix(ay, capacity)
            conditional[:, probe] = right.evaluate(frozen, right.s)
            quota = (ay * base_app[:, probe]).sum(1)
            tracked = right.prefix(ay, quota)
            traced[:, probe] = right.evaluate(tracked, right.s)
            assert np.allclose((ay * conditional[:, probe]).sum(1), capacity, atol=1.0e-7)
            assert np.allclose((ay * traced[:, probe]).sum(1), quota, atol=1.0e-7)
        choices = [study['threshold'], decision, study['conditional'], calibrated, conditional, traced]
        output[name] = np.stack([stats(wa, y, arm) for arm in choices], axis=1)
        if name == 'Komet':
            np.testing.assert_allclose(output[name][:, 1], output[name][:, -1], atol=1.0e-6, rtol=0.0)
    return output


def assess(record, values, y, names, pairs, draws):
    assert draws >= BLOCK and draws % BLOCK == 0
    bank = construct(values, record['methods'], names)
    _, t, d, _ = D.packet()
    validation = D.validation()
    point = pipeline(bank, np.ones((1, VA + TE)), validation, y)
    for name in names:
        row = point[name][0]
        np.testing.assert_allclose(row[0], row[1], atol=1.0e-8)
        np.testing.assert_allclose(row[2], row[3], atol=1.0e-8)
        np.testing.assert_allclose(row[4], row[5], atol=1.0e-8)
        x = record['methods'].index(name)
        st = stats(np.ones((1, TE)), y, values['decisions'][:, -1, x])
        np.testing.assert_allclose(row[4], st[0], atol=1e-8)
    sample = {k: [] for k in names}
    random = np.random.default_rng(SEED)
    for i in range(0, draws, BLOCK):
        draws0 = product(d[TR:], t[TR:], random)
        results = pipeline(bank, draws0, validation, y)
        for name, z in results.items():
            sample[name].append(z)
        if (i + BLOCK) % 512 == 0:
            print('resampled', i + BLOCK, flush=True)
    values0 = {k: np.concatenate(z, 0) for k, z in sample.items()}
    rows = []
    for left, right in pairs:
        changes = values0[left] - values0[right]
        bounds = np.quantile(changes, [0.025, 0.5, 0.975], axis=0)
        for j, key in enumerate(DESIGN):
            freq = np.mean((changes[:, j, 0] > 0) & (changes[:, j, 1] > 0))
            for z, col in enumerate(COLUMNS):
                a, b = point[left][0, j, z], point[right][0, j, z]
                lo, med, hi = bounds[:, j, z]
                rows.append(
                    dict(
                        method=left,
                        reference=right,
                        policy=key,
                        metric=col,
                        draws=draws,
                        observed=a,
                        baseline=b,
                        difference=a - b,
                        low=lo,
                        median=med,
                        high=hi,
                        fraction_positive=np.mean(changes[:, j, z] > 0),
                        fraction_both=freq,
                    )
                )
    return rows


def interactions(card, values, y):
    """Estimate differences of the two assignment contrasts, keeping shared identities paired."""
    engine = import_module('f5_review')
    out = []
    _, t, d, _ = D.packet()
    for key, labels in [('frequency', L.FREQUENCY), ('affinity', L.AFFINITY)]:
        subgroup = values[key][-TE:]
        cols = [card['methods'].index(x) for x in ('apart_mean', 'together_mean')]
        s = values['scores'][VA:, cols]
        gradients = []
        estimates = []
        for j in range(len(labels)):
            which = subgroup == j
            influence = engine.influence(y[which], s[which])
            grad = np.zeros((TE, 2))
            grad[which] = influence[:, 0] - influence[:, 1]
            gradients.append(grad)
            estimates.append(
                np.array(
                    [
                        h(y[which], s[which, 0]) - h(y[which], s[which, 1])
                        for h in [engine.roc_auc_score, engine.average_precision_score]
                    ]
                )
            )
        for j in range(1, len(labels)):
            delta = estimates[j] - estimates[0]
            diff = gradients[j] - gradients[0]
            assert np.max(np.abs(diff.sum(0))) < 1.0e-9
            blocks = []
            for axis in (d[-TE:], t[-TE:]):
                ids, group = np.unique(axis, return_inverse=True)
                a = np.zeros((len(ids), 2))
                np.add.at(a, group.ravel(), diff)
                blocks.append(a * np.sqrt(len(ids) / (len(ids) - 1)))
            half = 1.96 * np.linalg.norm(np.vstack(blocks), axis=0)
            for c, label in enumerate(('auc', 'ap')):
                out.append(
                    dict(
                        axis=key,
                        metric=label,
                        stratum=labels[j],
                        reference=labels[0],
                        n=int((subgroup == j).sum()),
                        baseline_n=int((subgroup == 0).sum()),
                        effect=estimates[j][c],
                        baseline=estimates[0][c],
                        contrast=delta[c],
                        low=delta[c] - half[c],
                        high=delta[c] + half[c],
                    )
                )
    return out


def run(pin):
    card, z = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    tables = dict(interactions=interactions(card, z, y), policies=assess(card, z, y, KEYS, PAIRS, B))
    folder = L.r.REPORT / 'sensitivity'
    folder.mkdir(exist_ok=False)
    files = {}
    for name, rows in tables.items():
        path = folder / (name + '.tsv')
        D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=D.digest(path))
    D.save_json(
        folder / 'manifest.json',
        dict(
            locked=pin,
            source=D.digest(Path(__file__)),
            files=files,
            seed=SEED,
            repetitions=B,
            modes=DESIGN,
            reviewed=True,
        ),
    )
    print('Verified sensitivity', D.digest(folder / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    with L.l.threadpool_limits(1):
        run(parser.parse_args().seal)
