"""Outcome-blind receiver evidence and validation-only policy selection."""

import os
import numpy as np
from threadpoolctl import threadpool_limits
import evidence_pair22 as e

F = e.foundation
cfg, D = F.cfg, F.D
old = F.old
TR, V, N = D.TR, D.VA, D.TE
FOLDER = e.LOCATION / 'locked'
PRIOR = F.PRIOR
SEED = e.SEED
WITNESS = 'geometric_lo_sqrt'
CUTOFF = F.old.L.f5.threshold
TOLERANCE = 0.025
LOWER = 1.6448536269514722


def code():
    return dict(
        module=cfg.sha(cfg.HERE / 'locks_pair22.py'),
        evidence=e.source(),
        receipt=cfg.sha(e.LOCATION / 'evidence.json'),
        old=old.code(),
        previous=F.first.REFERENCE,
        selectors='validation_five_fold_lower_precision',
    )


def methods(base, source):
    values = {'raw': base}
    features = e.signal(source)
    for k, s in features.items():
        for scale, a in (('lo', 0.075), ('hi', 0.225)):
            penalty = features['sampled'] ** 2 if k == 'conflict' else 0
            q = np.maximum(s, 1.0e-12) ** 2
            weight = q / (q + a * a + penalty)
            name = k + '_' + scale + '_'
            if k == 'sampled':
                values[name + 'score'] = base * weight
            else:
                values[name + 'score'] = base * weight
                values[name + 'sqrt'] = base * np.sqrt(weight)
                values[name + 'odds'] = base * weight / (1 - base + base * weight)
    assert len(values) == 33 and all(np.all((v >= 0) & (v <= 1)) for v in values.values())
    return values


def holdout(y, x, fold):
    calls = np.zeros(len(y), bool)
    limits = []
    for i in range(5):
        query = fold == i
        cutoff = CUTOFF(y[~query], x[~query])
        limits.append(cutoff)
        calls[query] = x[query] >= cutoff
    return calls, limits


def policy_summary(y, flag, d, t):
    n = len(y)
    hit = float(y @ flag)
    calls = int(flag.sum())
    total = int(y.sum())
    assert 0 < calls < n and 0 < total < n
    precision = hit / calls
    recall = hit / total
    mcc = (hit * n - calls * total) / np.sqrt(float(calls * (n - calls) * total * (n - total)))
    contribution = flag * (y - precision) / calls
    assert abs(contribution.sum()) < 1.0e-8
    variance = 0.0
    for axis in (d, t):
        key = np.unique(axis, return_inverse=True)[1].ravel()
        u = np.bincount(key, weights=contribution)
        variance += float(u @ u) * len(u) / (len(u) - 1)
    return dict(
        n=n,
        called=calls,
        hits=int(hit),
        precision=precision,
        recall=recall,
        mcc=float(mcc),
        bound=float(precision - LOWER * np.sqrt(variance)),
    )


def choose(table):
    raw = table[0]
    assert raw['method'] == 'raw' and not raw['negative_control']
    options = []
    for row in table:
        qualify = row['recall'] >= max(0.65, raw['recall'] - TOLERANCE) and row['mcc'] >= raw['mcc'] - TOLERANCE
        row['eligible'] = bool(qualify and not row['negative_control'])
        if row['eligible']:
            options.append(row)
    winner = max(options, key=lambda r: (r['bound'], r['recall'], r['mcc'])) if options else raw
    for row in table:
        row['selected'] = row['method'] == winner['method']
    return winner['method']


def fit(vectors, y, fold, d, t):
    assert len(y) == len(fold) == len(d) == len(t) == V
    assert all(len(v) == V for v in vectors.values())
    for who in np.unique(t):
        assert len(np.unique(fold[t == who])) == 1
    rows = []
    for key, v in vectors.items():
        calls, limits = holdout(y, v, fold)
        rows.append(
            dict(
                method=key,
                negative_control=key.startswith('sampled_'),
                **policy_summary(y, calls, d, t),
                **{'cut' + str(i): float(x) for i, x in enumerate(limits)},
            )
        )
    selected = choose(rows)
    return selected, rows


def initial():
    before, past = old.restore(F.first.REFERENCE)
    scores = {m: past['scores'][:, before['methods'].index(m)] for m in PRIOR}
    where = D.binding('cache') / 'decisions/H'
    assert cfg.sha(where / 'lock.json') == old.L.OLD['H']
    history = cfg.load(where / 'lock.json')
    assert not history['labels_loaded'] and cfg.sha(where / 'scores.npz') == history['scores_hash']
    with np.load(where / 'scores.npz', allow_pickle=False) as z:
        scores['H_A_cautious'] = z['scores'][:, z['methods'].tolist().index('A_cautious')]
        np.testing.assert_array_equal(scores['H_B_cautious'], z['scores'][:, z['methods'].tolist().index('B_cautious')])
    return scores, past


def build():
    scores, past = initial()
    studies = e.inputs()
    root = list(scores)
    y = D.validation()
    _, t, d, _ = D.packet()
    records = []
    winners = {}
    for name in e.DIRECTIONS:
        policies = methods(scores['H_' + name + '_cautious'], studies[name])
        candidate, rows = fit(
            {k: v[:V] for k, v in policies.items()}, y, studies['validation'], d[TR : TR + V], t[TR : TR + V]
        )
        winners[name] = name + '_' + candidate if candidate != 'raw' else 'H_' + name + '_cautious'
        records.extend(dict(source=name, **r) for r in rows)
        scores.update({name + '_' + k: v for k, v in policies.items() if k != 'raw'})
    policy, calls, sets = old.L.grade_rules(scores, past['frequency'][TR:], y)
    keep = {k: past[k] for k in ('exposure', 'frequency', 'nearest', 'affinity')}
    arrays = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array([], dtype='U1'),
        oof=np.empty((TR, 0)),
        decisions=calls,
        calibrated_sets=sets,
        **keep,
    )
    assert len(scores) == 78 and len(records) == 66
    for k in PRIOR:
        np.testing.assert_array_equal(
            calls[:, :, root.index(k)], past['decisions'][:, :, past['methods'].tolist().index(k)]
        )
    return dict(
        source=code(),
        reviewed=False,
        training=TR,
        validation=V,
        application=N,
        development='previously_reviewed_F5',
        rule=SEED,
        validation_labels=cfg.sig(y),
        methods=list(scores),
        policies=policy,
        selection=records,
        winners=winners,
        fixed='B_' + WITNESS,
        vectors={k: cfg.sig(v) for k, v in arrays.items()},
        scores={k: cfg.sig(v) for k, v in scores.items()},
    ), arrays


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ and not FOLDER.exists()
    card, arrays = build()
    FOLDER.mkdir(parents=True, exist_ok=False)
    cfg.save(FOLDER / 'choices.npz', arrays)
    cfg.save(FOLDER / 'lock.json', dict(card, out=cfg.sha(FOLDER / 'choices.npz')))
    print('Sealed', len(card['methods']), cfg.sha(FOLDER / 'lock.json'))
    for r in card['selection']:
        if r['selected'] or r['method'] in ('raw', WITNESS):
            print(
                r['source'],
                r['method'],
                r['selected'],
                *[round(r[k], 5) for k in ('precision', 'recall', 'mcc', 'bound')],
            )


def restore(pin):
    assert __debug__ and cfg.sha(FOLDER / 'lock.json') == pin
    card = cfg.load(FOLDER / 'lock.json')
    assert card['out'] == cfg.sha(FOLDER / 'choices.npz')
    expected, exact = build()
    assert card == dict(expected, out=card['out'])
    with np.load(FOLDER / 'choices.npz', allow_pickle=False) as z:
        assert set(z.files) == set(exact)
        for k, v in exact.items():
            np.testing.assert_array_equal(v, z[k])
    return card, exact


if __name__ == '__main__':
    with threadpool_limits(1):
        lock()
