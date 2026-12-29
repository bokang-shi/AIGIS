"""Specify and lock matched scores, thresholds and call sets without F5 application outcomes."""

import os
from importlib import import_module

import numpy as np
from scipy.special import expit, logit

import assignment_family22 as a
import learn_family22 as l
import retrieve_family22 as r

f5 = import_module('f5')
data = l.data
TR, VA, TE = data.TR, data.VA, data.TE
OLD = {
    'A': 'b92e767992ed3bd313b6000f621456d8924ce465273b73b6e374f9121ad1f3ab',
    'H': '5f90f511988ed6526fa2c9b81b4fbeb87511baf7ec0b14315229ac6b44c8ecca',
    'D': '215b4a882997e2ff86fd986ae75eabdeca5a86fb9febadacaaf34bcee1b14cc7',
}
TOOLS = ('locks_family22.py', 'retrieve_family22.py', 'family_bindings.py')
CHOICE = 'apart_lower'
NOMINAL = 1629
FREQUENCY = ('0', '1-2', '3-7', '8+')
AFFINITY = ('below_015', '015_to_below_045', '045_or_above')
ALPHA = (0.05, 0.02, 0.10)
FOLDER = r.REPORT / 'locked'


def source():
    return dict(
        local={name: a.digest(a.HERE / name) for name in TOOLS},
        old=data.source_digests(),
        historical=OLD,
        trained=a.digest(r.ROOT / 'receipt.json'),
        bindings=a.digest(a.HERE/'bindings.json'),
    )


def anchors():
    cache = data.binding('cache')
    root = cache / 'portable_check/strict'
    assert data.digest(root / 'seal.json') == OLD['A']
    card = l.get(root / 'seal.json')
    assert card['scores_sha256'] == a.digest(root / 'scores.npz') and card['review_access'] is False
    with np.load(root / 'scores.npz', allow_pickle=False) as z:
        values = {name: z[name] for name in z.files}
    assert {name: a.array_digest(x) for name, x in values.items()} == data.MATERIALS['score_array_sha256']
    assert f5.policy(values) == card['policy']
    old = dict(Komet=values['Komet'], AIGIS=values['AIGIS'], A_support=values['ordinary__support_log_180'])
    for key, label in [('H', 'B_cautious'), ('D', 'eligible_cautious')]:
        path = cache / 'decisions' / key
        assert a.digest(path / 'lock.json') == OLD[key]
        tag = l.get(path / 'lock.json')
        assert (
            not tag['labels_loaded']
            and tag['eligible'] == VA
            and tag['input_hash'] == data.PINNED['core']['protein.npz']['sha256']
        )
        assert tag['scores_hash'] == a.digest(path / 'scores.npz')
        with np.load(path / 'scores.npz', allow_pickle=False) as info:
            methods = info['methods'].tolist()
            scores = info['scores']
            for col in ['Komet', 'AIGIS']:
                np.testing.assert_array_equal(scores[:, methods.index(col)], old[col])
            vector = scores[:, methods.index(label)]
            assert f5.threshold(data.validation(), vector[:VA]) == tag['selectors'][label]['mcc']
            old[key + '_' + label] = vector
    return old


def procedures(z):
    # Shape [assignment x objective x seed x pair]. Target omissions are identical
    # for both objectives and all three model starts inside each assignment.
    assert z.shape[:3] == (3, 2, 3) and np.isfinite(z).all()
    mu = z.mean((0, 2))
    total = z.std((0, 2))
    within = np.sqrt(z.var(axis=2).mean(0))
    between = z.mean(axis=2).std(axis=0)
    np.testing.assert_allclose(total**2, within**2 + between**2, rtol=1e-10, atol=1e-12)
    log = dict(
        mean=mu.mean(0),
        minimum=mu.min(0),
        lower=(mu - total).min(0),
        within=(mu - within).min(0),
        between=(mu - between).min(0),
        specific=mu[0],
        ranking=mu[1],
    )
    return log, dict(total=total, within=within, between=between)


def new_scorebook(bank, previous):
    scores = {}
    variance = {}
    assignments = {}
    for name in a.KINDS:
        raw = np.stack([bank[f'{name}_{j}'] for j in range(3)])
        methods, spread = procedures(raw)
        for key, logits in methods.items():
            scores[f'{name}_{key}'] = logits
        for key, value in spread.items():
            variance[f'{name}_{key}'] = value
        for j in range(3):
            assignments[f'{name}_{j}'] = raw[j].mean((0, 1))
    scores['confirmed'] = np.minimum(np.maximum(scores['apart_lower'], scores['together_lower']), scores['random_mean'])
    scores['pooled_lower'] = np.mean([scores[f'{name}_lower'] for name in a.KINDS], axis=0)
    scores['all_confirm'] = np.min([scores[f'{name}_lower'] for name in a.KINDS], axis=0)
    scores['preserve_only'] = np.minimum(scores['apart_lower'], scores['random_mean'])
    values = {name: expit(x[TR:]) for name, x in scores.items()}
    # Sensitivities only. The A support score uses more reference evidence by construction.
    A = logit(previous['A_support'])
    assert np.isfinite(A).all()
    values['support_pool'] = expit(0.5 * (A + scores['apart_mean'][TR:]))
    values['support_joint'] = expit(np.minimum(A, scores['apart_lower'][TR:]))
    values['H_pool'] = expit(0.5 * (logit(previous['H_B_cautious']) + scores['apart_lower'][TR:]))
    inner = {name: expit(x[:TR]) for name, x in scores.items()}
    assert len(values) == len(inner) + 3 and len(assignments) == 9
    return values, inner, variance, assignments


def axes(d, t):
    # These counts exclude all rows of the exact query protein, including duplicate records.
    key = d.astype('i8') * (int(t.max()) + 1) + t
    known, inverse = np.unique(key[:TR], return_counts=True)
    position = np.searchsorted(known, key).clip(0, len(known) - 1)
    repeated = inverse[position] * (known[position] == key)
    support = np.bincount(d[:TR], minlength=int(d.max()) + 1)[d] - repeated
    assert support.min() >= 0
    b = np.digitize(support, [1, 3, 8])
    a0 = a.kernel()
    present = np.unique(t[:TR])
    direct = np.max(a0[:, present], axis=1)[t]
    coarse = np.digitize(direct, [0.15, 0.45])
    for index in np.random.default_rng(60713).choice(len(d), size=60, replace=False):
        assert support[index] == np.count_nonzero((d[:TR] == d[index]) & (t[:TR] != t[index]))
        assert direct[index] == a0[t[index], present[present != t[index]]].max()
    return dict(exposure=support, frequency=b, nearest=direct, affinity=coarse)


def bound(s, calls):
    # Apply a calibration cutoff and retain a fractional boundary tie when necessary.
    assert np.isfinite(s).all() and 0 <= calls <= len(s)
    if calls == 0:
        return float(np.nextafter(s.max(), np.inf)), 0.0
    point = np.partition(s, len(s) - calls)[len(s) - calls]
    weight = (calls - np.sum(s > point)) / np.sum(s == point)
    assert 0 < weight <= 1
    return float(point), float(weight)


def apply(s, policy):
    cut, tie = policy
    return (s > cut).astype(float) + tie * (s == cut)


def calls(s, n):
    order = bound(s, n)
    out = apply(s, order)
    assert abs(out.sum() - n) < 1e-8
    return out


def conformal(validation, y, q):
    assert set(np.unique(y)) <= {0, 1}
    p0 = np.sort(validation[y == 0])
    p1 = np.sort(validation[y == 1])
    non = (len(p0) + 1 - np.searchsorted(p0, q, side='left')) / (len(p0) + 1)
    rep = (1 + np.searchsorted(p1, q, side='right')) / (len(p1) + 1)
    return np.column_stack([non, rep])


def rate_map(n, source, target):
    return (2 * target * n + source) // (2 * source)


def grade_rules(scores, frequency, validation):
    cutoff = {name: f5.threshold(validation, s[:VA]) for name, s in scores.items()}
    ko = scores['Komet'] >= cutoff['Komet']
    assert int(ko[VA:].sum()) == NOMINAL
    trained = int(ko[:VA].sum())
    work = dict(Komet=NOMINAL, quarter=TE // 4, half=TE // 2, validation=rate_map(trained, VA, TE))
    base = frequency[:VA]
    future = frequency[VA:]
    totals = []
    for j in range(4):
        v = base == j
        app = future == j
        totals.append(
            dict(
                frequency=FREQUENCY[j],
                validation=int(v.sum()),
                validation_reports=int(validation[v].sum()),
                validation_Komet=int(ko[:VA][v].sum()),
                application=int(app.sum()),
                application_Komet=int(ko[VA:][app].sum()),
            )
        )
    methods = []
    probabilities = []
    rules = []
    for name, s in scores.items():
        train = s[:VA]
        app = s[VA:]
        decisions = {'mcc': (app >= cutoff[name]).astype(float)}
        for label, n in work.items():
            decisions['fixed_' + label] = calls(app, n)
        chosen = np.zeros(TE)
        exact = np.zeros(TE)
        per_bin = np.full((TE, 2), np.nan)
        for j, record in enumerate(totals):
            v = base == j
            q = future == j
            fixed = bound(train[v], record['validation_Komet'])
            assert abs(apply(train[v], fixed).sum() - record['validation_Komet']) < 1e-8
            chosen[q] = apply(app[q], fixed)
            exact[q] = calls(app[q], record['application_Komet'])
            per_bin[q] = conformal(train[v], validation[v], app[q])
            rules.append(dict(method=name, frequency=FREQUENCY[j], cutoff=fixed[0], boundary=fixed[1]))
        decisions['validated_by_bin'] = chosen
        decisions['realised_by_bin'] = exact
        probabilities.append(np.stack([conformal(train, validation, app), per_bin]))
        methods.append(np.column_stack(list(decisions.values())))
        if name == 'Komet':
            # Reconstructing a per-bin validation order statistic can move Komet's
            # application cutoff too. Only the exact-work rules match application calls.
            for key in ('realised_by_bin', 'fixed_Komet'):
                np.testing.assert_array_equal(decisions[key], ko[VA:])
    assignments = np.stack(methods, axis=-1)
    p = np.stack(probabilities, axis=-1)
    assert assignments.shape == (TE, len(decisions), len(scores))
    assert np.isfinite(assignments).all() and 0 <= assignments.min() <= assignments.max() <= 1
    assert p.shape == (2, TE, 2, len(scores)) and np.isfinite(p).all() and p.min() > 0 and p.max() <= 1
    return (
        dict(
            validation_cutoffs=cutoff,
            work=work,
            relative_to_Komet=totals,
            policies=list(decisions),
            bins=rules,
            levels=list(ALPHA),
            conformal=['global', 'by_bin'],
            validation_Komet=trained,
        ),
        assignments,
        p,
    )


def lock():
    assert __debug__ and 'F5_REVIEW' not in os.environ
    assert not FOLDER.exists(), 'record is immutable'
    stamp = source()
    r.check_reproducible()
    base = anchors()
    d, t, g, y = data.packet()
    meta = axes(d, t)
    validation = data.validation()
    with np.load(r.ROOT / 'models.npz', allow_pickle=False) as z:
        new, inner, variance, starts = new_scorebook(z, base)
    scores = {**base, **new}
    assert len(scores) == len(base) + len(new) == 33
    rules, assignments, p = grade_rules(scores, meta['frequency'][TR:], validation)
    print('Workloads', rules['work'], 'validation calls', rules['validation_Komet'], flush=True)
    values = dict(
        methods=np.array(list(scores)),
        scores=np.column_stack(list(scores.values())),
        grouped=np.array(list(inner)),
        oof=np.column_stack(list(inner.values())),
        calibrated_sets=p,
        decisions=assignments,
        **meta,
    )
    for name, table in (('variation', variance), ('separate', starts)):
        values[name + '_keys'] = np.array(list(table))
        values[name] = np.stack(list(table.values()), axis=-1)
    assert all(np.isfinite(z).all() for z in values.values() if z.dtype.kind not in ('S', 'U'))
    assert stamp == source()
    FOLDER.mkdir(parents=True, exist_ok=False)
    path = FOLDER / 'choices.npz'
    l.save(path, values)
    record = dict(
        source=stamp,
        reviewed=False,
        design='matched degree histograms',
        clinical_inference=False,
        training=TR,
        validation=VA,
        application=TE,
        development='already_reviewed_F5',
        validation_labels=a.array_digest(validation),
        out=a.digest(path),
        policies=rules,
        classifier=CHOICE,
        comparison=['apart_mean', 'together_mean', 'random_mean'],
        methods=list(scores),
        sensitivity=['D_eligible_cautious', 'support_pool', 'support_joint', 'H_pool'],
        scores={name: a.array_digest(v) for name, v in scores.items()},
        vectors={name: a.array_digest(v) for name, v in values.items()},
    )
    l.save(FOLDER / 'lock.json', record)
    print('Verified 33 methods, 7 budgets, 2 calibration schemes.', a.digest(FOLDER / 'lock.json'))


def restore(pin):
    assert __debug__ and a.digest(FOLDER / 'lock.json') == pin
    card = l.get(FOLDER / 'lock.json')
    assert card['reviewed'] is False and card['source'] == source()
    assert card['validation_labels'] == a.array_digest(data.validation())
    assert card['out'] == a.digest(FOLDER / 'choices.npz')
    with np.load(FOLDER / 'choices.npz', allow_pickle=False) as z:
        values = {name: z[name] for name in z.files}
    assert card['vectors'] == {name: a.array_digest(v) for name, v in values.items()}
    names = values['methods'].tolist()
    assert names == card['methods']
    scores = dict(zip(names, values['scores'].T, strict=True))
    assert card['scores'] == {name: a.array_digest(s) for name, s in scores.items()}
    rules, calls0, p = grade_rules(scores, values['frequency'][TR:], data.validation())
    assert rules == card['policies']
    np.testing.assert_array_equal(calls0, values['decisions'])
    np.testing.assert_array_equal(p, values['calibrated_sets'])
    for key, vector in anchors().items():
        np.testing.assert_array_equal(vector, scores[key])
    return card, values


if __name__ == '__main__':
    with l.threadpool_limits(1):
        lock()
