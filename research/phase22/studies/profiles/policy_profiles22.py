"""Cross-fitted policy generation and locking. No reader for the reviewed 100 outcomes."""

import gc

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import domain_profiles22 as d
import fit_profiles22 as fit
from domain_profiles22 import old

DECISION = d.OUTPUT / 'decision'
PRIORITY = 'complete_open'
SUPPLIED = ('phase17', 'phase20', d.HISTORICAL)
MEASURES = ('hit1', 'hit10', 'map', 'mrr', 'recall', 'precision', 'tp')
SOURCE = ('policy_profiles22.py', 'fit_profiles22.py', 'slate_profiles22.py')


def align(a, ids):
    positions = a.ids[:, :, None] == ids[:, None, :]
    assert (positions.sum(2) <= 1).all()
    return positions.any(2), positions.argmax(2)


def integrate(a, case):
    entries = case['slate']
    scores = case['scores']
    assert scores.shape == entries.shape and np.isfinite(scores).all()
    protected = np.take_along_axis(a.rare, a.order, axis=1)
    raw = np.take_along_axis(a.ids, a.order, axis=1)
    overlap = raw[:, :, None] == entries[:, None, :]
    present = overlap.any(2)
    assert (overlap.sum(2) <= 1).all()
    pos = overlap.argmax(2)
    base_score = np.take_along_axis(scores, pos, axis=1)
    fresh = ~overlap.any(1)
    challenge = np.where(fresh, scores, -np.inf)
    assert fresh.any(1).all()
    winner = challenge.argmax(1)
    alternatives = np.where(present & ~protected & (np.arange(10)[None, :] >= 3), base_score, np.inf)
    floor = alternatives.argmin(1)
    swap = challenge.max(1) > alternatives.min(1)
    new = raw.copy()
    keep = np.flatnonzero(swap)
    new[keep, floor[keep]] = entries[keep, winner[keep]]
    assert np.array_equal(new[:, :3], raw[:, :3])
    assert not np.any(new[protected] != raw[protected]) and not np.any(new[~present] != raw[~present])
    assert np.all((new != raw).sum(1) == swap)
    rank = np.argsort(-scores, axis=1, kind='stable')[:, :10]
    return dict(open=np.take_along_axis(entries, rank, axis=1), fixed=d.reorder(raw, base_score, present), tail=new)


def metrics(truth, total, predictions):
    matched = d.targets(truth, predictions).astype(float)
    hits = matched.sum(1)
    first = (hits > 0) / (1.0 + np.argmax(matched, axis=1))
    return dict(
        hit1=matched[:, 0],
        hit10=(hits > 0).astype(float),
        mrr=first,
        tp=hits,
        recall=hits / total,
        precision=hits / 10,
        map=(matched * matched.cumsum(1) / np.arange(1, 11)).sum(1) / total,
    )


def interval(group, delta):
    levels, i = np.unique(group, return_inverse=True)
    contribution = np.bincount(i.ravel(), delta - delta.mean())
    half = 1.96 * np.linalg.norm(contribution) / len(group) * np.sqrt(len(levels) / (len(levels) - 1))
    return delta.mean() - half, delta.mean() + half


def policies(a, integrated):
    result = d.historical(a)
    regimes = {}
    for key in d.KINDS:
        network = d.forecast(a.stage, key)
        regimes[key] = network.probability
        for decision, x in d.direct_policies(a, network).items():
            result[key + '_' + decision] = x
    for key, case in integrated.items():
        for decision, x in integrate(a, case).items():
            result[key + '_' + decision] = x
    assert len(result) == 40 and d.PRIMARY in result and PRIORITY in result
    for value in result.values():
        d.check_order(a, value)
    return result, regimes


def cohort(a, choices, regimes, similarity, truth):
    subset = {
        'all': np.arange(a.n),
        'one': np.flatnonzero(a.total == 1),
        'two_to_four': np.flatnonzero((a.total > 1) & (a.total < 5)),
        'five_plus': np.flatnonzero(a.total >= 5),
        'under_0.70': np.flatnonzero(similarity < 0.70),
        'at_least_0.70': np.flatnonzero(similarity >= 0.70),
    }
    subset.update({'fold' + str(j): np.flatnonzero(a.fold == j) for j in range(4)})
    details = {}
    records = []
    controls = d.historical(a)
    anchor = metrics(truth, a.total, choices['phase17'])
    assert (int(anchor['hit1'].sum()), int(anchor['tp'].sum())) == (11335, 22555)
    assert np.array_equal(choices['phase17'], controls['phase17'])
    for name, y in choices.items():
        result = metrics(truth, a.total, y)
        for group, ids in subset.items():
            measure = dict(
                group=group,
                method=name,
                n=len(ids),
                groups=len(np.unique(a.groups[ids])),
                known=int(a.total[ids].sum()),
                first=int(result['hit1'][ids].sum()),
                records=int(result['tp'][ids].sum()),
                new_leaders=int((y[ids, 0] != choices['phase17'][ids, 0]).sum()),
            )
            for label in MEASURES:
                delta = result[label][ids] - anchor[label][ids]
                measure[label] = result[label][ids].mean()
                measure['change_' + label] = delta.mean()
                if label in ('hit1', 'map', 'tp'):
                    low, high = interval(a.groups[ids], delta)
                    measure[label + '_lo'] = low
                    measure[label + '_hi'] = high
            details[group, name] = measure
            records.append(measure)
    shortlist = []
    for key in choices:
        ordinary = details['all', key]
        broad = details['five_plus', key]
        valid = ordinary['change_hit1'] >= 0 and broad['change_hit1'] >= 0 and ordinary['change_map'] >= -0.0005
        shortlist.append(
            dict(
                method=key,
                eligible=bool(valid),
                merit=0.5 * (ordinary['change_hit1'] + broad['change_hit1']),
                hit1=ordinary['hit1'],
                broad_hit1=broad['hit1'],
                map=ordinary['map'],
                records=ordinary['records'],
                first_gain=ordinary['first'] - details['all', 'phase17']['first'],
                broad_gain=broad['first'] - details['five_plus', 'phase17']['first'],
                nonlosing_roles=sum(details['fold' + str(j), key]['change_hit1'] >= 0 for j in range(4)),
            )
        )
    shortlist.sort(key=lambda x: (not x['eligible'], -x['merit'], -x['map'], x['method']))
    assert shortlist[0]['eligible']
    prevalence = []
    actual = (a.total >= 2).astype(int) + (a.total >= 5).astype(int)
    for kind, heads in regimes.items():
        for key, ids in subset.items():
            if key in ('one', 'two_to_four', 'five_plus'):
                continue
            for pos in range(3):
                expected = (actual[ids] == pos).astype(float)
                observed = heads[ids, pos]
                prevalence.append(
                    dict(
                        method=kind,
                        group=key,
                        class_id=pos,
                        n=len(ids),
                        members=int(expected.sum()),
                        auc=roc_auc_score(expected, observed),
                        ap=average_precision_score(expected, observed),
                        mean_prediction=observed.mean(),
                        brier=np.mean((observed - expected) ** 2),
                    )
                )
    return records, shortlist, prevalence


def availability(a, extended):
    original = d.historical(a)['phase17']
    masked = d.forecast(a.stage, 'masked')
    rows = []
    for policy, mask in [
        ('trained_heads', masked.supported),
        ('historical_first24', np.broadcast_to(np.arange(64) < 24, a.ids.shape)),
        ('augmented', align(a, extended['slate'])[0]),
    ]:
        offered = np.take_along_axis(mask, a.order, axis=1)
        rows.append(
            dict(
                stage=a.stage,
                scope=policy,
                queries=a.n,
                total=int(original.size),
                scored=int(offered.sum()),
                leaders=int(offered[:, 0].sum()),
                complete=int(offered.all(1).sum()),
                candidates=int(mask.sum()),
                possible=int(mask.size),
            )
        )
    return rows


def load_models():
    fit_scores = {}
    app_scores = {}
    pins = {}
    for name in fit.METHODS:
        train, apply, keys = fit.readout(name)
        fit_scores[name] = train
        app_scores[name] = apply
        assert not set(keys) & set(pins)
        pins.update(keys)
        gc.collect()
    assert len(pins) == 120
    for modes in (fit_scores, app_scores):
        for field in ('labels', 'slate', 'proximity', 'unseen'):
            for name in ('structural', 'profile'):
                np.testing.assert_array_equal(modes[name][field], modes['complete'][field])
        np.testing.assert_array_equal(modes['first']['slate'], modes['complete']['slate'][:, :24])
    return fit_scores, app_scores, pins


def candidate_sets(panel, expanded):
    actual = d.forecast(panel.stage, 'masked')
    items = expanded['slate']
    assert np.array_equal(items[:, :24], panel.ids[:, :24])
    links = np.any(items[:, 24:, None] == panel.ids[:, None, :], axis=2)
    assert np.array_equal(~links, expanded['unseen'])
    return dict(
        chemistry64=panel.ids,
        chemistry24=panel.ids[:, :24],
        independent32=actual.extra,
        hybrid32=items,
        proposals=items[:, 24:],
    )


def ceilings(a, truth, panel_sets):
    rows = []
    original = d.targets(truth, panel_sets['chemistry64']).sum(1)
    for key, ids in panel_sets.items():
        found = d.targets(truth, ids)
        outside = ~np.any(ids[:, :, None] == a.ids[:, None, :], axis=2)
        added = (found * outside).sum(1)
        for label, mask in [('all', np.ones(a.n, bool)), ('five_plus', a.total >= 5)]:
            known = found.sum(1)
            rows.append(
                dict(
                    scope=label,
                    method=key,
                    n=int(mask.sum()),
                    truth=int(a.total[mask].sum()),
                    slots=int(ids[mask].size),
                    reported=int(known[mask].sum()),
                    reachable=int((known[mask] > 0).sum()),
                    ten_limit=int(np.minimum(known[mask], 10).sum()),
                    new_offers=int(outside[mask].sum()),
                    new_records=int(added[mask].sum()),
                    union_eligible=int((original[mask] + added[mask]).sum()),
                    union_reachable=int(((original + added)[mask] > 0).sum()),
                    union_ten_limit=int(np.minimum((original + added)[mask], 10).sum()),
                )
            )
    return rows


def lock():
    assert not (DECISION / 'lock.json').exists()
    DECISION.mkdir(exist_ok=True, parents=True)
    remote = d.check_remote()
    train, probe, pins = load_models()
    a = d.panel(d.FIT)
    truth = d.reference_truth(a)
    rankings, regimes = policies(a, train)
    options = candidate_sets(a, train['complete'])
    intervals, selection, rate = cohort(a, rankings, regimes, train['complete']['proximity'], truth)
    available = availability(a, train['complete'])
    old.tab(DECISION / 'development.tsv', intervals)
    old.tab(DECISION / 'selection.tsv', selection)
    old.tab(DECISION / 'prevalence.tsv', rate)
    old.tab(DECISION / 'ceilings.tsv', ceilings(a, truth, options))
    old.save(DECISION / 'development.npz', **{k: v.astype('i2') for k, v in rankings.items()})
    keys = set(rankings)
    source_hash = d.sig(a.axis)
    del a, train, truth, options, rankings, regimes
    gc.collect()
    b = d.panel(d.APPLY)
    assert d.sig(b.axis) == source_hash and b.y is None and b.total is None
    predictions, posterior = policies(b, probe)
    assert set(predictions) == keys
    offers = candidate_sets(b, probe['complete'])
    available.extend(availability(b, probe['complete']))
    old.tab(DECISION / 'covered.tsv', available)
    old.save(DECISION / 'forecast.npz', **{key: b.axis[values] for key, values in predictions.items()})
    old.save(DECISION / 'nominees.npz', **{key: b.axis[values] for key, values in offers.items()})
    old.save(DECISION / 'regimes.npz', **posterior)
    files = (
        'development.tsv',
        'selection.tsv',
        'prevalence.tsv',
        'ceilings.tsv',
        'covered.tsv',
        'development.npz',
        'forecast.npz',
        'nominees.npz',
        'regimes.npz',
    )
    record = dict(
        program=d.sources(*SOURCE),
        remote=remote,
        models=pins,
        prior=d.LOCK,
        source_training=d.ELIGIBLE,
        application_labels=False,
        subjects=b.n,
        policies=len(keys),
        primary=d.PRIMARY,
        admission=PRIORITY,
        selected=selection[0]['method'],
        development_eligible=int(sum(t['eligible'] for t in selection)),
        axis=source_hash,
        assets={name: d.sha(DECISION / name) for name in files},
    )
    old.js(DECISION / 'lock.json', record)
    old.log('signed', d.sha(DECISION / 'lock.json'), record['selected'], len(keys), len(pins))


if __name__ == '__main__':
    with old.threadpool_limits(1):
        lock()
