"""C2 targeted follow-up. Reuse signed observations and score heads without subject outcomes."""

import gc
import numpy as np

import domain_profiles22 as d
import policy_profiles22 as p

SEAL = d.sha(p.DECISION/'lock.json')
SIM = '9e18e6835e7e2f4072cc3130a0fe202d8fce7790edeba81690f0af649f45be41'
DECISION = d.OUTPUT / 'guard'
PRIMARY = 'guard_both'
TAIL = 'guard_tail'
SOURCE = ('guard_profiles22.py', 'GUARD.md', *p.SOURCE)
HEADS = ('ordinary', 'conditioned', 'shuffled', 'masked')


def gate(networks):
    values = np.stack([net.probability[:, 2] for net in networks])
    assert len(values) == 4 and np.isfinite(values).all()
    count = (values > 0.5).sum(0)
    return count, count >= 3


def query(base, ordinary, conditioned, rare):
    protected = set(base[:3]) | set(base[rare])
    original = set(base)
    left, right = set(ordinary), set(conditioned)
    additions = [t for t in ordinary if t in right and t not in original]
    remove = [t for t in base[::-1] if t not in protected and t not in left and t not in right]
    n = min(len(additions), len(remove))
    drop = set(remove[:n])
    tail = [t for t in base if t not in drop] + additions[:n]

    def leader(start):
        first = ordinary[0]
        if first == conditioned[0] and first in original:
            assert first in start
            return [first] + [t for t in start if t != first]
        return list(start)

    return tail, leader(base), leader(tail)


def verify():
    lock = d.get(d.guard(p.DECISION / 'lock.json', SEAL))
    assert not lock['application_labels'] and lock['prior'] == d.LOCK and lock['policies'] == 40
    assert lock['remote'] == d.check_remote() and lock['program'] == d.sources(*p.SOURCE)
    for name, pin in lock['assets'].items():
        d.guard(p.DECISION / name, pin)
    return lock


def propose(a):
    nets = [d.forecast(a.stage, key) for key in HEADS]
    count, wide = gate(nets)
    known = d.historical(a)
    raw = {}
    for name, net in zip(HEADS[:2], nets[:2], strict=True):
        raw[name + '_admit'] = d.direct_policies(a, net)['admit']
    controls = {**known, **raw}
    stored = d.old.read(p.DECISION / ('development.npz' if a.stage == d.FIT else 'forecast.npz'), *controls)
    for key, tab in controls.items():
        d.check_order(a, tab)
        np.testing.assert_array_equal(stored[key], tab if a.stage == d.FIT else a.axis[tab])
    base = controls['phase17']
    left, right = raw.values()
    rare = np.take_along_axis(a.rare, a.order, axis=1).astype(bool)
    tail, first, both = np.array(
        [query(*items) for items in zip(base, left, right, rare, strict=True)], dtype='i4'
    ).transpose(1, 0, 2)
    assert np.all((base[:, 0] == first[:, 0]) | ((left[:, 0] == first[:, 0]) & (right[:, 0] == first[:, 0])))
    assert np.array_equal(np.sort(base, 1), np.sort(first, 1)) and np.array_equal(np.sort(tail, 1), np.sort(both, 1))
    assert np.array_equal(first[:, 0], both[:, 0])
    assert np.array_equal(tail[:, :3], base[:, :3])
    inside = (base[:, :, None] == tail[:, None, :]).any(2)
    assert inside[rare].all()
    choose = lambda x: np.where(wide[:, None], x, base)
    choices = {
        **controls,
        PRIMARY: choose(both),
        TAIL: choose(tail),
        'guard_first': choose(first),
        'agree_all': both,
        'wide_ordinary': choose(left),
    }
    details = []
    for key, pred in choices.items():
        d.check_order(a, pred)
        old = (base[:, :, None] == pred[:, None, :]).any(2)
        details.append(
            dict(
                stage=a.stage,
                method=key,
                rows=a.n,
                broad_gate=int(wide.sum()),
                leaders=int((pred[:, 0] != base[:, 0]).sum()),
                memberships=int((~old).any(1).sum()),
                replacements=int((~old).sum()),
                **{f'votes{j}': int((count == j).sum()) for j in range(5)},
            )
        )
    return choices, details


def run():
    assert __debug__ and not DECISION.exists()
    prior = verify()
    a = d.panel(d.FIT)
    choices, counts = propose(a)
    truth = d.reference_truth(a)
    path=d.ACTIVE/'features/extend_fit.npz'
    expected=SIM if not d.lib.FRESH else d.get(path.with_suffix('.json'))['packet']
    sims = d.old.read(d.guard(path,expected),'proximity')['proximity']
    assert sims.shape == (13824,)
    summary, decision, _ = p.cohort(a, choices, {}, sims, truth)
    keys = tuple(choices)
    DECISION.mkdir(exist_ok=False)
    d.old.tab(DECISION / 'development.tsv', summary)
    d.old.tab(DECISION / 'selection.tsv', decision)
    d.old.save(DECISION / 'development.npz', **{k: v.astype('i2') for k, v in choices.items()})
    del a, choices, truth
    gc.collect()
    b = d.panel(d.APPLY)
    assert b.y is None
    out, extra = propose(b)
    assert tuple(out) == keys and len(keys) == 10
    d.old.tab(DECISION / 'changes.tsv', counts + extra)
    d.old.save(DECISION / 'forecast.npz', **{k: b.axis[v] for k, v in out.items()})
    assets = {
        k: d.sha(DECISION / k)
        for k in ('development.tsv', 'selection.tsv', 'changes.tsv', 'development.npz', 'forecast.npz')
    }
    lock = dict(
        primary=PRIMARY,
        admission=TAIL,
        prior=SEAL,
        selected=decision[0]['method'],
        remote=prior['remote'],
        axis=d.sig(b.axis),
        source=d.sources(*SOURCE),
        subjects=100,
        policies=len(keys),
        application_labels=False,
        assets=assets,
    )
    d.old.js(DECISION / 'lock.json', lock)
    print('Locked', d.sha(DECISION / 'lock.json'), lock['selected'])


if __name__ == '__main__':
    with d.old.threadpool_limits(1):
        run()
