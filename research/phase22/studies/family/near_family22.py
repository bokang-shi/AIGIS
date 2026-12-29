"""Matched six-bank nested omission near complete reference coverage."""

import gc
import time
import numpy as np
import assignment_family22 as a
import learn_family22 as s

data = s.data
OUTER, INNER = 25, 5
VARIANT = 'nearA'
SOURCE = ('NEAR.md', 'near_family22.py', 'driver_near22.py')


def code():
    return {**s.code(), **{k: a.digest(a.HERE / k) for k in SOURCE}}


def partition(exposure, priority, n):
    assert len(exposure) == len(priority)
    active = np.flatnonzero(exposure > 0)
    order = np.lexsort((priority[active], -exposure[active]))
    assignment = (priority % n).astype('i4')
    total = np.zeros(n, 'i4')
    for j in active[order]:
        choices = np.flatnonzero(total == total.min())
        f = choices[int(priority[j]) % len(choices)]
        assignment[j] = f
        total[f] += exposure[j]
    target = exposure.sum() // n
    assert target * n == exposure.sum()
    while total.min() < target:
        # Degree-one receptors can be rarer than the requested groups.
        # Exchange a pair whose exposures differ by one to remove any final imbalance.
        high = int(np.argmax(total))
        low = int(np.argmin(total))
        heavy = active[assignment[active] == high]
        light = active[assignment[active] == low]
        u, v = np.nonzero(exposure[heavy, None] == exposure[None, light] + 1)
        assert len(u) > 0
        idx = np.lexsort((priority[light[v]], priority[heavy[u]], exposure[heavy[u]]))[0]
        first, second = heavy[u[idx]], light[v[idx]]
        assignment[first] = low
        assignment[second] = high
        total[high] -= 1
        total[low] += 1
    assert total.min() == total.max() == exposure.sum() // n and len(active) > n
    return assignment


def assignments(t, priority, eligible):
    degree = np.bincount(t[:eligible], minlength=priority.shape[1])
    outer = partition(degree, priority[0], OUTER)
    inner = np.zeros((OUTER, len(outer)), 'i4')
    for i in range(OUTER):
        inner[i] = partition(np.where(outer == i, 0, degree), priority[1], INNER)
    return dict(outer=outer, inner=inner)


def rows(raw, roles, i, j):
    d, t, g, y = raw
    n = len(y)
    test = roles['outer'][t] == i
    keep = ~test[:n]
    if j > 0:
        keep &= roles['inner'][i, t[:n]] != (j - 1)
    fit = np.flatnonzero(keep)
    apply = np.flatnonzero(test)
    assert not np.intersect1d(t[fit], t[apply]).size and len(fit) > 0 and len(apply) > 0
    assert n % OUTER == 0 and (apply < n).sum() == n // OUTER
    assert len(fit) == (n - n // OUTER) * (INNER - int(j > 0)) // INNER
    ix = np.r_[fit, apply].astype('i4')
    return d[ix], t[ix], g[ix], y[fit], ix


def setup(dest, inputs):
    dest.mkdir(parents=True, exist_ok=True)
    raw = a.read_rows(inputs)
    mapping = assignments(raw[1], raw[4], data.TR)
    card = dest / 'design.json'
    roles = dest / 'roles.npz'
    covered = np.zeros((6, data.ALL), 'i4')
    audit = []
    for i in range(OUTER):
        for j in range(INNER + 1):
            _, t, _, y, index = rows(raw[:4], mapping, i, j)
            assert len(y) == (18600 if j == 0 else 14880)
            apply = index[len(y) :]
            covered[j, apply] += 1
            audit.append(
                dict(
                    outer=i,
                    bank=j,
                    fit=len(y),
                    calibration=int((apply < data.TR).sum()),
                    validation=int(((apply >= data.TR) & (apply < data.TR + data.VA)).sum()),
                    application=int((apply >= data.TR + data.VA).sum()),
                    trained_proteins=len(np.unique(t[: len(y)])),
                    held_proteins=len(np.unique(t[len(y) :])),
                )
            )
    assert np.all(covered == 1)
    if not card.exists():
        s.save(roles, mapping)
    with np.load(roles, allow_pickle=False) as file:
        for name, view in mapping.items():
            np.testing.assert_array_equal(file[name], view)
    expected = dict(
        code=code(),
        inputs=a.FORMAT,
        roles=a.digest(roles),
        audit=audit,
        extra_outcomes=False,
        seeds=list(a.REPEATS[:2]),
        repetitions=OUTER,
        banks=INNER + 1,
        training=data.TR,
        reference_counts=[18600, 14880],
    )
    if card.exists():
        assert s.get(card) == expected
    else:
        s.save(card, expected)
    s.trace('matched', len(audit), a.digest(card))
    return mapping


def cell(raw, roles, i, j, dest):
    rep = rows(raw, roles, i, j)
    n = len(rep[3])
    ix = rep[-1]
    spec = dict(
        design=data.digest(dest / 'design.json'),
        outer=i,
        bank=j,
        train=n,
        applications=len(ix) - n,
        training_rows=data.array_digest(ix[:n]),
        scored_rows=data.array_digest(ix[n:]),
        objectives=list(s.ARMS),
        seeds=list(data.SEEDS),
        rounds=s.ROUNDS,
        threads=s.NTHREADS,
        supervised_on_held=False,
        calibration_or_application_outcomes=False,
        lightgbm=s.lgb.__version__,
        numpy=np.__version__,
    )
    return rep, spec, f'b{i:02d}_r{j}'


def fit(rep, spec, slug, panel, fits, threads=s.NTHREADS):
    start = time.monotonic()
    card = fits / (slug + '.json')
    parent = fits / (slug + '.before.json')
    index = rep[-1][spec['train'] :]
    if not card.exists():
        X, keys, pins = s.build(rep, panel, threads)
        before = dict(definition=spec, inputs=pins, features=data.array_digest(X), width=len(keys))
        if parent.exists():
            assert s.get(parent) == before
        else:
            assert not list(fits.glob(slug + '_*.txt'))
            s.save(parent, before)
        s.trace('constructed', slug, round(time.monotonic() - start, 2))
        margins, models = s.train(X, keys, rep, fits, slug, threads)
        s.save(card.with_suffix('.npz'), dict(index=index, margins=margins))
        s.save(
            card,
            dict(
                definition=spec,
                before=data.digest(parent),
                output=data.digest(card.with_suffix('.npz')),
                margins=data.array_digest(margins),
                weights=models,
                seconds=round(time.monotonic() - start, 3),
            ),
        )
        del X, margins
        gc.collect()
    record = s.receipt(fits, slug, spec, index)
    s.trace('verified', slug, record['card'][:12], round(time.monotonic() - start, 2))


def run(dest, inputs, fold):
    raw = a.read_rows(inputs)[:4]
    meta = s.get(dest / 'design.json')
    assert meta['code'] == code() and meta['roles'] == a.digest(dest / 'roles.npz') and not meta['extra_outcomes']
    with np.load(dest / 'roles.npz', allow_pickle=False) as f:
        roles = {k: f[k] for k in f.files}
    matrix = data.mats()
    for v in [matrix[0], *matrix[1].values()]:
        v.setflags(write=False)
    home = dest / 'fits'
    home.mkdir(exist_ok=True)
    s.trace('references', fold, s.lgb.__version__, np.__version__)
    for i in range(fold, OUTER, 5):
        for j in range(INNER + 1):
            fit(*cell(raw, roles, i, j, dest), matrix, home)


def audit(dest, inputs, roles):
    raw = a.read_rows(inputs)[:4]
    cards = {}
    bank = np.full((INNER + 1, 2, 3, data.ALL), np.nan)
    seen = np.zeros((INNER + 1, data.ALL), bool)
    for i in range(OUTER):
        for j in range(INNER + 1):
            view, spec, slug = cell(raw, roles, i, j, dest)
            ix = view[-1][spec['train'] :]
            assert not seen[j, ix].any()
            seen[j, ix] = True
            cards[slug] = s.receipt(dest / 'fits', slug, spec, ix)
            with np.load(dest / 'fits' / (slug + '.npz'), allow_pickle=False) as f:
                bank[j][:, :, ix] = f['margins']
    assert (
        seen.all()
        and np.isfinite(bank).all()
        and len(cards) == 150
        and sum(len(k['weights']) for k in cards.values()) == 900
    )
    summary = dest / 'models.npz'
    if summary.exists():
        with np.load(summary, allow_pickle=False) as f:
            np.testing.assert_array_equal(bank, f['margins'])
    else:
        s.save(summary, dict(margins=bank))
    report = dict(
        inputs=a.FORMAT,
        design=a.digest(dest / 'design.json'),
        output=a.digest(summary),
        digest=data.array_digest(bank),
        cells=cards,
        completed_models=900,
        cells_completed=150,
        training=data.TR,
        reference_counts=[18600, 14880],
        extra_outcomes=False,
        assigned_per_arm=18,
        versions=dict(numpy=np.__version__, lightgbm=s.lgb.__version__),
    )
    card = dest / 'receipt.json'
    if card.exists():
        assert s.get(card) == report
    else:
        s.save(card, report)
    s.trace('complete', a.digest(card), a.digest(summary))
