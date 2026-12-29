"""Review signed F5 predictions, including the retrospective equal-report diagnostic."""

import argparse
from importlib import import_module
import numpy as np

import locks_support22 as L
import review_near22 as inherited

cfg, r, D = L.cfg, L.r, L.D
G, S = inherited.G, inherited.S
V, N = cfg.VA, cfg.TE
TARGET, TOTAL = 1540, 2578
SEED = 60137
RATIO = TARGET / TOTAL
PROMINENT = (
    'large_lower',
    'mean_contrast',
    L.CHOICE,
    L.PLUS,
    'network_mean',
    'network_binary',
    'network_conditional',
    'combined_mean',
)
PAIRS = (
    [(m, 'Komet') for m in PROMINENT]
    + [(m, k) for m in (L.CHOICE, L.PLUS) for k in ('AIGIS', 'H_B_cautious', 'A_support', 'large_lower')]
    + [(L.PLUS, L.CHOICE), ('network_conditional', 'network_binary'), ('combined_mean', 'large_mean')]
)
NAMES = list(dict.fromkeys(m for pair in PAIRS for m in pair))


def title(k):
    if k == L.CHOICE:
        return 'primary_six'
    if k == L.PLUS:
        return 'primary_twelve'
    if k in L.PRIOR:
        return G.choice(k) if k in inherited.PRIOR else ('previous_six' if k.startswith('large') else 'previous_36')
    if k.startswith('network'):
        return 'control_six'
    return 'control_twelve'


def required(order, w, y, ratio=RATIO):
    """Earliest prefix reaching a fixed recall, with fractional inclusion within tied-score blocks."""
    hits = order.cumulative(w * y[None, :])
    size = order.cumulative(w)
    total = hits[:, -1]
    pos = total * ratio
    assert (total > 0).all() and (pos <= total).all() and (pos > 0).all()
    # Compute the point at its exact integer budget before any floating point rounding.
    if ratio == RATIO:
        pos = np.where(total == TOTAL, TARGET, pos)
    key = np.array([np.searchsorted(h, p, side='left') for h, p in zip(hits, pos, strict=True)])
    i = np.arange(len(key))
    pre = np.maximum(key - 1, 0)
    previous = np.where(key > 0, hits[i, pre], 0.0)
    tried = np.where(key > 0, size[i, pre], 0.0)
    added = hits[i, key] - previous
    needed = pos - previous
    assert (needed > 0).all() and (needed <= added + 1e-7).all() and (added > 0).all()
    fraction = needed / added
    calls = tried + fraction * (size[i, key] - tried)
    assert (calls >= pos - 1e-7).all() and (calls <= size[i, -1] + 1e-7).all()
    scale = len(y) / size[:, -1]
    return np.column_stack([pos / calls, calls * scale, (calls - pos) * scale]), fraction


def match_tables(card, arrays, y, d, t, pairs=None, draws=S.B):
    assert len(y) == N and y.sum() == TOTAL
    names = card['methods']
    roster = names if pairs is None else list(dict.fromkeys(x for pair in pairs for x in pair))
    orders = {name: S.Order(arrays['scores'][V:, names.index(name)]) for name in roster}
    base = {name: required(order, np.ones((1, N)), y) for name, order in orders.items()}
    if pairs is None:
        records = []
        for k, (result, part) in base.items():
            precision, calls, miss = result[0]
            assert abs(miss + TARGET - calls) < 1e-8
            assert abs(precision * calls - TARGET) < 1e-8
            records.append(
                dict(
                    method=k,
                    role=title(k),
                    n=N,
                    reports=TARGET,
                    available=TOTAL,
                    first_calls=calls,
                    unreported=miss,
                    boundary=part[0],
                    precision=precision,
                    recall=RATIO,
                    use='retrospective_only',
                )
            )
        assert records[0]['method'] == 'Komet' and records[0]['first_calls'] <= 1629
        return records
    result = {k: [] for k in roster}
    rng = np.random.default_rng(SEED)
    for i in range(0, draws, S.BLOCK):
        w = S.product(d, t, rng)[: draws - i]
        for name, order in orders.items():
            result[name].append(required(order, w, y)[0])
    boot = {k: np.concatenate(v, axis=0) for k, v in result.items()}
    rows = []
    for left, right in pairs:
        a, b = base[left][0][0], base[right][0][0]
        delta = boot[left] - boot[right]
        ci = np.quantile(delta, [0.025, 0.5, 0.975], axis=0)
        for col, label in enumerate(('precision', 'standardized_calls', 'standardized_unreported')):
            lo, med, hi = ci[:, col]
            rows.append(
                dict(
                    method=left,
                    reference=right,
                    metric=label,
                    draws=draws,
                    matched_recall=RATIO,
                    observed=a[col],
                    baseline=b[col],
                    difference=a[col] - b[col],
                    low=lo,
                    median=med,
                    high=hi,
                )
            )
    return rows


def crossover(card, arrays, y, pairs):
    out = []
    keys = card['policies']['policies']
    names = card['methods']
    for key in ['mcc', 'fixed_Komet', 'realised_by_bin']:
        decisions = arrays['decisions'][:, keys.index(key)]
        for current, old in pairs:
            delta = decisions[:, names.index(current)] - decisions[:, names.index(old)]
            plus = np.maximum(delta, 0.0)
            minus = np.maximum(-delta, 0.0)
            if key != 'mcc':
                assert abs(plus.sum() - minus.sum()) < 1e-8
            out.append(
                dict(
                    method=current,
                    reference=old,
                    policy=key,
                    added=plus.sum(),
                    removed=minus.sum(),
                    reports_in=y @ plus,
                    reports_out=y @ minus,
                    nonreports_in=(1 - y) @ plus,
                    nonreports_out=(1 - y) @ minus,
                )
            )
    return out


def review(
    pin,
    bootstrap=False,
    lock=L,
    pairs=PAIRS,
    describe=title,
    name='direct_neural_support',
    protocol='review_support22.py',
):
    L = lock
    PAIRS = pairs
    NAMES = list(dict.fromkeys(m for pair in pairs for m in pair))
    title = describe
    r, cfg = lock.r, lock.cfg
    card, arrays = L.restore(pin)
    engine = import_module('f5_review')
    y, d, t = engine.reviewed()
    assert len(y) == N and y.sum() == TOTAL
    inherited.CORE = tuple(card['methods'][len(inherited.PRIOR) :])
    inherited.title = title
    inherited.PAIRTEST = PAIRS
    G.MAIN = tuple(card['methods'])
    G.PAIRS = PAIRS
    folder = r.REPORT / ('intervals' if bootstrap else 'public')
    assert not folder.exists()
    tables = {}
    if bootstrap:
        tables['uncertainty'] = S.assess(card, arrays, y, NAMES, PAIRS, S.B)
        tables['fixed_work'] = G.workload_bootstrap(engine, card, arrays, y, d, t, S.B)
        tables['equal_reports'] = match_tables(card, arrays, y, d, t, PAIRS)
    else:
        tables['metrics'], tables['pairs'] = inherited.grade(engine, card, arrays, y, d, t)
        tables['subgroups'] = inherited.strata(card, arrays, y, d, t)
        tables['workload'] = G.threshold_work(engine, card, arrays, y)
        for z in tables['workload']:
            z['role'] = title(z['method'])
        tables['matched'] = match_tables(card, arrays, y, d, t)
        tables['crossover'] = crossover(card, arrays, y, PAIRS)
        tables['calibration'] = inherited.diagnostics(card, arrays)
        if 'calibration_rows' in card:
            tables['training_calibration'] = card['calibration']
        tables['conformal'], tables['coverage'] = G.conformal(card, arrays, y)
        at = {z['method']: z for z in tables['workload'] if z['policy'] == 'fixed_Komet'}
        assert at['A_support']['tp'] == 1594
        for z, m in zip(tables['metrics'], tables['matched'], strict=True):
            assert z['method'] == m['method']
            if z['method'] in NAMES or z['method'] not in L.PRIOR:
                print(
                    z['method'],
                    int(z['tp']),
                    int(z['predicted']),
                    *[round(z[k], 6) for k in ['precision', 'recall', 'mcc', 'auc', 'ap']],
                    round(at[z['method']]['tp'], 3),
                    round(m['first_calls'], 2),
                )
    folder.mkdir(exist_ok=False)
    files = {}
    for key, rows in tables.items():
        path = folder / (key + '.tsv')
        D.save_rows(path, rows)
        files[path.name] = dict(rows=len(rows), sha256=cfg.sha(path))
    code = {k: cfg.sha(cfg.FAMILY / k) for k in ('review_near22.py', 'review_family22.py', 'decision_uncertainty22.py')}
    code.update(
        {
            'review_support22.py': cfg.sha(cfg.HERE / 'review_support22.py'),
            protocol: cfg.sha(cfg.HERE / protocol),
            'f5_review.py': cfg.sha(r.local.BASE / 'f5_review.py'),
        }
    )
    D.save_json(
        folder / 'manifest.json',
        dict(
            task='F5_held_receptor_' + name,
            models=150,
            development_only=True,
            verified_reviewed_panel=N,
            positive=TOTAL,
            review_source=D.PINNED['review']['test.csv']['sha256'],
            seal=pin,
            models_sha=cfg.sha(r.ROOT / 'models.npz'),
            input=cfg.prior.FORMAT,
            code=code,
            files=files,
            uncertainty=dict(draws=S.B, threshold_seed=S.SEED, work_seed=G.SEED, report_seed=SEED)
            if bootstrap
            else None,
        ),
    )
    print('Verified', len(files), cfg.sha(folder / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', required=True)
    parser.add_argument('--bootstrap', action='store_true')
    args = parser.parse_args()
    with L.threadpool_limits(1):
        review(args.seal, args.bootstrap)
