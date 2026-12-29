"""Shared release-safe grading for later F5 protocols with distinct fit and calibration budgets."""

from importlib import import_module
import review_support22 as source

inherited, G, S = source.inherited, source.G, source.S
N, TOTAL, SEED = source.N, source.TOTAL, source.SEED
match_tables, crossover = source.match_tables, source.crossover


def review(pin, bootstrap, lock, pairs, describe, name, protocol, models=375):
    D = lock.D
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
    if not bootstrap and 'references' in card:
        tables['training_references'] = card['references']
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
            'review_locked22.py': cfg.sha(cfg.HERE / 'review_locked22.py'),
            protocol: cfg.sha(cfg.HERE / protocol),
            'f5_review.py': cfg.sha(r.local.BASE / 'f5_review.py'),
        }
    )
    D.save_json(
        folder / 'manifest.json',
        dict(
            task='F5_held_receptor_' + name,
            models=models,
            development_only=True,
            verified_reviewed_panel=N,
            positive=TOTAL,
            review_source=D.PINNED['review']['test.csv']['sha256'],
            seal=pin,
            models_sha=cfg.sha(r.ROOT / 'models.npz') if models else cfg.sha(r.MARGINS),
            input=cfg.prior.FORMAT,
            code=code,
            files=files,
            uncertainty=dict(draws=S.B, threshold_seed=S.SEED, work_seed=G.SEED, report_seed=SEED)
            if bootstrap
            else None,
        ),
    )
    print('Verified', len(files), cfg.sha(folder / 'manifest.json'))
