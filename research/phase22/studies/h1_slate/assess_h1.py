"""Grade signed, immutable H1 orders. All comparisons are historical development checks."""

from pathlib import Path
import argparse
import json
import os
import numpy as np
import pandas as pd
import paths_h1 as p
import transfer_h1 as t

HISTORICAL = 'bcf3fc5cdc991c8de87436a3307fd1308f391d314dbcc3d26ac1f3e3bbe1d075'
READER = '9552e125ea5d2b8d27dd79bca8869779e122317de690712c0db8b78ed4b34352'
REFERENCES = 'b49eba1ab0108c1af77f74eeb011e3f22b57364e9a899159a5f20de73633de4a'
PINS = {
    'strict': '01b42bb49f74b2e1bbc4751db9da30b44ac1957263060844e02ca5c07aba9116',
    'prior_source': 'e0ce0f3fb571543e6eb253206dfde660a14b54eb5a1e108450c2adf804a714ec',
    'fp': '89a28b8aabcf8cd4e7d807001df2924de79f92f734ca1b413e1eb3b62cba0932',
    'guard': '4741fead1cc0e2287e1de1332a0ba50237b4ea3cb33b124a8a5e6b67cba43d2d',
    'drop': t.MARK,
}
SOURCE = 'fcea98853de41ab07b900d85003f61ff9b5a1acb38a586f91023cf1bda48ff97'
PRUNED = {
    'pruned_both_bound': 'ef0f55b554ef4fbc555b31f1067df415261eb01de4a21efd9933596f2971e2c7',
    'pruned_both_slack': '17fb913352927cfc14ff1f217c3ab39d8cf1fb995b26fe3e58e315c180c48dc4',
    'pruned_paper_bound': '6e106d10fdd8f92e84b83293d740f995428e52b46e37aad93baa2fafbdc5ad40',
    'pruned_report_absolute': '8d13d3ed43e11ebdf600b57c45ab304e6abf746319dd4ef076b4dd37020754d9',
    'pruned_report_mean': 'f4cbb77f5a690d4155825039d070377f8eae018e03a921431ae46ebb172ff92d',
    'pruned_report_relative': '072eb3519ffd5d22113c1bca4ddd8ea5fa2ff6707f4ac42893b692397d4eead0',
    'pruned_report_slack': '0d55e11bce7a18fb68fd6660be4f1dc40a219d4fbdeee1fb56b1f03b205e271e',
    'pruned_report_worst': '75b1147198653117ce9e68f3a29512ed3955d0a00e8c0e25b1d06d3460f4a820',
}
ROLES = (
    'strict_corrected',
    'certain_corrected',
    'report_relative',
    'report_slack',
    'paper_bound',
    'pruned_report_relative',
    'pruned_report_slack',
    'pruned_paper_bound',
)
PRIMARY = 'pruned_report_slack'
SENS = 'pruned_paper_bound'
S = 'strict_corrected'
C = 'certain_corrected'
TOL = 1e-12
NAMES = {'PPB3 mean': 'ppb3_mean', 'PPB3 max': 'ppb3_max', 'PPB4 active max': 'ppb4_max', 'ConPLex released': 'conplex'}
MEASURES = {'Active@10': 'active_found', 'Weak@10': 'weak_returned', 'Preference': 'preference'}


def read_outputs(run, screen):
    card = json.loads((run / 'issued.json').read_bytes())
    assert card['hashes'] == {**t.PUBLISHED, **PRUNED}
    assert card['queries'] == p.N and card['budget'] == 10 and card['common'] == 2117
    for key, path in card['source'].items():
        p.pin((p.CODE if key in p.MODULES else p.HERE) / key, path)
    assert not card['competitors'] and not card['outcomes'] and card['excluded'] == t.MARK
    with np.load(p.pin(run / 'orders.npz', card['files']['orders.npz'])) as f:
        model = {k: f[k] for k in f.files}
    assert card['hashes'] == {k: p.sig(v) for k, v in model.items()}
    assert all(v.shape == (p.N, 10) and v.dtype == np.dtype('<i2') for v in model.values())
    assert all(card['hashes'][k] == v for k, v in t.PUBLISHED.items())
    with np.load(screen / 'filters.npz') as z:
        flags = {k: z[k] for k in PINS}
    assert PINS == {k: p.sig(v) for k, v in flags.items()}
    np.testing.assert_array_equal(flags['strict'], ~(flags['prior_source'] | flags['fp']))
    pin = p.pin(p.CODE / 'endpoint19.py', READER)
    import endpoint19 as e

    assert Path(e.__file__).resolve() == pin.resolve()
    expected = p.checked(e.O / 'verified.json', HISTORICAL)
    registered, assays, sc, truth, files = e.load()
    assert files == expected['data']
    assert np.unique(truth).size == len(truth) == 109324 and len(sc) == p.N
    order = {**{k: registered[k] for k in NAMES.values()}, **model}
    refs = Path(
        os.environ.get('ARCHIVED_DIRECT', p.CODE.parents[2] / 'phase20/competition/evidence/archived_direct.tsv')
    )
    archive = pd.read_table(p.pin(refs, REFERENCES))
    direct = archive.loc[archive.panel == 'H1'].reset_index(drop=True)
    assert len(direct) == 55 and set(direct['match']) == {'R'}
    return e, order, assays, sc, truth, direct, flags


def expanded(e):
    # Conflict exclusion must be evaluated across all expanded assay kinds before selecting EC50.
    with np.load(e.X.parent / 'phase14_2026-12-19/fusion/eligible_external.npz') as z:
        eligible = np.flatnonzero(z['include'])
    raw = pd.read_csv(e.A / 'assays/public.tsv.gz', sep='\t')
    allowed = pd.read_csv(e.I / 'axes.tsv', sep='\t').both.to_numpy(bool)
    data = raw[raw.q.isin(eligible) & allowed[raw.t.to_numpy()]].copy()
    stable = data.groupby(['q', 't']).y.transform('nunique') == 1
    data = data[stable & (data.doc >= 0) & (data.endpoint == 'EC50')].copy()
    data['q'] = np.searchsorted(eligible, data.q)
    fields = ['q', 'doc', 'kind', 'endpoint']
    data = data.drop_duplicates(fields + ['t']).sort_values(fields + ['t']).reset_index(drop=True)
    data['pid'] = data.groupby(fields, sort=True).ngroup()
    data['mixed'] = data.groupby('pid').y.transform('nunique') == 2
    assert data.y.sum() == 16729 and len(data) == 18468 and data.loc[data.mixed, 'pid'].nunique() == 923
    return data


def ranks(frame, order):
    q, t = frame.q.to_numpy(), frame.t.to_numpy()
    out = {}
    for key, y in order.items():
        z = y[q]
        hit = z == t[:, None]
        out[key] = np.where(z[:, 0] < 0, -1, hit.any(1) * (10 - hit.argmax(1)))
    return out


def units(e, order, assays):
    for mode, records in [('Binding', assays), ('EC50', expanded(e))]:
        frame = records.reset_index(drop=True)
        frame['ix'] = np.arange(len(frame))
        results = ranks(frame, order)
        for endpoint, metric, examples, pairs, scores in e.units(frame, results):
            if mode == 'EC50' and endpoint == 'all':
                continue
            name = mode if endpoint == 'all' else endpoint
            assert set(scores) == (set(order) - ({'conplex'} if metric == 'weak_returned' else set()))
            yield name, metric, examples, pairs, scores


def references(direct, name, metric, score, size):
    x = direct.loc[(direct['subset'] == name) & (direct['metric'].map(MEASURES) == metric)]
    assert len(x) == (3 if metric == 'weak_returned' else 4)
    for r in x.itertuples():
        ref = NAMES[r.competitor]
        assert r.n == size and abs(score[ref].mean() - r.competitor_score) < 1.0e-12, (name, metric, ref)
        yield ref, r.id


def overlap(e, assays):
    with np.load(p.pin(p.s.D / 'training.npz', p.s.PINS[p.s.D / 'training.npz'])) as f:
        db = f['records']
        nm = f['nm']
    with np.load(p.pin(p.s.SOURCE / 'public.npz', p.s.PINS[p.s.SOURCE / 'public.npz'])) as z:
        link = z['link']
    key = pd.DataFrame(db, columns='mol t34 endpoint34 kind34 relation34 doc34 assay34 record'.split())
    key['nm34'] = nm
    values = []
    for scope, data in [('Binding', assays), ('EC50', expanded(e))]:
        for label, frame in [(scope, data)] + (list(data.groupby('endpoint')) if scope == 'Binding' else []):
            shared = frame.merge(key, on='record', validate='1:1')
            matched_doc = frame.doc.isin(db[:, 5])
            match_target = link[shared.t.to_numpy()] == shared.t34
            maps = np.array(['Ki', 'Kd', 'IC50', 'EC50'])
            match_kind = maps[shared.endpoint34.to_numpy()] == shared.endpoint
            ok = (
                (shared.doc == shared.doc34)
                & (shared.assay == shared.assay34)
                & (shared.nM == shared.nm34)
                & match_target
                & match_kind
            )
            assert ok.all()
            values.append(
                dict(
                    endpoint=label,
                    reports=len(frame),
                    queries=frame.q.nunique(),
                    documents=frame.doc.nunique(),
                    common_documents=frame.doc[matched_doc].nunique(),
                    document_reports=int(matched_doc.sum()),
                    document_queries=frame.q[matched_doc].nunique(),
                    activity_reports=len(shared),
                    activity_queries=shared.q.nunique(),
                    activity_reporters=shared.mol.nunique(),
                    joint_identity=int(ok.sum()),
                    active_shared=int(shared.y.sum()),
                    weak_shared=int((1 - shared.y).sum()),
                    mixed_panels_shared=shared.loc[shared.mixed, 'pid'].nunique(),
                )
            )
    assert sum(r['joint_identity'] for r in values if r['endpoint'] in ('Binding', 'EC50')) == 36
    return values


def split(labels):
    unique, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return unique, index.ravel(), counts


def clusters(layout, residual):
    labels, idx, n = layout
    k = len(labels)
    assert k >= 2
    accum = np.bincount(idx, weights=residual)
    theta = residual.mean()
    variance = np.square(accum - n * theta).sum() * k / (k - 1) / len(residual) ** 2
    deleted = (residual.sum() - accum) / (len(residual) - n)
    return np.sqrt(variance), deleted, float(np.mean(accum / n))


def compare(x, y, info, d, s):
    sign = -1 if info['metric'] == 'weak_returned' else 1
    delta = sign * (x - y)
    se1, doc, macro = clusters(d, delta)
    se2, scaffold, molecule = clusters(s, delta)
    margin = delta.mean()
    half = 1.96 * max(se1, se2)
    return (
        dict(
            **info,
            mean=x.mean(),
            base=y.mean(),
            numerator=x.sum(),
            base_numerator=y.sum(),
            advantage=margin,
            direction=word(margin),
            low=margin - half,
            high=margin + half,
            improves=int((delta > TOL).sum()),
            worsens=int((delta < -TOL).sum()),
            document_macro=macro,
            scaffold_macro=molecule,
            document_min=doc.min(),
            document_max=doc.max(),
            document_losses=int((doc < -TOL).sum()),
            document_ties=int((np.abs(doc) <= TOL).sum()),
            scaffold_min=scaffold.min(),
            scaffold_max=scaffold.max(),
            scaffold_losses=int((scaffold < -TOL).sum()),
            scaffold_ties=int((np.abs(scaffold) <= TOL).sum()),
        ),
        doc,
        scaffold,
    )


def word(value):
    return 'win' if value > TOL else ('loss' if value < -TOL else 'tie')


def numeric(values):
    x = np.asarray(values)
    return (x > TOL).astype('i2') - (x < -TOL).astype('i2')


class Omit:
    def __init__(self):
        self.groups = {}

    def add(self, record, d, s, dl, sl):
        for key, parts, local in [('document', d, dl), ('scaffold', s, sl)]:
            self.groups.setdefault((record['subset'], key, record['method']), []).append(
                (record['id'], record['advantage'], parts[0], numeric(local))
            )

    def summary(self):
        counts = []
        details = []
        for (scope, key, name), columns in sorted(self.groups.items()):
            assert len(columns) == 55
            pop = np.unique(np.concatenate([v[2] for v in columns]))
            n = len(pop)
            sign = np.tile(numeric([v[1] for v in columns]), (n, 1))
            for j, (_, _, labels, deleted) in enumerate(columns):
                sign[np.searchsorted(pop, labels), j] = deleted
            w = (sign > 0).sum(1)
            lost = (sign < 0).sum(1)
            tied = (sign == 0).sum(1)
            counts.append(
                dict(
                    subset=scope,
                    cluster=key,
                    method=name,
                    groups=n,
                    win_min=w.min(),
                    win_max=w.max(),
                    maximum_loss=lost.max(),
                    maximum_tie=tied.max(),
                    all_55=int((w == 55).sum()),
                    at_least_one_loss=int((lost > 0).sum()),
                    tie_only=int(((tied > 0) & (lost == 0)).sum()),
                    unchanged_direction=int((sign == numeric([v[1] for v in columns])).all(1).sum()),
                )
            )
            for result, k in zip(*np.unique(np.column_stack((w, tied, lost)), axis=0, return_counts=True)):
                details.append(
                    dict(
                        subset=scope,
                        cluster=key,
                        method=name,
                        wins=result[0],
                        ties=result[1],
                        losses=result[2],
                        deletions=int(k),
                    )
                )
        return counts, details


def subsets(flags):
    return dict(
        registered=np.ones(p.N, bool), fingerprint=~flags['fp'], source=~flags['prior_source'], screened=flags['strict']
    )


def assessments(e, order, assays, sc, direct, flags):
    endpoints = []
    details = []
    contrasts = []
    deletions = Omit()
    pairs = []
    for name, metric, z, total, x in units(e, order, assays):
        docs = z.doc.to_numpy()
        q = z.q.to_numpy()
        scaffolds = sc[q]
        refs = dict(references(direct, name, metric, x, len(z)))
        # A mixed panel counts once even when it contains many ordered comparisons.
        if metric == 'preference':
            pool = expanded(e) if name == 'EC50' else assays
            if name not in ('EC50', 'Binding'):
                pool = pool[pool.endpoint == name]
            agg = pool.groupby('pid').y.agg(['sum', 'count']).loc[z.index]
            opportunities = (agg['sum'] * (agg['count'] - agg['sum'])).to_numpy()
            assert opportunities.sum() == total
        else:
            opportunities = np.ones(len(z), dtype='i4')
        for scope, allowed in subsets(flags).items():
            keep = allowed[q]
            d = split(docs[keep])
            s = split(scaffolds[keep])
            n = int(keep.sum())
            descriptor = dict(
                subset=scope,
                endpoint=name,
                metric=metric,
                n=n,
                queries=len(np.unique(q[keep])),
                opportunities=int(opportunities[keep].sum()),
                documents=len(d[0]),
                scaffolds=len(s[0]),
            )
            score = {k: v[keep] for k, v in x.items()}
            own = [k for k in score if k not in refs]
            for k, v in score.items():
                endpoints.append(
                    dict(
                        **descriptor,
                        method=k,
                        numerator=v.sum(),
                        score=v.mean(),
                        document_macro=np.mean(np.bincount(d[1], weights=v) / d[2]),
                        scaffold_macro=np.mean(np.bincount(s[1], weights=v) / s[2]),
                    )
                )
                if k not in own:
                    continue
                for opp, row in refs.items():
                    record, dl, sl = compare(v, score[opp], dict(id=row, **descriptor, method=k, reference=opp), d, s)
                    details.append(record)
                    if scope in ('registered', 'screened') and k in ROLES:
                        deletions.add(record, d, s, dl, sl)
                if k not in ROLES or scope not in ('registered', 'screened'):
                    continue
                for baseline in (S, C, 'report_relative', 'report_slack', 'paper_bound'):
                    if k == baseline:
                        continue
                    record, _, _ = compare(v, score[baseline], dict(**descriptor, method=k, reference=baseline), d, s)
                    contrasts.append(record)
            if name == 'Kd' and scope in ('registered', 'screened'):
                # Separate source pressure study on all three Kd outcomes. Restrict omitted
                # sources to papers with at least one mixed Kd panel on this exact subset.
                g = assays[(assays.endpoint == 'Kd') & assays.mixed & allowed[assays.q.to_numpy()]]
                papers = g.groupby('doc').pid.nunique().sort_values(ascending=False)
                assert len(papers) >= 3
                all_two = []
                for i, a in enumerate(papers.index):
                    for j, b in enumerate(papers.index[:i]):
                        retained = (docs[keep] != a) & (docs[keep] != b)
                        assert retained.any()
                        all_two.append((i == 1 and j == 0, retained))
                for k in ROLES:
                    for opp in list(refs) + [S]:
                        if opp == k:
                            continue
                        delta = (-1 if metric == 'weak_returned' else 1) * (score[k] - score[opp])
                        removed = np.array([delta[mask].mean() for _, mask in all_two])
                        focus = next(mask for largest, mask in all_two if largest)
                        pairs.append(
                            dict(
                                **descriptor,
                                method=k,
                                reference=opp,
                                source_pool=len(papers),
                                pairs=len(removed),
                                omit_largest_n=int(focus.sum()),
                                omit_largest_mean=score[k][focus].mean(),
                                omit_largest_base=score[opp][focus].mean(),
                                omit_largest_delta=delta[focus].mean(),
                                minimum=removed.min(),
                                maximum=removed.max(),
                                wins=int((removed > TOL).sum()),
                                losses=int((removed < -TOL).sum()),
                                ties=int((np.abs(removed) <= TOL).sum()),
                            )
                        )
    counts, frequencies = deletions.summary()
    return dict(
        endpoints=endpoints,
        comparisons=details,
        contrasts=contrasts,
        delete_one=counts,
        deletion_histogram=frequencies,
        kd_source_pairs=pairs,
    )


def compare_retrieval(order, sc, truth, flags):
    truth = np.sort(truth.astype('i8'))
    counts = np.bincount(truth // p.T, minlength=p.N)
    assert np.count_nonzero(counts) == 80526
    summary = []
    for name, mask in subsets(flags).items():
        use = np.flatnonzero((counts > 0) & mask)
        groups = split(sc[use])
        metrics = {}
        for k, issued in order.items():
            z = issued[use]
            assert z.min() >= 0
            ids = use[:, None] * p.T + z
            ok = truth[np.searchsorted(truth, ids).clip(max=len(truth) - 1)] == ids
            avg = (ok * ok.cumsum(1) / np.arange(1.0, 11.0)).sum(1) / counts[use]
            measures = dict(
                map10=avg,
                hit1=ok[:, 0].astype(float),
                hit10=ok.any(1).astype(float),
                recall=ok.sum(1) / counts[use],
                recovered=ok.sum(1).astype(float),
            )
            metrics[k] = measures
        for k, m in metrics.items():
            for metric, x in m.items():
                ref = metrics[S][metric]
                diff = x - ref
                se, omit, _ = clusters(groups, diff)
                summary.append(
                    dict(
                        subset=name,
                        method=k,
                        metric=metric,
                        n=len(use),
                        targets=int(counts[use].sum()),
                        scaffolds=len(groups[0]),
                        value=x.mean(),
                        total=x.sum(),
                        reference=S,
                        baseline=ref.mean(),
                        advantage=diff.mean(),
                        low=diff.mean() - 1.96 * se,
                        high=diff.mean() + 1.96 * se,
                        leave_scaffold_min=omit.min(),
                        leave_scaffold_max=omit.max(),
                    )
                )
    return summary


def board(rows):
    table = []
    master = []
    x = pd.DataFrame(rows)
    for (scope, method), g in x.groupby(['subset', 'method']):
        assert len(g) == g.id.nunique() == 55
        for group, h in [('all', g), ('PPB', g[g.reference != 'conplex']), ('ConPLex', g[g.reference == 'conplex'])]:
            table.append(
                dict(
                    subset=scope,
                    method=method,
                    against=group,
                    cells=len(h),
                    wins=(h.direction == 'win').sum(),
                    ties=(h.direction == 'tie').sum(),
                    losses=(h.direction == 'loss').sum(),
                    nominal_positive=(h.low > 0).sum(),
                    nominal_negative=(h.high < 0).sum(),
                    minimum=h.advantage.min(),
                    positive_after_each_document=(h.document_min > TOL).sum(),
                    positive_after_each_scaffold=(h.scaffold_min > TOL).sum(),
                )
            )
    names = [S, C, 'report_relative', 'report_slack', 'paper_bound', PRIMARY, SENS]
    for (scope, ref), g in x.groupby(['subset', 'id']):
        assert set(names) <= set(g.method)
        row = g.set_index('method')
        first = g.iloc[0]
        d = {
            k: first[k]
            for k in (
                'id',
                'subset',
                'endpoint',
                'metric',
                'n',
                'queries',
                'documents',
                'scaffolds',
                'opportunities',
                'reference',
                'base',
                'base_numerator',
            )
        }
        d.update(training='different', better='lower' if d['metric'] == 'weak_returned' else 'higher')
        for name in names:
            r = row.loc[name]
            d[name] = r['mean']
            d[name + '_numerator'] = r['numerator']
            d[name + '_direction'] = r['direction']
        for name, tag in [(PRIMARY, 'pruned_primary'), (SENS, 'pruned_sensitivity')]:
            r = row.loc[name]
            for k in ('advantage', 'low', 'high', 'document_min', 'scaffold_min', 'improves', 'worsens'):
                d[tag + '_' + k] = r[k]
        master.append(d)
    assert len(master) == 220
    return table, master


def check(tables):
    x = pd.DataFrame(tables['tally'])
    m = x[x.against == 'all'].set_index(['subset', 'method'])
    w = m.loc['registered']
    assert w.loc[S, 'wins'] == 54 and w.loc[S, 'losses'] == 1 and w.loc[C, 'wins'] == 50
    assert w.loc['report_relative', 'wins'] == 54 and w.loc['report_relative', 'ties'] == 1
    assert w.loc['report_slack', 'wins'] == w.loc['paper_bound', 'wins'] == 55
    y = pd.DataFrame(tables['retrieval'])
    original = y[(y.subset == 'registered') & (y.metric == 'map10')].set_index('method')
    assert abs(original.loc[C, 'value'] - 0.6677339640902835) < 1e-12
    kd = [
        d
        for d in tables['comparisons']
        if d['subset'] == 'registered'
        and d['endpoint'] == 'Kd'
        and d['metric'] == 'weak_returned'
        and d['reference'] == 'ppb3_max'
    ]
    q = {r['method']: r['numerator'] for r in kd}
    assert q[C] == 30 and q[S] == 37 and q['report_relative'] == 35 and q['report_slack'] == q['paper_bound'] == 34
    screened = m.loc['screened']
    for key in (PRIMARY, SENS):
        now = screened.loc[key]
        print(
            'Screened', key, 'wins', now.wins, 'ties', now.ties, 'losses', now.losses, 'nominal', now.nominal_positive
        )


def run(dest, source, screen):
    if dest.exists():
        raise ValueError('Use a fresh directory.')
    e, order, assays, sc, truth, direct, flags = read_outputs(source, screen)
    base = assessments(e, order, assays, sc, direct, flags)
    base['retrieval'] = compare_retrieval(order, sc, truth, flags)
    base['tally'], base['master'] = board(base['comparisons'])
    base['overlap'] = overlap(e, assays)
    check(base)
    dest.mkdir(exist_ok=False, parents=True)
    files = {}
    for key, rows in base.items():
        path = dest / (key + '.tsv')
        p.tab(path, rows)
        files[path.name] = {'sha256': p.sha(path), 'rows': len(rows)}
    p.write(
        dest / 'receipt.json',
        dict(
            development=True,
            original_receipt=SOURCE,
            source=p.sha(source / 'issued.json'),
            program=p.sha(Path(__file__)),
            identity=PINS,
            historical=HISTORICAL,
            reference=REFERENCES,
            reader=READER,
            tables=files,
        ),
    )
    print('Tables', len(files), p.sha(dest / 'receipt.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--screen', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    run(args.out, args.run, args.screen)
