"""Check identifiers across historical releases. No target assignments, potencies or evaluation outcomes used."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

import paths_h1 as p


ALIAS = 'ff95a5c10435ec87c6daa3a42f0300a2f6c52e161f5def4624e5e414f334a07f'
MAPPING = '1a210abcd06d7f57a93afb06d0338018ef5ac2aa2cf9c6b41a7fc6c1ad956a9e'
PAYLOAD = 'f085e1b42fe593de9f5df8f2b9f7556d2b49e3f0a7463dd3aa21a81464cfb969'
MOLECULES = '6337193592a2bd3415f835c775f39eda02ccd67cf95e619a2d9fc41ba57c083a'
MATRIX = '2d182f8060cd10702513ac4db29fe4e351c2fe6888e609188b59bf072734e014'
ASSAY = '0a02312f7a5df4f30197805ec84e3b2c70b60b7b8582cf79931acd5c93d3a3b0'
EXTRACT = '4409e4e116816216d02d211409790383e474ed447b7338ce013156b267d585c9'
BASE = Path(os.environ['XIX']).parent
PRIOR = BASE / 'phase13_2026-12-18/competition/outputs'
DB = BASE.parent / 'downloads/chembl_34/chembl_34_postgresql/chembl_34_postgresql.dmp'
EXE = Path(os.environ.get('PG_RESTORE', BASE.parent / 'postgresql/pgsql/bin/pg_restore.exe'))

Q = PRIOR / 'ppb36' / 'analysis'
CLOCK = 'EXPOSURE.md'
N = p.N


def rows(table, keys):
    with subprocess.Popen(
        [str(EXE), '--data-only', '-t', table, '-f', '-', str(DB)], stdout=subprocess.PIPE, bufsize=2**20
    ) as process:
        ready = end = False
        n = 0
        width = max(keys) + 1
        for line in process.stdout:
            if not ready:
                if line.startswith(b'COPY '):
                    header = line.decode().split('(')[1].split(')')[0].split(', ')
                    assert all(header[j] == k for j, k in keys.items())
                    ready = True
                continue
            if end:
                continue
            if line.startswith(b'\\.'):
                end = True
                continue
            n += 1
            yield line.split(b'\t', width)
        assert ready and end and process.wait() == 0
    print('Checked', table, n, flush=True)


def mask(indices):
    out = np.zeros(N, dtype=bool)
    out[indices] = True
    return out


def load():
    info = p.checked(p.s.D / 'training.json', p.HISTORY)
    inp = p.checked(p.s.SOURCE / 'inputs.json', PAYLOAD)
    assert info['file'] == p.s.PINS[p.s.D / 'training.npz']
    assert inp['packet'] == p.s.PINS[p.s.SOURCE / 'public.npz']

    def check(path):
        return p.pin(path, info['inputs'][path.relative_to(BASE.parent).as_posix()])

    check(DB)
    if EXE == BASE.parent / 'postgresql/pgsql/bin/pg_restore.exe':
        check(EXE)
    with np.load(p.pin(p.s.SOURCE / 'public.npz', inp['packet'])) as z:
        index, guard, no_fp = z['q'], z['guard'], z['no_fp']
    with np.load(p.pin(Q / 'input.npz', MATRIX)) as z:
        parent = z['parent'][index]
        np.testing.assert_array_equal(z['q'][index], index)
        assert (parent != b'').all()
        fp = np.maximum.reduce([z[k][index] for k in ('C', 'B', 'P23', 'broad')])
        np.testing.assert_array_equal(fp < 1.0, no_fp)
    mol = pd.read_table(p.pin(Q / 'common/molecules.tsv', MOLECULES))
    np.testing.assert_array_equal(mol.q, index)
    assert (
        mol[['new34', 'new35', 'clean', 'clean35']].all().all() and not mol[['known34', 'expanded_match']].any().any()
    )
    np.testing.assert_array_equal(mol.clean_no_fp, no_fp)
    with np.load(p.pin(Q / 'truth.npz', ALIAS)) as z:
        # Use only the original molecule registration, without opening either target label vector.
        alias = z['d_to_q']
        ix = np.flatnonzero(np.isin(alias, index))
        registry = np.fromiter((int(k.removeprefix('CHEMBL')) for k in z['drugs'][ix]), dtype='i4')
        query = np.searchsorted(index, alias[ix])
        assert mask(query).all() and len(query) == 108071
    with np.load(p.pin(p.s.D / 'training.npz', info['file'])) as z:
        d = z['records'][:, [0, 5, 6, 7]]
    with np.load(check(PRIOR / 'hcb/D/index.npz')) as z:
        identities = z['lig']
    used = np.unique(d[:, 0])
    assert len(used) == 323810 and len(identities) == 862077
    with np.load(check(PRIOR / 'hcb/where_D.npz')) as z:
        loc = z['loc']
    with np.load(check(PRIOR / 'breadth/table.npz')) as z:
        bank = z['m']
        key = z['key'][np.maximum(loc, 0)].copy()
    extra = np.flatnonzero(loc < 0)
    ext = -1 - loc[extra]
    sources = inp['sources']
    assert len(np.unique(ext // 8192)) == len(sources) == 17
    for part in np.unique(ext // 8192):
        path = PRIOR / 'hcb/extra' / f'{part * 8192:07d}.npz'
        select = ext // 8192 == part
        with np.load(p.pin(path, sources[path.name])) as z:
            key[extra[select]] = z['key'][ext[select] % 8192]
    np.testing.assert_array_equal(np.isin(parent, key), guard)
    assert not np.isin(parent, key[used]).any()
    assert guard.sum() == 6 and (~no_fp).sum() == 96
    card = p.checked(Q / 'assays/release.json', EXTRACT)
    assert card['subset'] == ASSAY
    frame = pd.read_table(p.pin(Q / 'assays/public.tsv.gz', ASSAY), usecols=['record', 'assay', 'doc', 'q'])
    frame = frame[frame.q.isin(index)].copy()
    frame['q'] = np.searchsorted(index, frame.q)
    assert frame.record.is_unique and len(frame) == 80777
    return parent, guard, no_fp, registry, query, d, identities, used, key, bank, frame


def earlier(frame, registry, identities):
    universe = 5000000
    chem = np.zeros(universe, 'i4')
    parent = np.arange(universe, dtype='i4')
    active = parent.copy()
    for r in rows('molecule_dictionary', {0: 'molregno', 2: 'chembl_id'}):
        chem[int(r[0])] = int(r[2].removeprefix(b'CHEMBL'))
    for r in rows('molecule_hierarchy', {0: 'molregno', 1: 'parent_molregno', 2: 'active_molregno'}):
        i = int(r[0])
        if r[1].isdigit():
            parent[i] = int(r[1])
        if r[2].rstrip().isdigit():
            active[i] = int(r[2])
    maximum = max(chem.max(), registry.max(), identities.max())
    assert maximum < 20000000
    lookup = np.zeros(maximum + 1, 'i4')
    idx = np.flatnonzero(chem)
    lookup[chem[idx]] = idx
    assert not (lookup[identities] == 0).any()
    np.testing.assert_array_equal(chem[lookup[identities]], identities)
    docs = set(frame.doc.unique())
    assays = set(frame.assay.unique())
    ids = set(str(k).encode() for k in frame.record)
    all_docs = set()
    all_assays = set()
    old = {}
    for r in rows('docs', {0: 'doc_id'}):
        i = int(r[0])
        if i in docs:
            all_docs.add(i)
    for r in rows('assays', {0: 'assay_id'}):
        i = int(r[0])
        if i in assays:
            all_assays.add(i)
    for r in rows('activities', {0: 'activity_id', 1: 'assay_id', 2: 'doc_id', 4: 'molregno'}):
        if r[0] in ids:
            old[int(r[0])] = (int(r[1]), int(r[2]) if r[2].isdigit() else -1, int(r[4]) if r[4].isdigit() else 0)
    return parent, active, lookup[registry], lookup[identities], all_docs, all_assays, old


def expand(m, par, act):
    assert not m[0]
    for _ in range(10):
        v = m.copy()
        v[par[m]] = True
        v[act[m]] = True
        v |= v[par] | v[act]
        assert not v[0]
        if np.array_equal(m, v):
            return v
        m = v
    raise AssertionError('unexpected alias chain')


def build():
    parent, guard, no_fp, registry, query, d, identities, used, key, bank, frame = load()
    par, act, arch_id, report_id, docs, assays, old = earlier(frame, registry, identities)
    qo = frame.q.to_numpy()
    matched = frame[frame.record.isin(old)]
    earlier_reports = np.array([old[r] for r in matched.record], dtype='i4')
    unchanged = int(((matched.assay == earlier_reports[:, 0]) & (matched.doc == earlier_reports[:, 1])).sum())
    assert len(matched) == len(old)
    seen = np.zeros(len(par), dtype=bool)
    seen[arch_id] = True
    seen[earlier_reports[:, 2]] = True
    seen[0] = False
    with np.load(p.pin(PRIOR / 'c34/mapping.npz', MAPPING)) as z:
        keys = z['key']
    exact = np.isin(keys, parent)
    seen |= exact
    seen = expand(seen, par, act)
    doc_match = np.isin(d[:, 1], frame.doc)
    test_match = np.isin(d[:, 2], frame.assay)
    record_match = np.isin(d[:, 3], frame.record)
    linked = doc_match | test_match | record_match
    seen[report_id[d[linked, 0]]] = True
    seen = expand(seen, par, act)
    # Include parent aliases of all reporter molecules marked above.
    marked = seen[report_id] | np.isin(key, parent)
    for _ in range(10):
        marked |= np.isin(key, np.unique(key[marked]))
        seen[report_id[marked]] = True
        seen = expand(seen, par, act)
        if np.all(marked[seen[report_id]]):
            break
        marked |= seen[report_id]
    assert marked[seen[report_id]].all()
    drop = marked[d[:, 0]]
    assert drop[linked].all() and not np.isin(d[~drop, 0], d[drop, 0]).any()
    assert not np.isin(d[~drop, 1], frame.doc).any() and not np.isin(d[~drop, 2], frame.assay).any()
    assert not np.isin(d[~drop, 3], frame.record).any()
    mask_doc = mask(qo[frame.doc.isin(d[:, 1])])
    mask_rec = mask(qo[frame.record.isin(d[:, 3])])
    mask_assay = mask(qo[frame.assay.isin(d[:, 2])])
    raw_doc = mask(qo[frame.doc.isin(docs)])
    raw_assay = mask(qo[frame.assay.isin(assays)])
    raw_rec = mask(matched.q.to_numpy())
    raw_registry = mask(query[arch_id > 0])
    raw_key = np.isin(parent, keys[exact])

    # Spill to equivalent parent keys among the H1 receivers.
    def aliases(m):
        return np.isin(parent, parent[m])

    trained = mask_doc | mask_rec | mask_assay | guard | mask(query[np.isin(registry, identities[used])])
    earlier_any = raw_doc | raw_assay | raw_rec | raw_registry | raw_key
    at_risk = aliases(earlier_any | trained | ~no_fp)
    clean = ~at_risk
    assert clean.any() and (clean <= no_fp).all()
    screens = dict(
        guard=guard,
        fp=~no_fp,
        trained_doc=mask_doc,
        trained_record=mask_rec,
        trained_assay=mask_assay,
        registered=raw_registry,
        old_key=raw_key,
        older_doc=raw_doc,
        older_assay=raw_assay,
        older_record=raw_rec,
        relevant_training=aliases(trained),
        prior_source=aliases(earlier_any | trained),
        strict=clean,
    )
    table = [
        dict(mask=name, count=int(v.sum()), n=N, distinct_parent=int(np.unique(parent[v]).size))
        for name, v in screens.items()
    ]
    values = dict(
        inherited=int(guard.sum()),
        fingerprint=int((~no_fp).sum()),
        submitted=N,
        registry=len(registry),
        distinct_parents=len(np.unique(parent)),
        external_records=len(frame),
        external_docs=frame.doc.nunique(),
        external_assays=frame.assay.nunique(),
        older_records=len(matched),
        unchanged=unchanged,
        older_documents=len(docs),
        older_assays=len(assays),
        earlier_identities=int(np.sum(arch_id > 0)),
        response_identities=int(np.isin(registry, identities[used]).sum()),
        direct_identity=int(np.isin(registry, identities).sum()),
        earlier_parent=int(raw_key.sum()),
        response_parent=int(np.isin(parent, key[used]).sum()),
        in_broad_by_registry=int(np.isin(arch_id, bank).sum()),
        matched_response_documents=len(np.intersect1d(d[:, 1], frame.doc)),
        matched_response_assays=len(np.intersect1d(d[:, 2], frame.assay)),
        matched_response_activities=len(np.intersect1d(d[:, 3], frame.record)),
        training=len(d),
        excluded_reports=int(drop.sum()),
        training_ligands=len(used),
        excluded_ligands=int(marked[used].sum()),
        remaining_ligands=int((~marked[used]).sum()),
        strict_molecules=int(clean.sum()),
    )
    return dict(**screens, drop=drop), table, [values]


def issue(dest):
    assert __debug__ and not dest.exists()
    masks, table, scope = build()
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest / 'filters.npz', **masks)
    p.tab(dest / 'masks.tsv', table)
    p.tab(dest / 'scope.tsv', scope)
    receipt = dict(
        outcomes=False,
        competitors=False,
        masks={k: p.sig(v) for k, v in masks.items()},
        program=p.sha(Path(__file__)),
        protocol=p.sha(p.HERE / CLOCK),
        source=p.HISTORY,
        screen=PAYLOAD,
        extract=EXTRACT,
        files={k: p.sha(dest / k) for k in ('masks.tsv', 'scope.tsv', 'filters.npz')},
    )
    (dest / 'identity.json').write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + '\n', encoding='utf8', newline='\n'
    )
    print('Identity check complete', p.sha(dest / 'identity.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, required=True)
    issue(cli.parse_args().out)
