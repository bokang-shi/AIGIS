"""Audit published aggregate ablations without private molecules or fitted weights."""
import csv
import io
import json
from pathlib import Path
from verify_chemical20 import pin, equal

HERE = Path(__file__).resolve().parent
ROOT = HERE/'evidence'
SEALED = '80fccd815d2a0894a3fba9f3a042eab58defdb1cb01488469883e9396085babe'
QUERY = '19249164d9b66eafb6c5ba6fd61a96555b993f09979c5f9e8b8cd359b4f88fd3'
PROBE = '6d9249e913da934ebc995cf51ed0d3137c17c246374e187ba9534ab2a817ce93'
CODES = dict(retained='DPMUVA', direct='DDDDDD', annotated='DPPPPD', permuted='DMMMMD',
             assay='DAAAAA', aligned='DPPUUA', shuffled='DMMVVA')


def check():
    if not __debug__:
        raise RuntimeError('Enable assertions to verify this package')
    def read(name, signature):
        return json.loads(pin(ROOT/f'axis_{name}.json', signature))
    note = read('summary', SEALED)
    issued = read('issued', note['issued'])
    fit = read('fit', issued['fit'])
    models = read('models', fit['manifest'])
    old = json.loads(pin(ROOT/'kernel_summary.json', note['previous']))
    assert (note['scope'],note['role_count'],note['alerts']) == (18323,4,1)
    assert not any(issued[k] for k in ('legacy','labels','earlier'))
    assert not any(fit[k] for k in ('legacy','measurement_fields'))
    assert (fit['roles'],fit['omitted_together']) == (4,2)
    assert fit['arms'] == issued['channels'] == CODES
    assert note['packet'] == issued['written'] and note['receipt'] == issued['sealed']
    assert note['fit'] == issued['fit'] and note['weights'] == issued['weights'] == fit['manifest']
    assert note['plan'] == issued['plan'] == fit['plan'] == models['plan']
    assert models['dataset'] == fit['reference'] and models['meta'] == issued['activation']
    assert issued['previous'] == old['issued'] and note['parity'] == issued['reproduction']
    assert issued['reproduction'] == dict(changed={'retained':0, 'retained96':0}, offers=0,
                                         different_logits=0, maximum_gap=0.0)
    for path, signature in [('chemical_axis_read20.py',note['script']), ('KERNEL_ABLATION.md',note['plan']),
                            ('chemical_axis_issue20.py',issued['script']), ('chemical_projection20.py',issued['service']),
                            ('chemical_axes20.py',issued['activation']), ('chemical_refit20.py',models['learner'])]:
        pin(HERE/path,signature)
    methods = {key+suffix for key in CODES for suffix in ('','96')}
    for key, code in CODES.items():
        assert set(models['models'][key]) == {'0','1','2','3'}
        assert models['schema'][key]['code'] == code
        assert models['schema'][key]['restricted'] == 6 - len(set(code))
    assert issued['keys']['offers_retained'] == issued['keys']['offers_aligned']
    assert len(issued['keys']) == 3+4*len(CODES)
    assert sum(row['approved'] for row in issued['fields'].values()) == note['scope']
    for k,row in issued['fields'].items():
        assert int(k) == row['k'] and row['examples'] == 4
        assert set(row['nominees']) == set(row['scores']) == set(CODES)
        assert set(row['answers']) == methods
    for name, sha, count in [('probe', PROBE, 64), ('query', QUERY, 18323)]:
        r = read(name,sha)
        assert not r['biology'] and not r['labels']
        assert r['archives'] == ['broad.npy','library.npz','measured.npy']
        assert r['fields'] == ['address','eligible','primary','ptr','roles','target']
        assert r['original'] == issued['raw']
        assert r['n'] == count == sum(t['rows'] for t in r['role'].values())
        assert r['exact'] == count*2117*9 == sum(t['verified'] for t in r['role'].values())
        if count == note['scope']:
            for k, field in issued['fields'].items():
                assert r['role'][k]['rows'] == field['approved']
        pin(HERE/'local_only20.py',r['implementation'])
        pin(HERE/'local_audit20.py',r['script'])
    tables={name:list(csv.DictReader(io.StringIO(pin(ROOT/('axis_'+name+'.tsv'),key)),delimiter='\t'))
            for name,key in note['tables'].items()}
    observed={}
    expected={'late':(18323,14631,6119)}
    def value(r,key):return float(r[key] or 0)
    for section in ['metrics','folds','subsets']:
        for row in tables[section]:
            n,pos,both=[int(row[x])for x in ['n','positive_n','mixed_n']]
            assert 0<=both<=pos<=n
            equal(row['ap_sum'],value(row,'map10')*pos)
            equal(row['active1'],value(row,'hit1')*pos)
            for r in ['1','10']:
                equal(sum(int(row[x+r])for x in ['active','weak','unmeasured']),n*int(r))
            if section=='metrics':
                id_=(row['clock'],row['method'])
                assert id_ not in observed and expected[row['clock']]==(n,pos,both)
                observed[id_]=row
    assert len(observed)==len(note['methods'])==14
    for (clock,name),row in observed.items():
        parts=[item for item in tables['folds']if(item['clock'],item['method'])==(clock,name)]
        assert sorted([int(p['role'])for p in parts])==list(range(4))
        for key in ['n','positive_n','mixed_n','reported_active','reported_weak','active1','active10',
                   'weak1','weak10','ap_sum','covered_queries']:
            equal(sum(value(x,key)for x in parts),row[key])
        for key,den in [('recall','positive_n'),('pair_preference','mixed_n')]:
            equal(sum(value(x,key)*value(x,den)for x in parts),value(row,key)*value(row,den))
    for r in tables['paired']:
        a,b=(observed[r['clock'],r[key]]for key in ['method','reference'])
        col=dict(ap='map10',a1='active1',w1='weak1',a10='active10',w10='weak10',pref='pair_preference')[r['metric']]
        scale=1 if r['metric'] in ('ap','pref')else int(a['n'])
        equal((value(a,col)-value(b,col))/scale,r['mean'])
        assert value(r,'low')<=value(r,'mean')<=value(r,'high')
        assert int(a['active1'])-int(b['active1'])==sum(int(r[key])for key in ['weak_to_active','unknown_to_active'])-sum(
                 int(r[key])for key in ['active_to_weak','active_to_unknown'])
    assert len(tables['paired']) == 162
    assert len(tables['movement']) == 27
    expected_pairs = set()
    for r in tables['movement']:
        a,b = (observed['late',r[key]] for key in ['method','reference'])
        expected_pairs.add((a['method'], b['method']))
        for side in ['gained','lost']:
            for label in ['active','weak','unknown']:
                for suffix in ['','1']:
                    assert 0 <= int(r[f'{side}_exclusive_{label}{suffix}']) <= int(r[f'{side}_total_{label}{suffix}'])
        gained = lost = 0
        for label,column in [('active','active10'),('weak','weak10'),('unknown','unmeasured10')]:
            gain,loss = (int(r[f'{k}_total_{label}']) for k in ['gained','lost'])
            assert gain-loss == int(a[column])-int(b[column])
            gained += gain
            lost += loss
        assert gained == lost
    assert len(expected_pairs) == 27
    assert set((v['method'],v['reference']) for v in tables['paired']) == expected_pairs
    for k in methods:
        assert (k,k+'96') in expected_pairs or k.endswith('96')
        summary = observed['late', k]
        rows = [r for r in tables['pool'] if r['arm']==k]
        assert len(rows)==5 and set(r['role'] for r in rows)=={'0','1','2','3','all'}
        for r in rows:
            f = summary if r['role']=='all' else next(v for v in tables['folds']
                         if v['role']==r['role'] and v['method']==k)
            assert int(r['queries']) == int(f['n']) and int(r['positive_n']) == int(f['positive_n'])
            for lab in ['active','weak']:
                assert int(f[lab+'10']) <= int(r['offered_'+lab]) <= int(f['reported_'+lab])
            assert value(r,'upper_ap') >= value(f,'map10')
    previous = list(csv.DictReader(io.StringIO(pin(ROOT/'kernel_metrics.tsv',old['tables']['metrics'])),
                                   delimiter='\t'))
    for suffix in ['', '96']:
        ref = next(v for v in previous if v['clock']=='late' and v['method']=='assigned'+suffix)
        row = observed['late','retained'+suffix]
        assert all(v==ref[k] for k,v in row.items() if k!='method')
    print('Checked 28 fitted models, 14 rankings and 162 paired comparisons.')
    for name in CODES:
        row = observed['late',name]
        print(name,*(row[k] for k in ['map10','active1','weak1','active10','weak10']))


if __name__ == '__main__':
    check()
