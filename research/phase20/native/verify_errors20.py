"""Reconcile public aggregate tables with their checksums and paired arithmetic."""
from pathlib import Path
from collections import defaultdict
import hashlib,csv,json,io,math

HERE=Path(__file__).resolve().parent
ROOT=HERE/'evidence'
SEALED='790811d226b9d9a4266eccc510e9a8f80b0844afc0824494d945be7fa384848d'
LIVE='d67cf9b57a9a6fde708e5d8f805f445b14fcddde608a9b12a6aa91076cd6eb95'
RAW='1886b427c23496a1824061c466e0d75a09c4fd58b7190fd5e162d6039de97db2'
INDEX='84ee8a3b824cd8a7efe34400a3e7675969a6c79b4a175255abbaa90bd96f65d7'


def pin(file,key):
    data=file.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(data).hexdigest()!=key:raise ValueError('Inconsistent '+file.name)
    return data.decode('utf8')


def equal(x,y):
    if not math.isclose(float(x),float(y),rel_tol=2e-12,abs_tol=2e-12):
        raise ValueError('Disagreement in numerator or denominator')


def check():
    if not __debug__:raise RuntimeError('Verification requires assertions')
    note=json.loads(pin(ROOT/'error_summary.json',SEALED))
    service=json.loads(pin(ROOT/'error_service.json',INDEX))
    raw=json.loads(pin(ROOT/'error_rerun.json',RAW))
    primary=json.loads(pin(ROOT/'error_fields.json',LIVE))
    assert raw['comparison']==primary['comparison']==note['issued']
    assert raw['checked']==primary['checked']==3168 and primary['margins']==6912
    assert primary['vetoed']==raw['vetoed']==2
    assert service['signature']==note['weights'] and service['mode']=='mean'
    for file,key in service['source_lf'].items():pin(HERE/file,key)
    assert primary['service']==service['source_lf']['error_fields20.py']
    assert raw['service']==service['source_lf']['error_live20.py']
    assert sum(len(x)for x in service['weights'].values())==26
    pin(HERE/'RESIDUAL_PLAN.md',note['plan'])
    pin(HERE/'error_results20.py',note['script'])
    tables={name:list(csv.DictReader(io.StringIO(pin(ROOT/('error_'+name+'.tsv'),key)),delimiter='\t'))
            for name,key in note['tables'].items()}
    observed={}
    expected={'late':(18323,14631,6119),'pooled':(21841,18149,6480)}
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
    assert len(observed)==2*len(note['methods'])==32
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
    for row in tables['extension']:
        equal(row['entries'],sum(int(row[k+'_entered'])for k in ['active','weak','unknown']))
        equal(row['entries'],sum(int(row['lost_'+k])for k in ['active','weak','unknown']))
        if row['subset']=='all'and row['arm']!='rate':
            a,b=(observed['late',row['arm']+suffix]for suffix in['','96'])
            for lab in ['active','weak']:
                equal(value(a,lab+'10')-value(b,lab+'10'),value(row,lab+'_entered')-value(row,'lost_'+lab))
    print('Checked',len(observed),'methods by cohort and',len(tables['paired']),'paired contrasts.')
    for clock in ('late','pooled'):
        print(clock,*(k+'='+observed[clock,k]['map10'] for k in ['assigned','rotated','count','protein']))


if __name__=='__main__':check()

