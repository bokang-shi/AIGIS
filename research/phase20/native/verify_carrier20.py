"""Check the issued raw Independent tables without reading any assay records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'evidence'
SUMMARY='2725c67aeef9a41c3af571c2ac086f20462485986062ead637c6af263773c7dc'
COUNTS=('n','positive_n','mixed_n','groups','reported_active','reported_weak',
        'active1','weak1','unmeasured1','active10','weak10','unmeasured10',
        'covered_queries','reachable')


def digest(path):
    data=path.read_bytes().replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()


def verify(folder,prefix):
    if not __debug__:
        raise RuntimeError('Activate Python assertions')
    def packet(name):
        return folder/(prefix+name)
    f=packet('summary.json')
    assert digest(f)==SUMMARY
    setup=json.loads(f.read_text())
    assert setup['alerts']==[14,1] and setup['panels']==[3518,18323]
    assert setup['coordinates']==2117 and setup['top']==10
    assert not any(setup[k] for k in ('receiver_fitting','external_validation','alternate_input'))
    table={}
    for kind,pin in setup['tables'].items():
        f=packet(kind+'.tsv')
        assert digest(f)==pin
        with f.open(encoding='utf8')as stream:
            table[kind]=list(csv.DictReader(stream,delimiter='\t'))
    direct={(r['clock'],r['method']):r for r in table['metrics']}
    assert len(direct)==len(table['metrics'])==39
    assert len(table['folds'])==156 and len(table['paired'])==126
    for r in table['metrics']+table['folds']:
        for k in (1,10):
            assert k*int(r['n'])==sum(int(r[p+str(k)])for p in ('active','weak','unmeasured'))
        den=int(r['positive_n'])
        assert 0<den<=int(r['n']) and 0<=int(r['mixed_n'])<=den
        assert math.isclose(float(r['map10'])*den,float(r['ap_sum']),abs_tol=1e-9)
        assert math.isclose(float(r['hit1'])*den,int(r['active1']),abs_tol=1e-9)
    def sums(r,parts):
        for k in COUNTS:
            assert int(r[k])==sum(int(p[k])for p in parts),(k,r['clock'],r['method'])
        assert math.isclose(float(r['ap_sum']),sum(float(p['ap_sum'])for p in parts),abs_tol=1e-9)
    for (clock,name),r in direct.items():
        parts=[x for x in table['folds']if x['clock']==clock and x['method']==name]
        assert sorted(x['role']for x in parts)==list('0123')
        sums(r,parts)
        if clock=='pooled':
            sums(r,[direct[c,name]for c in ('early','late')])
    for p in table['paired']:
        if p['metric']=='ap':
            c=p['clock']
            delta=float(direct[c,p['method']]['map10'])-float(direct[c,p['reference']]['map10'])
            assert math.isclose(delta,float(p['mean']),abs_tol=1e-12)
    return {k:float(direct['pooled',k]['map10'])for k in ('assigned','permuted','mixture','shuffled_mixture')}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--issued-folder',type=Path)
    arg=parser.parse_args()
    print(verify(arg.issued_folder,'')if arg.issued_folder else verify(ROOT,'raw_clean_'))

