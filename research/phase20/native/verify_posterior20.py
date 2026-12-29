"""Check aggregate target accounting across raw independent studies."""
from pathlib import Path
import csv,json,math,hashlib
from verify_carrier20 import digest,verify as control,COUNTS,ROOT

SRC=Path(__file__).resolve().parent
LATE='b97eacb8b3a12caec049450b02b15dfffe410200044454d737971a8282a7026d'
DIRECT='8d6d9d2e1ea89feb7dac472678b42c436e09307f1a0038c0835cc67860e84eb9'
TEST='e78521d195c6dc134f1a0b246f4a3a2cb4804e00263449afeb93305f37303229'


def checked(name,signature):
    f=ROOT/name
    assert digest(f)==signature
    return json.loads(f.read_text(encoding='utf8'))


def components(row,parts):
    assert int(row['n'])>0 and int(row['positive_n'])>0
    for k in COUNTS:
        assert int(row[k])==sum(int(p[k])for p in parts),(row['method'],k)
    assert math.isclose(float(row['ap_sum']),sum(float(z['ap_sum'])for z in parts),abs_tol=1.e-8)


def inspect(prefix,stamp):
    report=checked(prefix+'summary.json',stamp)
    tables={}
    for key,h in report['tables'].items():
        f=ROOT/(prefix+key+'.tsv')
        assert digest(f)==h
        with f.open(encoding='utf8')as fd:
            tables[key]=list(csv.DictReader(fd,delimiter='\t'))
    for r in tables['metrics']+tables['folds']:
        n=int(r['n'])
        d=int(r['positive_n'])
        assert 0<d<=n and 0<=int(r['mixed_n'])<=d
        for k in ('1','10'):
            assert n*int(k)==sum(int(r[v+k])for v in ('active','weak','unmeasured'))
        assert math.isclose(float(r['map10'])*d,float(r['ap_sum']),abs_tol=1.e-8)
        assert math.isclose(float(r['hit1'])*d,int(r['active1']),abs_tol=1.e-8)
    frames={(r['clock'],r['method']):r for r in tables['metrics']}
    assert len(frames)==len(tables['metrics'])
    assert len(tables['folds'])==4*len(frames)
    for (clock,name),r in frames.items():
        roles=[x for x in tables['folds']if x['clock']==clock and x['method']==name]
        assert sorted(x['role']for x in roles)==list('0123')
        components(r,roles)
    for row in tables['paired']:
        if row['metric']!='ap':continue
        a=frames[row['clock'],row['method']]
        b=frames[row['clock'],row['reference']]
        gap=float(a['map10'])-float(b['map10'])
        assert abs(float(row['mean'])-gap)<1.e-11
        assert float(row['low'])<=gap+1.e-11 and gap-1.e-11<=float(row['high'])
    return frames,report


def later():
    if not __debug__:raise RuntimeError('Assertions required')
    control(ROOT,'raw_clean_')
    records={(z['clock'],z['method']):z for z in csv.DictReader(
        (ROOT/'raw_clean_metrics.tsv').read_text(encoding='utf8').splitlines(),delimiter='\t')}
    service=checked('solo_direct.json',DIRECT)
    test=checked('solo_raw.json',TEST)
    frames,report=inspect('solo_',LATE)
    assert len(frames)==50 and report['active']==18149 and report['alerts']==15
    assert report['raw']==test['parent']==DIRECT and report['packet']==service['packet']
    assert service['checked']==183230 and service['eligible']==2117
    assert service['service']==test['implementation']==digest(SRC/'posterior_one20.py')
    assert service['plan']==digest(SRC/'POSTERIOR_PLAN.md')
    assert service['worker']==digest(SRC/'posterior_issue20.py')
    assert report['worker']==digest(SRC/'posterior_scores20.py')
    assert test['test']==digest(SRC/'posterior_probe20.py')
    assert test['confirmed']==1760 and test['blocked_count']==2 and test['rows']==16
    assert test['checks']=={'one':110,'reverse':1760,'duplicate':3520}
    assert not any(service[x]for x in ('fitted','sender','labels','old_proposals'))
    assert report['compared']==sum(records[k]==v for k,v in frames.items()if k in records)==26
    for name in report['rules']:
        components(frames['pooled',name],[frames['late',name],records['early','assigned']])
    for name in ['consensus','protein']:
        components(frames['pooled',name+'_earlier_mix'],[frames['late',name],records['early','mixture']])
    return records,frames


if __name__=='__main__':
    _,rows=later()
    print('Verified 50 aggregate rows, 200 fold rows and 26 earlier references')
    print({key:float(rows[key,'protein']['map10'])for key in ('late','pooled')})
