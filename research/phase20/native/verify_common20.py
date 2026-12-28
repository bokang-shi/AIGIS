"""Reconcile the label-free support restrictions with the paired readout."""
import csv
import io
import json
from verify_axis20 import HERE, ROOT, SEALED, pin, equal, check as verify_ablation

COMMON = '29484a2bb7439d3e215e5d68e4741057f5bf9c7c5430a92f9303a4016d00fe21'


def table(name, digest):
    values = pin(ROOT/f'axis_{name}.tsv', digest)
    return list(csv.DictReader(io.StringIO(values), delimiter='\t'))


def index(rows, columns):
    val = {tuple(row[k] for k in columns):row for row in rows}
    assert len(val) == len(rows)
    return val


def check():
    verify_ablation()
    initial = json.loads(pin(ROOT/'axis_summary.json',SEALED))
    r = json.loads(pin(ROOT/'axis_common_summary.json',COMMON))
    locked = json.loads(pin(ROOT/'axis_common_locked.json',r['locked']))
    assert r['all_shared'] and r['exploratory'] and not r['retrained']
    assert not locked['retrained'] and locked['previous'] == r['previous'] == SEALED
    assert locked['original'] == r['original'] == initial['issued']
    assert locked['script'] == r['script']
    pin(HERE/'chemical_common20.py',r['script'])
    earlier = index(table('metrics',initial['tables']['metrics']), ('method',))
    files = {k:table('common_'+k,key) for k,key in r['tables'].items()}
    tags = ('method','reference')
    rows = index(files['summary_rows'], tags+('kind','side'))
    contrasts = index(files['decomposition'], tags+('kind','metric'))
    assert len(rows) == 60 and len(contrasts) == 300
    assert len(files['scope']) == len(locked['tests']) == r['tests'] == 10
    assert len({v['roster'] for v in locked['tests']}) == 1
    for row, seal in zip(files['scope'],locked['tests']):
        assert row == {k:str(v) for k,v in seal['controls'].items()}
        pair = row['method'],row['reference']
        assert 10 <= int(row['minimum']) <= float(row['median']) <= int(row['maximum']) <= int(row['width'])
        assert r['distinct'] == int(row['allowed']) == int(row['queries']) == 18323
        for side,arm in zip(('after','before'),pair):
            assert int(row[side+'_tie_leader']) == 0
            for key,v in rows[pair+('full',side)].items():
                if key not in ['method','reference','kind','side']:
                    assert earlier[arm,][key]==v
        for name, key in dict(ap='map10',a1='active1',w1='weak1',a10='active10',w10='weak10',
                              pref='pair_preference').items():
            denom = dict(ap=14631,pref=6119).get(name,18323)
            v = {}
            for k in ('full','common','number','availability','ties'):
                item = contrasts[pair+(k,name)]
                assert int(item['n']) == denom
                v[k] = float(item['mean'])
                assert float(item['low'])<=v[k]<=float(item['high'])
                equal(float(item['total'])/denom,v[k])
                if k in ('full','common','number'):
                    a,b = (float(rows[pair+(k,side)][key]) for side in ('after','before'))
                    equal(v[k], (a-b)/(1 if name in ('ap','pref') else denom))
            equal(v['full'],v['common']+v['availability'])
            equal(v['common'],v['number']+v['ties'])
            if row['width']=='112':
                equal(v['ties'],0)
                if name=='a1':
                    equal(v['availability'],0)
    print('Reconciled all 10 shared-support tests, 60 overview rows and 300 paired effects.')


if __name__=='__main__':
    check()
