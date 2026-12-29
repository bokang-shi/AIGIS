"""Joint performance, calibrated active return and retained active–weak preference."""
from pathlib import Path
import os,sys,json
import numpy as np
import crossed22 as c
from assessment22 import score,write,observations
from io22 import sha,log,note,load,provenance
from combined22 import TREES,JOINT

def layout(series,mode):
    packets=[];pins=[]
    for k in range(4):
        p=c.BASE/series/f'{k}_{mode}.json'
        r=json.loads(p.read_text())
        assert not any(r['checks'].values())and r['layout']==mode and r['role']==k
        assert not r['labels'] and r['contacts']==JOINT and r['molecular']==TREES
        d=load(p.with_suffix('.npz'),r['packet'])
        packets.append(d);pins.append(sha(p))
    axis=packets[0]['axis']
    assert all(set(d)==set(packets[0])and np.array_equal(d['axis'],axis)for d in packets)
    q=np.concatenate([d['q'] for d in packets])
    ix=np.argsort(q)
    np.testing.assert_array_equal(q[ix],np.delete(np.arange(18324),15874))
    data={name:np.concatenate([d[name]for d in packets])[ix]for name in packets[0]if name not in ('axis','q')}
    return q[ix],axis,data,pins

def run(series,dest):
    folder=c.BASE/dest;folder.mkdir(parents=True,exist_ok=True)
    panels={m:layout(series,m)for m in c.LAYOUTS}
    q,axis,original,pins=panels['official']
    issued=note(folder/'issued.json',dict(**provenance(__file__),source=series,omissions={m:x[-1]for m,x in panels.items()},
                 labels=False,contacts=JOINT,molecular=TREES))
    raw,scorer,earlier,ref=observations(q,axis)
    np.testing.assert_array_equal(original['origin'],ref)
    tables={k:[]for k in ['metrics','folds','subsets','paired']}
    for mode,(query,eligible,methods,signature)in panels.items():
        np.testing.assert_array_equal(q,query);np.testing.assert_array_equal(axis,eligible)
        for label,orders in methods.items():
            if '__'not in label:np.testing.assert_array_equal(orders,original[label])
        values=score(methods,raw,scorer,earlier,axis,'late',baseline='main__origin',
                     extra=('origin','negative__origin','no_conflict__origin'))
        for tab,rows in zip(tables,values):tables[tab].extend(dict(layout=mode,**r)for r in rows)
        for group in ['independent','joint']:
            good=[r for r in values[0] if ('__'in r['method'])==(group=='joint')]
            for r in sorted(good,key=lambda r:-r['map10'])[:3]:
                log(mode,group,r['method'],r['map10'],r['active1'],r['weak1'],r['active10'],r['weak10'])
    digests={k:write(folder,k,rows) for k,rows in tables.items()}
    log('READOUT',note(folder/'summary.json',dict(**provenance(__file__),issued=issued,source=series,tables=digests)))
if __name__=='__main__':run(*sys.argv[1:])
