"""Quantify numerical sensitivity on the full technical role after a verified replay."""
import sys
import numpy as np
import admit20 as c
import paired_assess20 as bench
from revised_reader20 import HERE,API,KEYS

OLD='676e3f936b33d5cc9305f32a255e61c84d91b09dda1d30c6b1778216b72447df'
ROOT=HERE.parent/'complete'
def load(name,digest):
    h=c.note(name/'replay.json',digest)
    assert h['operator']==API
    z=c.read(c.pin(name/'replay.npz',h['output']))
    assert h['fields']=={k:c.sig(v)for k,v in z.items()}
    return h,z
def report(stamp):
    if (ROOT/'numerical.json').exists():raise FileExistsError('duplicate')
    old,y=load(HERE,OLD);h,z=load(ROOT,stamp)
    if h['assessment']or h['base']!=OLD or old['labels']:raise ValueError('version')
    c.eq(z['q'],y['q']);c.eq(z['use'],y['historical__use'])
    q=z['q'].astype('i8')
    if len(q)!=4581 or np.any(np.diff(q)<=0)or 15874 in q:raise ValueError('complete role only')
    b=bench.bank()
    if np.any(b.fold[q]!=0):raise ValueError('role')
    a={k:bench.values(b,q,z[k])for k in KEYS}
    v={k:bench.values(b,q,y['historical__'+k])for k in KEYS}
    checks=[]
    for k in KEYS:
        r=bench.compare(b,q,a[k],v[k],k,'previous_'+k,'full_technical_change')
        assert r['changed']==h['drift'][k]['lists'] and r['membership']==h['drift'][k]['memberships']
        checks.append(r)
        n=bench.compare(b,q,a[k],a['initial'],k,'initial','full_technical_check')
        checks.append(n)
        c.log('NUMERICAL EFFECTS',k,round(r['ap'],7),round(r['ap_delta'],7),round(n['ap_delta'],7),
               n['active_delta'],n['weak_delta'],n['first_delta'])
    data=bench.table(ROOT/'engineering.tsv',checks)
    digest=c.save(ROOT/'numerical.json',dict(basis=stamp,comparison=OLD,table=data,
           source=c.code(('complete_census20.py','paired_assess20.py','admit20.py','revised_reader20.py')),
           technical=True,selection=False,roles=len(q),positive=int((b.n[q]>0).sum())))
    c.log('NUMERICAL CHANGE',digest)
if __name__=='__main__':report(sys.argv[1])

