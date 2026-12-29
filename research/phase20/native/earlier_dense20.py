"""Issue every direct role-zero-through-three earlier forecast from raw SMILES.

Accept no nomination list, scores, precomputed input fingerprints or receiver
labels. The final comparator reads the previously issued orders and sign
forecasts only after the four independently issued panels are on disk.
"""
import sys
import os
import json
from pathlib import Path
import time
import numpy as np
from contract20 import check,sha,durable,need

RELEASE='e3abb731e0a04ef9'
LABEL='nEraIssueD/'+RELEASE+'/344064.pbs-8'
SOURCE='9b855732368c27a7ad745877d6604c98841f73746ab18785aeb8cd5bed2426d7'
PACKAGE='2e7a65ffc200f18bbc5ab08940b9d1b7ba72785ec1feb71b88d1df003b1ba313'


def issue():
    start=time.monotonic()
    base=Path(os.environ['XX'])
    source=base/'releases'/RELEASE
    inventory=source/'SHA256SUMS'
    need(sha(inventory)[:16]==RELEASE,'Wrong source inventory')
    for item in inventory.read_text().splitlines():
        sig,name=item.split('  ',1)
        need(not Path(name).is_absolute() and '..'not in Path(name).parts,'Suspicious member')
        check(source/name,sig)
    sys.path[:0]=[str(source/'native'),str(Path(os.environ['LAST'])/'source/src')]
    from earlier_inputs20 import aliases,earlier,FOLDS,N,START,PRIOR
    from earlier_live20 import Earlier,representation,hash_rows
    from carrier_live20 import COLUMNS,NAMES
    from carrier20 import c,destination
    from threadpoolctl import threadpool_limits
    location=base/'results/native'/LABEL
    output=destination()
    path=Path(os.environ['XVIII'])/'inputs/fixed/prior_earlier.npz'
    with np.load(check(path,PRIOR))as z:
        safe=z['clean']
        rows=np.flatnonzero(safe)
        words=z['sm'][rows].astype('U')
        fold=z['fold'][rows]
        cohorts=[z[k][rows]for k in ('groups','cluster')]
    with np.load(aliases())as z:
        np.testing.assert_array_equal(z['safe'][START:],safe)
        np.testing.assert_array_equal(z['fold'][rows+START],fold)
    with np.load(earlier())as z:
        q=z['q']
        np.testing.assert_array_equal(q,rows+START)
        np.testing.assert_array_equal(fold,z['fold'])
    need(len(q)==N==3518 and len(safe)-N==14 and
         tuple(np.bincount(fold))==FOLDS,'Incorrect eligibility')
    fp=representation(words.tolist())
    cohorts.append(hash_rows(np.ascontiguousarray(fp[:,0])))
    previous={}
    with threadpool_limits(limits=1,user_api='blas'):
        live=Earlier(location/'deployment',PACKAGE,c.THREADS)
        for role in range(4):
            mask=fold==role
            need(not any(np.isin(v[mask],v[~mask]).any() for v in cohorts),
                 'Cross-role molecule or study')
            clear=safe[rows[mask]]
            text=words[mask].tolist()
            ranking,p=live.predict(text,clear,role=role,top=10,chunk=77)
            need(tuple(ranking)==COLUMNS and set(p)=={k+'_'+j for k in NAMES for j in ('list','sign')},
                 'Unknown output schema')
            z=dict(q=q[mask],fold=fold[mask],eligible=live.eligible,smiles=words[mask],fp=fp[mask],
                   clear=clear,**ranking,**{k:v.astype('f')for k,v in p.items()})
            need(all(np.isfinite(v).all()for v in p.values()),'Invalid logit')
            for k in ranking:
                a=ranking[k]
                need(a.shape==(FOLDS[role],10)and np.isin(a,live.eligible).all()and
                     np.all(np.diff(np.sort(a,1))>0),'Invalid receptor order')
            path=output/(str(role)+'.npz')
            with path.open('xb')as stream:np.savez(stream,**z)
            prev=dict(columns={k:c.sig(v)for k,v in z.items()},role=role,rows=len(text),packet=sha(path))
            durable(output/(str(role)+'.json'),prev)
            previous[str(role)]=prev
            c.log('Earlier raw issue',role,len(text),prev['packet'])
            del p,z,ranking
    # Use the archived output exclusively for checking these sealed predictions.
    registered=json.loads(check(location/'summary.json',SOURCE).read_text())
    need(registered['model']==PACKAGE and registered['labels']==0 and
         registered['roster']==c.sig(q) and registered['direct_sources']==c.sig(fp),
         'Changed earlier exercise')
    total=0
    for key,names in [('direct',COLUMNS),('sign',NAMES)]:
        with np.load(check(location/(key+'.npz'),registered['outputs'][key]))as z:
            np.testing.assert_array_equal(z['q'],q)
            np.testing.assert_array_equal(z['eligible'],live.eligible)
            for i in range(4):
                idx=fold==i
                with np.load(check(output/(str(i)+'.npz'),previous[str(i)]['packet']))as f:
                    for k in names:
                        a=f[k if key=='direct'else k+'_sign']
                        np.testing.assert_array_equal(z[k][idx],a)
                        total+=a.size
    doc=dict(blocks=previous,clock='early',raw=True,labels=False,fit=False,
             source=SOURCE,package=PACKAGE,service=RELEASE,query_fields=['sm','fold','cluster','groups','clean'],
             omissions=list(range(4)),rows=N,excluded=14,targets=len(live.eligible),
             exact_checks=total,program=sha(__file__),duration=time.monotonic()-start)
    durable(output/'summary.json',doc)
    c.log('Earlier direct',total,sha(output/'summary.json'))


if __name__=='__main__':
    issue()
