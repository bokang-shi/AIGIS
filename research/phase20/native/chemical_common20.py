"""Post-issue diagnostic of shared-offer ranking versus access to different offers.

Restrict both arms to the same candidate identities, keeping the frozen margin
for each. If fewer than ten shared candidates remain, omit that row equally
from both the paired full comparison and both common comparisons. Never fill
a missing score. The diagnostic cannot nominate an extra target for release.
"""
import sys,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import chemical_axis_read20 as audited
from chemical_axis_read20 import io,service,demand,sha,sig,old

SOURCE='nAxisIssue/6831dbd67c576069/346348.pbs-8'
PIN='ba08779c3347fc52e3d79e589420ea6c035b18ccb453ebe78c6458164e02e7dc'
READ='nAxisRead/855d76f98f0367a8/346394.pbs-8'
PRIOR='80fccd815d2a0894a3fba9f3a042eab58defdb1cb01488469883e9396085babe'
MATCHES=[('annotated','permuted'),('aligned','shuffled'),('retained','direct'),
         ('retained','aligned'),('aligned','assay')]
PAIRS=[(a,b,w)for a,b in MATCHES for w in (112,96)]


def shared(a,b,w,values,pools,orders):
    left,right=[arm+('96'if w==96 else '')for arm in (a,b)]
    def mask(g,h):
        v=np.zeros((len(pools[g]),2637),bool)
        row=np.arange(len(v))[:,None]
        v[row,pools[h]]=True
        return v[row,pools[g]]
    m,n=mask(left,right),mask(right,left)
    count=m.sum(1)
    valid=count>=10
    np.testing.assert_array_equal(count,n.sum(1))
    demand(valid.any(),'No comparable cases')
    def rank(key,col,present):
        t=pools[key][valid]
        score=np.where(present[valid],values[col][valid,:w],-np.inf)
        usual=np.take_along_axis(t,service.select(score),1)
        j=np.argsort(t,axis=1)
        ordered=np.take_along_axis(t,j,1)
        v=np.take_along_axis(score,j,1)
        canonical=np.take_along_axis(ordered,service.select(v),1)
        for selected in (usual,canonical):
            available=np.where(present[valid],t,-1)
            # The selected ten must be in the intersection regardless of ties.
            keep=np.zeros((len(t),2638),bool)
            row=np.arange(len(t))[:,None]
            keep[row,available]=True
            demand(keep[row,selected].all()and (selected>=0).all(),'Unsupported target')
        return dict(full=orders[key][valid],common=usual,number=canonical)
    after=rank(left,a,m);before=rank(right,b,n)
    controls=dict(method=left,reference=right,width=w,queries=len(valid),allowed=int(valid.sum()),
        minimum=int(count.min()),median=float(np.median(count)),mean=float(count.mean()),maximum=int(count.max()))
    both=dict(after=after,before=before)
    for side,result in both.items():
        for name,comparison in [('tie','number'),('restriction','full')]:
            moved=result['common']!=result[comparison]
            controls[side+'_'+name]=int(moved.any(1).sum())
            controls[side+'_'+name+'_leader']=int(moved[:,0].sum())
    record=dict(controls=controls,roster=sig(np.flatnonzero(valid)),
                hashes={side:{tag:sig(v)for tag,v in ranks.items()}for side,ranks in both.items()})
    return controls,record,np.flatnonzero(valid),after,before


def main():
    root=io.directory(io.HOME/io.token())
    history=io.note(io.HOME/READ/'summary.json',PRIOR)
    demand(history['issued']==PIN and history['script']==sha(audited.__file__),'Study mismatch')
    meta,q,fold,axis,orders,pools=audited.receipt(SOURCE,PIN)
    with np.load(io.HOME/SOURCE/'orders.npz',allow_pickle=False)as z:
        values={a:z['logits_'+a]for a in audited.axes.AXES}
    demand(all(np.isfinite(z).all() and sig(z)==meta['keys']['logits_'+a]for a,z in values.items()),
           'Missing candidate logits')
    threads=int(os.environ['THREADS'])
    with ThreadPoolExecutor(max_workers=min(6,threads))as pool:
        parts=list(pool.map(lambda x:shared(*x,values,pools,orders),PAIRS))
    stamp=io.save(root/'locked.json',dict(script=sha(__file__),original=PIN,previous=PRIOR,
                 tests=[x[1]for x in parts],retrained=False))
    print('Common offers locked',stamp,flush=True)
    e=old.import_prior()
    data,scorer,_,_,_,_=e.previous.forecasts(io.ROOT,e.LATE,e.LATE_DIGEST)
    # The frozen scorer installs its own release on the first forecasts call.
    from carrier_eval20 import interval
    demand(interval is scorer.compare.__globals__["interval"],"Different interval calculator")
    np.testing.assert_array_equal(data['q'][:len(q)],q)
    np.testing.assert_array_equal(data['fold'][:len(q)],fold)
    def paired(test):
        controls,_,row,after,before=test
        pop=scorer.population(data,row,axis)
        result=[]
        obs=[]
        labels=dict(method=controls['method'],reference=controls['reference'])
        evidence={}
        for key in ('full','common','number'):
            x,y=after[key],before[key]
            f=scorer.measures(pop,x);g=scorer.measures(pop,y)
            for tag,t in [('after',f),('before',g)]:
                obs.append(dict(**labels,kind=key,side=tag,**scorer.summary(pop,t,np.ones(len(row),bool))))
            evidence[key]={r:f[r]-g[r]for r in ('ap','pref','a1','a10','w1','w10')}
        for r in evidence['full']:
            full,common,number=[evidence[k][r] for k in ['full','common','number']]
            mask=pop.n>0 if r=='ap' else (pop.n>0)&(pop.w>0)if r=='pref' else np.ones(len(row),bool)
            for label,x in [('full',full),('common',common),('number',number),
                            ('availability',full-common),('ties',common-number)]:
                item=interval(x[mask],pop.g[mask])
                result.append(dict(**labels,kind=label,metric=r,n=int(mask.sum()),total=float(x[mask].sum()),**item))
        return obs,result
    with ThreadPoolExecutor(max_workers=min(threads,len(PAIRS)))as pool:
        calculations=list(pool.map(paired,parts))
    tables={key:scorer.write(root,key,items) for key,items in
       [('scope',[p[0]for p in parts]),('summary_rows',[line for obs,_ in calculations for line in obs]),
        ('decomposition',[line for _,rows in calculations for line in rows])]}
    summary=dict(script=sha(__file__),locked=stamp,tables=tables,original=PIN,previous=PRIOR,
       distinct=len(q),tests=len(parts),all_shared=all(p[0]['allowed']==len(q)for p in parts),
       exploratory=True,retrained=False)
    print('Common diagnostic',io.save(root/'summary.json',summary),flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main()
