"""Probability-sampled assay incidence and activity retrieval cohorts.

Sampled absences are unreported, never measured weak interactions. Each
historical receiver contributes all recorded contacts in its debut year and
a fixed sampling design for the remaining receptor catalogue. Draws are
uniform within disjoint nominee strata with exact inclusion weights.
"""
from receptor_open22 import *
from concurrent.futures import ThreadPoolExecutor
CUTS=((0,3,2),(3,11,2),(11,32,2),(32,S,4))
SEED=115603
def specification():
    return {key:sha(Path(__file__).with_name(key))for key in
       ('receptor_cohort22.py','receptor_open22.py','receptor_scan22.py','receptor_scan22.cpp',
        'receptor_rank22.py','receptor_top22.py','prospect_input22.py')}
def summary(x):
    n=len(x)
    v=levels(x.astype('f'))
    return np.stack([v.max(1),v.mean(1),v.std(1),v[:,0]],axis=1)
def design(x,prior,position,pool):
    # The same inputs exist for any unseen query-target pair. Position
    # is 32 if absent, preserving the information available at issue.
    raw=x.astype('f2').astype('f')
    a=raw[:,0];w=raw[:,1]
    source=levels(raw[:,None])[:,0]
    maximum,average,std,lead=np.moveaxis(pool,1,0)
    diff=source-maximum
    select=[0,1,2,3,4,10,11,12,13,14,20,21,22,23,24,25,26,30,32,34,37,43]
    form=np.column_stack([a,w,(a-w)[:,select],np.maximum(a,w)[:,select],prior,source,
         diff,(source-average)/(.023+std),source-lead,maximum,average,std,position,
         (position<3),(position<11),(position<32)])
    form=form.clip(-30000.,30000.).astype('f2')
    assert np.isfinite(form).all()
    return form
def draw(f,r,d,rng):
    observed=f.observed
    q=np.searchsorted(f.index,d.i[observed]).astype('i4')
    t=d.t[observed].astype('i4');y=d.y[observed].astype('i1')
    EQ(f.index[q],d.i[observed])
    assert (d.year[observed]==f.year).all()
    assert len(q)==len(np.unique(q.astype('i8')*S+t))and np.abs(y).min()==1
    n=len(f.index)
    batch=[(q,t,y,np.ones(len(q),'f'))]
    for left in range(0,n,512):
        ix=np.arange(left,min(n,left+512));k=len(ix)
        z=r.ids[ix].astype('i4')
        rows=np.arange(k)[:,None]
        offered=np.zeros((k,S),bool)
        offered[rows,z]=True
        available=np.ones((k,S),bool)
        c=(q>=left)&(q<left+k)
        available[q[c]-left,t[c]]=False
        for first,last,size in CUTS:
            if first<32:
                targets=z[:,first:last]
                take=available[rows,targets]
            else:
                targets=np.broadcast_to(np.arange(S),(k,S))
                take=available&~offered
            values=rng.random(take.shape,dtype=np.float32)
            choices=np.argpartition(np.where(take,values,2.),size-1,axis=1)[:,:size]
            mask=take[rows,choices]
            a,b=np.nonzero(mask)
            query=ix[a];target=targets[a,choices[a,b]]
            total=take.sum(1)
            EQ(mask.sum(1),np.minimum(size,total))
            weight=(total[a]/np.minimum(size,total[a])).astype('f')
            batch.append((query,target,np.zeros(len(a),'i1'),weight))
    q,t,out,weight=[np.concatenate([k[j]for k in batch])for j in range(4)]
    order=np.argsort(q.astype('i8')*S+t,kind='stable')
    q=q[order].astype('i4');t=t[order].astype('i4')
    assert np.all(np.diff(q.astype('i8')*S+t)>0)
    pos=out[order];w=weight[order]
    assert (w[pos!=0]==1.).all()and(w>=1.).all()
    np.testing.assert_allclose(np.bincount(q,weights=w),S,rtol=0.,atol=.0001)
    EQ(t[pos!=0],d.t[observed]);EQ(pos[pos!=0],d.y[observed])
    return q,t,pos,w
def collect(engine,d,v,year,record0,home,temp,check):
    f=frame(d,year);h=historical(d,f)
    z=source(d,v,year)
    rng=np.random.default_rng(SEED+year)
    q,t,y,w=draw(f,z,d,rng)
    request=NS(idx=f.index[q].astype('i4'),t=t)
    values=bridge(engine,h,request)
    match=z.ids[q]==t[:,None];found=match.any(1);rank=np.where(found,match.argmax(1),32)
    EQ(values[found].astype('f2'),z.measurements[q[found],rank[found]])
    own=snapshot(check,d,year,'measure')
    EQ(q[y!=0],own.q);EQ(t[y!=0],own.t)
    EQ(values[y!=0].astype('f2'),own.x.astype('f2'))
    pool=summary(z.measurements)
    pieces=[]
    for first in range(0,len(q),30720):
        ib=slice(first,first+30720)
        pieces.append(design(values[ib],z.prior[t[ib]],rank[ib],pool[q[ib]]))
    x=np.vstack(pieces)
    assert np.isfinite(x).all()
    data0=dict(x=x,sign=y,receiver=q,target=t,position=rank.astype('i1'),weight=w)
    path=temp/f'{year}.npz'
    atomic(path,lambda f:np.savez(f,**data0))
    token=home/f'{year}.json'
    record(token,dict(protocol=record0,year=year,case=own.source,frame=f.control,
         earlier=h.proof,screen=v.receipt,sample=len(y),reported=int((y!=0).sum()),
         outside=int(((y!=0)&(~found)).sum()),observations=int(w.astype('f8').sum()),
         shape=x.shape,packet=sha(path),bytes=path.stat().st_size,
         fields={key:digest(value)for key,value in data0.items()}))
    log('records',year,len(y),x.shape[1],int((y!=0).sum()),sha(token))
    return sha(token)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--years',nargs='+',type=int,default=list(range(START,FUTURE)))
    p.add_argument('--workers',type=int,default=4)
    cfg=p.parse_args()
    assert all(START<=k<FUTURE for k in cfg.years)
    torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(exist_ok=True,parents=True)
    d=registered();check=universe(d);refs,pins=frames(d)
    threads=int(os.environ['THREADS'])
    engine=prepare(d,temp,threads//cfg.workers)
    spec=home/'sampling.json'
    record(spec,dict(algorithm=specification(),donor=d.pin,source=PIN,exposures=pins,
        seed=SEED,strata=CUTS,solver=engine.proof,years=cfg.years,sample_system='stratified simple random sampling without replacement'))
    protocol=sha(spec)
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=cfg.workers)as pool:
        tasks={str(year):pool.submit(collect,engine,d,refs[year],year,protocol,home,temp,check)for year in cfg.years}
        references={k:v.result()for k,v in tasks.items()}
    ledger=home/'cohort.json'
    record(ledger,dict(procedure=protocol,receipts=references,release=os.environ['REL'],job=os.environ['PBS_JOBID']))
    log('complete',sha(ledger))
if __name__=='__main__':run()
