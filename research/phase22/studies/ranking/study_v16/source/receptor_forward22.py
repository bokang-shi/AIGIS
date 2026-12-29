"""Prepare matching calendar and scaffold-excluded historical cohorts.

Freeze training and all donor families at the end of 2022. Apply the same
fit once to 2023 first reports and again to later eligible development
queries. Within a fixed curated catalogue, earlier conflicting records
are filtered independently at each forecast year. The earlier-censored
historical features are regenerated under each scaffold condition.
"""
from receptor_cohort22 import *
from receptor_clocks22 import reopen_rows,resolve
from prospect_oppose22 import series
TIMELINE={'A':(2012,2013,2014,2015,2016),'B':(2017,2018),'C':(2019,2020),'D':(2021,2022)}
CUTOFF=2023
def basis_info():
    return {**specification(),**{key:sha(Path(__file__).with_name(key))for key in
       ('receptor_forward22.py','receptor_clocks22.py','prospect_oppose22.py','receptor_gate22.py')}}
def choose(d,b,mask):
    hold=frame(d,END).index
    # The historical scaffold mask covers the combined original query
    # clocks. Include its blocked frameworks even when the original
    # representative differs from the first raw molecular record.
    allowed=series(d)
    fresh=hold[b.available[hold]]
    master=hold[d.available[hold]]
    historical=np.flatnonzero(d.available&~allowed)
    exclude=np.unique(np.r_[b.group[fresh],d.group[master],d.group[historical]])
    keep=np.ones(d.n,bool);keep[hold]=False
    if mask=='isolated':
        keep&=allowed&~(b.available&np.isin(b.group,exclude))&~(d.available&np.isin(d.group,exclude))
        assert np.intersect1d(b.group[keep&b.available],exclude).size==0
        assert np.intersect1d(d.group[keep&d.available],exclude).size==0
        assert not (keep&~allowed).any()
    else:assert mask=='dated'
    assert not keep[hold].any()
    note=dict(setting=mask,labels=0,roster=d.pin,raw=b.registration,through=CUTOFF-1,
         first_count=len(hold),first_rows=digest(hold),first_assigned=len(fresh),eligible=int(keep.sum()),
         kept=digest(keep),known_donors=int((keep&b.available).sum()),debut_effect=int((b.debut[hold]<CUTOFF).sum()),
         later=digest(d.q),existing_mask=digest(allowed),blocked_frameworks=len(exclude),excluded=digest(exclude))
    return keep,note
def year_basis(d,b,allow,year,project=False):
    # A later evaluation source does not move the training or donor cutoff.
    clock=CUTOFF if project else year
    if project:
        assert year in (END,FUTURE)
        receivers=frame(d,year).index;records=np.empty(0,'i8')
    else:
        assert year<CUTOFF
        initial=(b.debut==year)&allow
        records=resolve(b,(b.year==year)&initial[b.i])
        receivers=np.unique(b.i[records])
        assert allow[receivers].all()
    earlier=resolve(b,(b.year<clock)&allow[b.i])
    donors=np.unique(b.i[earlier])
    assert np.intersect1d(receivers,donors).size==0
    assert not np.intersect1d(b.document[records],b.document[earlier]).size
    assert b.year[earlier].max()<clock
    control=dict(clock=clock,year=year,train=not project,exposures=len(records),history=len(earlier),
        size=len(receivers),sources=len(donors),last=int(b.year[earlier].max()),receiver=digest(receivers),
        voters=digest(donors),query_signs=digest(records),prior=digest(earlier))
    f=NS(index=receivers,history=earlier,donors=donors,observed=records,year=clock,control=control)
    return f,historical(b,f),census(b,f)
def report_year(d,b,allow,year,engine,batch,home,temp,group):
    f,h,prior=year_basis(d,b,allow,year)
    n=len(f.index);labels=np.arange(S,dtype='i4')
    ids=np.full((n,32),-1,'i2');state=np.empty((n,32,2,46),'f2')
    started=time.monotonic()
    # Generate the probability strata before looking up case labels.
    for cursor in range(0,n,batch):
        cut=slice(cursor,min(n,cursor+batch));query=f.index[cut]
        request=NS(idx=np.repeat(query,S).astype('i4'),t=np.tile(labels,len(query)))
        raw=bridge(engine,h,request)
        a,x,_,_=shortlist(raw.reshape(len(query),S,2,46))
        ids[cut]=a;state[cut]=x.astype('f2')
        if cursor%(batch*15)==0:log('candidates',year,cursor,n,round(time.monotonic()-started,2))
        del raw,x
    assert ids.min()>=0 and ids.max()<S
    menus=NS(ids=ids)
    q,t,y,w=draw(f,menus,b,np.random.default_rng(SEED+year))
    pool=summary(state)
    addresses=NS(idx=f.index[q].astype('i4'),t=t)
    values=bridge(engine,h,addresses)
    shared=ids[q]==t[:,None];covered=shared.any(1)
    rank=np.where(covered,shared.argmax(1),32)
    EQ(values[covered].astype('f2'),state[q[covered],rank[covered]])
    pieces=[]
    for left in range(0,len(q),30720):
        sl=slice(left,left+30720)
        pieces.append(design(values[sl],prior.prior[t[sl]],rank[sl],pool[q[sl]]))
    x=np.vstack(pieces)
    assert x.shape==(len(q),202)and np.isfinite(x).all()
    bundle=dict(x=x,receiver=q,target=t,sign=y,weight=w,position=rank.astype('i1'))
    path=temp/f'{year}.npz'
    atomic(path,lambda stream:np.savez(stream,**bundle))
    report=home/f'{year}.json'
    record(report,dict(study=group,timeline=f.control,cutoff=h.proof,census=prior.info,calendar=year,
       cases=int((y!=0).sum()),sample=len(q),outside=int(((y!=0)&(~covered)).sum()),nominations=digest(ids),
       fields={k:digest(v)for k,v in bundle.items()},bytes=path.stat().st_size,output=sha(path),elapsed=time.monotonic()-started))
    log('records',year,len(q),sha(report),round(time.monotonic()-started,2))
    return sha(report)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('policy',choices=['dated','isolated']);p.add_argument('group',choices=list(TIMELINE))
    p.add_argument('--batch',type=int,default=512)
    c=p.parse_args()
    torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(exist_ok=True,parents=True)
    d=registered();b=reopen_rows(d);allow,mask=choose(d,b,c.policy)
    engine=prepare(d,temp,int(os.environ['THREADS']))
    key=home/'plan.json'
    record(key,dict(scope=mask,operator=basis_info(),sampling=CUTS,seed=SEED,engine=engine.proof,
         config=vars(c),release=os.environ['REL'],job=os.environ['PBS_JOBID']))
    protocol=sha(key);ledger={}
    with threadpool_limits(limits=1,user_api='blas'):
        for year in TIMELINE[c.group]:
            ledger[str(year)]=report_year(d,b,allow,year,engine,c.batch,home,temp,protocol)
    verdict=home/'snapshot.json'
    record(verdict,dict(condition=protocol,years=ledger))
    log('completed',sha(verdict),c.policy,c.group)
if __name__=='__main__':run()
