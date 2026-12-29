"""Rebuild historical signs under a moving administrative cutoff.

Identity and target eligibility are held fixed. Within this roster, later
contradictions are unavailable at each issue date. Training and historical
donor signs and molecular exemplars are reconstructed from the original
time-eligible rows. No new external compounds or reserved labels are used.
"""
from receptor_open22 import *
from concurrent.futures import ThreadPoolExecutor
def reopen_rows(d):
    source=Path(os.environ['XVIII'])/'inputs/fixed'
    keys=('lig','t','doc','y','year','px','source','e')
    x=data(source/'direction18.npz',PROFILE,['eligible']+['assay_'+k for k in keys])
    y=data(source/'series_wide.npz',FILTER,['temporal_keep','broad_index','identity_group','scaffold_group','scaffold_available'])
    EQ(np.flatnonzero(x['eligible']),d.axis)
    def ids(u):
        ix=np.searchsorted(y['broad_index'],u)
        EQ(y['broad_index'][ix],u);return y['identity_group'][ix]
    roster=ids(d.representative)
    assert len(roster)==d.n and np.all(np.diff(roster)>0)
    use=y['temporal_keep']&x['eligible'][x['assay_t']]
    assert use.sum()==835271
    event=np.flatnonzero(use);lig=x['assay_lig'][event];group=ids(lig)
    site=np.searchsorted(roster,group).clip(max=d.n-1)
    ok=roster[site]==group
    event=event[ok];site=site[ok]
    ligand,target,doc,sign,year,dose,origin,endpoint=[x['assay_'+k][event]for k in keys]
    t=np.searchsorted(d.axis,target);EQ(d.axis[t],target)
    key=site.astype('i8')*S+t
    order=np.lexsort((ligand,doc,year,key))
    first=np.lexsort((ligand,doc,year,site))
    idx=first[np.r_[0,np.flatnonzero(np.diff(site[first]))+1]]
    EQ(site[idx],np.arange(d.n))
    debut=year[idx]
    assert (debut<=d.debut).all()
    chosen=ligand[idx]
    ranks=np.searchsorted(y['broad_index'],chosen)
    support=y['scaffold_group'][ranks]
    active=y['scaffold_available'][ranks]
    p=Path(os.environ['WORK'])/'phase17/input/measured.npy';assert sha(p)==LIGAND
    fp=np.load(p,mmap_mode='r')
    alt=fp[chosen]
    original=fp[d.representative]
    changed=(chosen!=d.representative)
    differences=np.any(alt!=original,axis=(1,2))
    tab=NS(i=site.astype('i4'),t=t.astype('i2'),n=d.n,year=year.astype('i2'),document=doc,
        source=origin,endpoint=endpoint,px=np.nan_to_num((dose-6.35)/1.35,nan=0.).clip(-3.,3.).astype('f'),
        y=2*sign.astype('i1')-1,observed=np.isfinite(dose),pin=d.pin,order=order,
        key=key,disposition=event,available=active,group=support,chosen=chosen,debut=debut)
    complete=resolve(tab,np.ones_like(tab.y,bool))
    for name in ('i','t','year','document','px','y','observed','source','endpoint'):EQ(getattr(tab,name)[complete],getattr(d,name))
    d.fp[:d.n]=alt
    tab.registration=dict(rows=len(tab.i),excluded=int((~ok).sum()),ids=d.n,retained=digest(event),selection=digest(complete),
         changed_identity_dates=int((d.debut!=debut).sum()),changed_exemplars=int(changed.sum()),changed_fingerprints=int(differences.sum()),
         identities=digest(roster),representatives=digest(chosen),debut=digest(debut),fingerprints=digest(alt))
    return tab
def resolve(bank,valid):
    idx=bank.order[valid[bank.order]]
    if len(idx)==0:return idx
    start=np.r_[0,np.flatnonzero(np.diff(bank.key[idx]))+1]
    assert (bank.year[idx[start]]==np.minimum.reduceat(bank.year[idx],start)).all()
    y=bank.y[idx]
    ok=np.minimum.reduceat(y,start)==np.maximum.reduceat(y,start)
    return idx[start[ok]]
def dated(d,b,year,policy,engine,window):
    # Whenever a ligand has an earlier raw assay, its original retrospective
    # date of debut is ambiguous. It is omitted from this training period.
    keep=(b.debut==year)
    if year<window:keep&=policy
    valid=(b.year==year)&keep[b.i]
    records=resolve(b,valid)
    if year==window:
        f=frame(d,year)
        if window==END:
            q,t=contacts(d,NS(date=year,info=f),'measure')
            ix=f.index[q]
            label=np.zeros(len(ix),'i1')
            direct=(b.debut[f.index]==year)
        else:
            q,t=contacts(d,NS(date=year),'measure')
            ix=f.index[q]
            label=np.zeros(len(ix),'i1')
            direct=np.ones(len(f.index),bool)
        receivers=f.index
    else:
        ix=b.i[records];t=b.t[records].astype('i4')
        receivers,q=np.unique(ix,return_inverse=True);q=q.ravel().astype('i4')
        direct=np.ones(len(receivers),bool)
        label=b.y[records]
    allow=policy.copy();allow[receivers[receivers<d.n]]=False
    historical0=resolve(b,(b.year<year)&allow[b.i])
    compact=historical0
    donors=np.unique(b.i[compact])
    assert len(np.intersect1d(donors,receivers))==0
    if year<window:
        assert np.intersect1d(b.document[compact],b.document[records]).size==0
    assert b.year[compact].max()<year
    control=dict(year=year,records=len(compact),earliest=int(b.year[compact].min()),latest=int(b.year[compact].max()),
        donors=len(donors),receivers=len(receivers),receipt=digest(compact),input=digest(receivers),basis=digest(t),
        direct_scope=int(direct.sum()),prior_ambiguities=int((~direct).sum()),measured=int(np.count_nonzero(label)))
    f=NS(year=year,history=compact,index=receivers,donors=donors,control=control)
    full=census(b,f);h=historical(b,f)
    r=NS(idx=np.ascontiguousarray(ix,dtype='i4'),t=t)
    raw=bridge(engine,h,r).astype('f2').astype('f')
    prior=full.prior[t]
    n=np.bincount(q)
    vectors=dict(broad=basis(raw,prior,'full'),contacts=basis(raw,prior,'contacts'),prior=prior)
    assert n.sum()==len(raw)==len(label)
    table={name:digest(v)for name,v in vectors.items()}
    profile=dict(control=control,temporary=full.info,history=h.proof,signs=digest(label),
            observations=len(q),projection=table,contacts=digest(q),features=h.proof['auxiliary'])
    log('records',year,len(compact),len(q),len(receivers))
    return NS(table=vectors,weights=1./n[q]**.45,label=label,position=q,target=t,qualified=direct,
               profile=profile)
def fit_one(examples,query,name,path,threads):
    root=path/name;root.mkdir(exist_ok=True)
    values=[NS(one=NS(data=x.table[name],response=(x.label>0).astype('f'),weight={'broad':x.weights}))for x in examples]
    model,h=train(values,'broad',threads,root)
    output=model.predict(query.table[name],raw_score=True,num_threads=threads).astype('f')
    return output,h
def run():
    p=argparse.ArgumentParser()
    p.add_argument('year',type=int,choices=[END,FUTURE]);p.add_argument('condition',choices=['normal','framework'])
    cfg=p.parse_args();torch.set_num_threads(1)
    home,temp=folder(os.environ['UNIT'])
    for root in (home,temp):root.mkdir(exist_ok=True,parents=True)
    d=registered();b=reopen_rows(d)
    fold=frame(d,cfg.year)
    keep=np.ones(d.n,bool)
    incident=dict()
    if cfg.year==END:
        earlier=resolve(b,b.year<END)
        prior=np.unique(b.i[earlier])
        delayed=fold.index[b.debut[fold.index]<END]
        incident=dict(current_donors=len(prior),canonical_donors=len(fold.donors),
          current_history=len(earlier),canonical_history=len(fold.history),
          history_removed=int(len(earlier)-len(fold.history)),ambiguous_debuts=len(delayed),
          ambiguous_active=int(np.isin(d.i[fold.observed][d.y[fold.observed]>0],delayed).sum()),
          ambiguous_weak=int(np.isin(d.i[fold.observed][d.y[fold.observed]<0],delayed).sum()))
    if cfg.condition=='framework':
        assert cfg.year==END
        held=fold.index[b.available[fold.index]]
        blockade=np.unique(b.group[held])
        omitted=np.isin(b.group,blockade)&b.available
        keep[omitted]=False
        assert not np.intersect1d(b.group[keep&b.available],blockade).size
        incident.update(covered=len(held),blocked_scaffolds=len(blockade),omitted=int(omitted.sum()))
    keep[fold.index[fold.index<d.n]]=False
    threads=int(os.environ['THREADS']);slots=4
    engine=prepare(d,temp,threads//slots)
    initial=dict(register=d.pin,history=b.registration,condition=cfg.condition,cutoff=cfg.year-1,
        supervision=list(range(START,cfg.year)),marker=digest(keep),retained=int(keep.sum()),incident=incident,
        code={name:sha(Path(__file__).with_name(name))for name in
        ('receptor_clocks22.py','receptor_signature22.py','receptor_scan22.py','receptor_scan22.cpp',
         'prospect_input22.py','prospect_material22.py')},engine=engine.proof,labels_used=0)
    log('eligibility',incident)
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=slots)as pool:
        jobs={str(year):pool.submit(dated,d,b,year,keep,engine,cfg.year)for year in range(START,cfg.year+1)}
        packets={key:job.result()for key,job in jobs.items()}
    card=home/'protocol.json'
    record(card,dict(assumptions=initial,samples={k:v.profile for k,v in packets.items()}))
    test=packets.pop(str(cfg.year))
    assert (test.label==0).all()and all(np.all(np.abs(z.label)==1)for z in packets.values())
    training=list(packets.values());models={}
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=3)as pool:
        futures={key:pool.submit(fit_one,training,test,key,home,threads//3)for key in test.table}
        scores={key:f.result()for key,f in futures.items()}
    body=dict(rows=test.position,target=test.target,eligible=test.qualified)
    for key,(u,h)in scores.items():
        body[key]=u;models[key]=h
    assert all(np.isfinite(v).all()for v in body.values())
    issue=home/'contacts.npz';atomic(issue,lambda f:np.savez_compressed(f,**body))
    seal=home/'blind.json'
    record(seal,dict(protocol=sha(card),training=models,year=cfg.year,values=sha(issue),
         signatures={k:digest(x)for k,x in body.items()},job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('issued',sha(seal),cfg.year,cfg.condition)
if __name__=='__main__':run()
