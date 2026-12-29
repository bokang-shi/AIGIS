"""Combine nested held-role profiles and annual exhaustive receptor screens.

The new proposals are drawn by the historical learner. Six new nominees
are available for every query even if all 26 existing targets are present
in the annual panel. The two learning paths meet at signal values only.
Only other chemistry groups can supervise a receiving role.
"""
from corroborate_pressure22 import *
import receptor_signature22 as lig
import receptor_rank22 as search
from receptor_assess22 import issued
from receptor_evaluation22 import PINS_EXACT
import torch
EXTRA=6
def proof():
    names=['receptor_merge22.py','receptor_signature22.py','receptor_assess22.py',
        'receptor_rank22.py','corroborate_fit22.py','corroborate_pressure22.py']
    return {key:sha(Path(__file__).with_name(key))for key in names}
def archive(d,name,threads):
    bank=lig.universe(d)
    raw=lig.snapshot(bank,d,lig.FUTURE,'ranking')
    y=issued(d,name,lig.FUTURE)
    registered0,receipts=search.frames(d)
    assert y.reference['runs']==receipts
    z=search.source(d,registered0[lig.FUTURE],lig.FUTURE)
    EQ(z.ids,y.ids)
    source,pin=PINS_EXACT['full']
    base,_=folder(source)
    registry=base/'forecast.json';assert sha(registry)==pin
    ledger=json.loads(registry.read_bytes())
    inputs=ledger['inputs']
    assert inputs['program']==sha(Path(lig.__file__))and inputs['evidence']==lig.sources()
    assert inputs['source']==lig.PIN and inputs['roster']==d.pin
    path=base/'2024';header=path/'ranking.json'
    assert sha(header)==ledger['studies']['2024_ranking']
    note=json.loads(header.read_bytes())
    assert note['history']==raw.source and note['scope']=='ranking'and note['clock']==lig.FUTURE
    panel=data(path/'ranking.npz',note['output'],note['fields'])
    for field,h in note['fields'].items():assert digest(panel[field])==h
    EQ(panel['rows'],raw.q);EQ(panel['target'],raw.t)
    ticket=path/'study.json';assert sha(ticket)==note['design']
    cfg=json.loads(ticket.read_bytes());assert cfg['query_signs']==0 and cfg['cut']==2023
    assert cfg['settings']==inputs
    # Evaluate the same pair of learned likelihoods on the additional
    # proposals. Verify identical raw features and forecasts at overlaps.
    idx=np.repeat(np.arange(N,dtype='i4'),y.ids.shape[1]);t=y.ids.ravel().astype('i4')
    assert len(idx)==len(t)
    ids=raw.q.astype('i8')*S+raw.t
    addresses=idx.astype('i8')*S+t
    assert(np.diff(ids)>0).all()
    where=np.searchsorted(ids,addresses).clip(max=len(ids)-1)
    known=(ids[where]==addresses)
    expected=z.measurements.reshape(-1,2,46)
    EQ(raw.x[where[known]].astype('f2'),expected[known])
    # Both historical training banks use the same binary16 projection.
    # Cast that exact stored representation to the tree input type.
    x=expected.astype('f')
    EQ(x[known],raw.x[where[known]])
    reference=lig.census(d,z.info)
    design=lig.basis(x,reference.prior[t],'full')
    points=[]
    for key in ('broad','mixed'):
        card=path/(key+'.json')
        assert sha(card)==note['models'][key]
        model=path/(key+'.txt.gz')
        assert sha(model)==json.loads(card.read_bytes())['model']
        booster=gb.Booster(model_str=gzip.decompress(model.read_bytes()).decode())
        points.append(booster.predict(design,raw_score=True,num_threads=threads).astype('f'))
    values=np.column_stack(points)
    EQ(values[known],panel['point'][where[known]])
    features=np.concatenate([raw.x.astype('f2'),expected])
    predicted=np.concatenate([panel['point'],values])
    scan=np.arange(len(addresses),dtype='i4')+len(raw.q)
    scan[known]=where[known]
    attrs=dict(scan=y.reference,old=proof(),forecast=pin,registered=raw.source,
               annual=registered0[lig.FUTURE].receipt,inputs=note['output'],merged=digest(features),
               common=int(known.sum()),new=int((~known).sum()),derived=digest(predicted),prior=digest(reference.prior))
    log('checked',known.sum(),(~known).sum(),features.shape)
    return NS(y=y,bank=raw,features=features,likelihoods=predicted,axis=d.axis,
         references=attrs,signature=ids,extra=scan.reshape(y.ids.shape),prior=reference.prior)
def assemble(z,collection,extra,method):
    bank=collection;u=bank.y;x=z.x
    n,width=z.ids.shape
    assert width==COUNT and n==N
    EQ(z.axis,bank.axis)
    ids=np.searchsorted(z.axis,z.ids);EQ(z.axis[ids],z.ids)
    local=np.arange(N)[:,None]
    loc=np.searchsorted(bank.signature,local*S+ids)
    EQ(bank.signature[loc],local*S+ids)
    total=width+extra
    score=.4*u.active+.6*u.rank
    if extra:
        assert extra==EXTRA and score.shape[1]>=total
        disjoint=~(u.ids[:,:,None]==ids[:,None,:]).any(2)
        order=np.argsort(-np.where(disjoint,score,-np.inf),axis=1,kind='stable')[:,:extra]
        assert disjoint[local,order].all()
        ids=np.column_stack([ids,u.ids[local,order]])
        loc=np.column_stack([loc,bank.extra[local,order]])
    assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
    positions=np.full((N,S),-1,'i2')
    positions[local,u.ids]=np.arange(u.ids.shape[1])
    position=positions[local,ids];valid=position>=0
    fields={}
    def add(key,values):
        v=np.broadcast_to(values,(N,total))
        assert np.isfinite(v).all()
        fields['scan_'+key]=v
    def feature(key,v):
        add(key,v)
        add(key+'_top',v-v.max(1,keepdims=True))
        add(key+'_ref',v-v[:,:1])
    add('earlier',np.arange(total)<width)
    add('exact',valid)
    add('index',position)
    if method!='without_scan':
        heads=dict(active=u.active,ordinal=u.rank,ranking=score,similarity=u.prior)
        if hasattr(u,'weak'):heads['weak']=u.weak
        for name,v in heads.items():
            projected=np.where(valid,v[local,position.clip(min=0)],v.min(1,keepdims=True)-1.)
            feature(name,projected)
            add(name+'_raw',np.where(valid,v[local,position.clip(min=0)],-12.))
    if method!='without_ligand':
        logits=bank.likelihoods[loc]
        for j,name in enumerate(['broad','mixed']):
            feature(name,logits[:,:,j])
            add(name+'_prob',expit(logits[:,:,j]))
        x0=bank.features[loc]
        a=x0[:,:,0];w=x0[:,:,1]
        for j in (0,1,2,3,4,10,11,12,13,14,18,20,21,22,23,24,25,26,27,29,30,31,32,33,34,35,36,39,40,42,43,44,45):
            add(f'hit_{j}',a[:,:,j]);add(f'weak_{j}',w[:,:,j])
            add(f'delta_{j}',a[:,:,j]-w[:,:,j])
        feature('propensity',a[:,:,20]-.28*w[:,:,20])
        feature('contact',np.maximum(a[:,:,20],w[:,:,20]))
        prior=bank.prior[ids]
        for j in range(prior.shape[-1]):add(f'prior_{j}',prior[:,:,j])
    if method!='without_scan'and method!='without_ligand':
        s=fields['scan_active'];risk=fields['scan_mixed']
        feature('rescue',s+log_expit(risk))
        feature('survey',s-log_expit(risk))
    columns=z.columns+list(fields)
    assert len(columns)==len(set(columns))
    result=np.zeros((N,total,len(columns)),'f2')
    result[:,:width,:x.shape[-1]]=x
    for j,val in enumerate(fields.values()):result[:,:,x.shape[-1]+j]=val
    assert np.isfinite(result).all()
    return NS(ids=bank.axis[ids],x=result,q=z.q,role=z.role,axis=z.axis,
         columns=columns,mode=z.mode,role_id=z.role_id,source=z.source,pins=z.pins)

def grade(collection,cfg,k,path,threads):
    old=verified('rkPanelA',cfg.mode,k)
    assert old.source==lig.REGISTRATION
    z=assemble(old,collection,cfg.extra,cfg.override)
    EQ(old.ids,z.ids[:,:COUNT])
    del old
    rows=truth(z)
    design=build(z,rows,cfg.recipe)
    head=path/(cfg.mode+str(k)+'_'+cfg.recipe)
    head.mkdir(exist_ok=True)
    info=head/'inputs.json'
    conditions=dict(k=k,mode=cfg.mode,algorithm=cfg.recipe,origin=z.source,features=z.pins,
         truth=rows.proof,labels=LATER,source=sha(Path(__file__)),basis=stamp(),
         held=digest(z.q[rows.test]),train=digest(z.q[rows.fit]),parameters=design.names,
         tasks=list(CORE),held_labels=0,signature=collection.references,matrix=digest(z.x),ids=digest(z.ids))
    record(info,conditions)
    signature=sha(info)
    predictions=dict(q=z.q[rows.test],axis=z.axis,ids=z.ids[rows.test])
    cards={}
    log('conditions',cfg.mode,k,z.x.shape,len(design.names),signature)
    del z.x
    for key in CORE:
        predictions[key],cards[key]=fit_one(z,rows,design,cfg.recipe,key,head,threads,signature)
        gc.collect()
    tag='risk'
    predictions[tag],evaluation=risk(z,rows,design,tag,.50,head,threads)
    evaluation.update(input=signature)
    record(head/'risk.json',evaluation)
    cards[tag]=sha(head/'risk.json')
    path0=head/'predictions.npz'
    atomic(path0,lambda f:np.savez_compressed(f,**predictions))
    report=head/'scores.json';record(report,dict(inputs=signature,files=cards,
        forecast=sha(path0),digests={k:digest(v)for k,v in predictions.items()}))
    log('ready',cfg.mode,k,sha(report),path0.stat().st_size)
    return sha(report)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['ind','joint'])
    p.add_argument('pack')
    p.add_argument('--recipe',default='full',choices=['full','rare','stable','sharp','without'])
    p.add_argument('--extra',type=int,default=EXTRA,choices=[0,EXTRA])
    p.add_argument('--override',choices=['none','without_scan','without_ligand'],default='none')
    p.add_argument('--workers',type=int,default=2)
    cfg=p.parse_args()
    controls();torch.set_num_threads(1)
    d=registered()
    root,temp=folder(os.environ['UNIT'])
    for folder0 in (root,temp):folder0.mkdir(exist_ok=True,parents=True)
    threads=int(os.environ['THREADS'])
    collection=archive(d,cfg.pack,threads)
    heads=cfg.workers
    assert threads>=heads and 0<heads<=4
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=heads)as pool:
        futures=[pool.submit(grade,collection,cfg,k,root,threads//heads)for k in range(4)]
        done={str(k):f.result()for k,f in enumerate(futures)}
    params=dict(material='rkPanelA',roles=[0,1,2,3],**vars(cfg))
    summary=root/'run.json'
    record(summary,dict(source=sha(Path(__file__)),basis=stamp(),parameters=params,database=LATER,input=ARCHIVE,
         new=collection.references,scores=done,job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('forecast',sha(summary),summary.stat().st_size)
if __name__=='__main__':run()
