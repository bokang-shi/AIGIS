"""Grouped training and exhaustive four-role attention scoring."""
from pathlib import Path
import os,sys,time,multiprocessing as mp
from threadpoolctl import threadpool_limits
import numpy as np
from cohort22 import BASE,MODELS,FAST,N,T,THREADS,sha,signed,save,load,note,log,package,approved
import fit_grid22 as f
import contest_bank22 as bank

STUDY=Path(__file__).with_name('WITNESS.md')
SLOTS=((36,37),(39,49),(38,48),(7,8),(27,28),(4,40))
ARMS=('direct','multiview','matched','combined','moveprotein','movepanel','assay','moved','focus','placebo','functional','annotation')
HEADS=('active','contest','penalty','observed','sign')
CYCLES=20
def setup(key,unit,seed,mode):
    return dict(design=key,unit=unit,seed=seed,mode=mode,cycles=CYCLES,
        heads=list(HEADS),plan=sha(STUDY),inputs=bank.PINS,bank=sha(bank.__file__),
        model=sha(Path(__file__).with_name('witness22.py')),program=sha(__file__),
        views={str(i):sha(BASE/'bViewsA'/f'view{i}.json')for i in bank.DESIGNS[key]},
        samples='phase20',labels=False)
def relation(key,axis,gram):
    tensors=[]
    for i in bank.DESIGNS[key]:
        name=bank.KEYS[i];source=name.split('.')[0]
        path=FAST/'bGramA'/(source+'.npy')
        assert sha(path)==gram['matrices'][source]
        v=np.load(path,allow_pickle=False)
        if source!=name:
            assert name.endswith('.placement')
            perm=axis['placement']
            np.testing.assert_array_equal(np.sort(perm),np.arange(T))
            v=v[np.ix_(perm,perm)]
        assert v.shape==(T,T)and np.isfinite(v).all()
        tensors.append(v.astype('f'))
    if not tensors:return None
    return np.stack(tensors,-1)

def get_x(q,t=None):
    ix=q if t is None else (q,t)
    x=f.direct[ix].reshape(-1,83)
    a=np.arcsinh(x).astype('f',copy=False)
    b=np.arcsinh(np.stack([r[ix].reshape(-1,17) for r,_ in VIEWS.values()],axis=1))if VIEWS else None
    assert np.isfinite(a).all()and(b is None or np.isfinite(b).all())
    return a,b

def work(k):
    start=time.monotonic()
    import torch as t
    t.set_num_threads(THREADS//4)
    t.set_num_interop_threads(1)
    import witness22 as m
    assert m.check()
    from witness22 import norm,scale
    unit=CONFIG['unit'];key=CONFIG['design'];mode=CONFIG['mode'];seed=CONFIG['seed']+k
    root=BASE/unit/f'role{k}';dest=MODELS/unit/f'role{k}';fast=FAST/unit/f'role{k}'
    for p in root,dest,fast:p.mkdir(exist_ok=True,parents=True)
    seal=root/'verified.json';checkpoint=dest/'attention.pt'
    if seal.exists():
        r=signed(seal,sha(seal));assert r['config']==CONFIG and r['role']==k
        assert r['model']==sha(checkpoint) and r['scores']==sha(fast/'scores.npz')
        return k,sha(seal)
    q,tar,y,w,held,proof=approved(OLD,f.data,k)
    perm=np.argsort(q,kind='stable');q=q[perm];tar=tar[perm]
    train,index,counts=np.unique(q,return_inverse=True,return_counts=True)
    assert len(train)==proof['queries']and len(train)+len(held)==N
    assert np.array_equal(np.union1d(train,held),np.arange(N))
    y=t.tensor(y[perm],dtype=t.int64)
    weight=t.tensor(w[perm],dtype=t.float32)
    gid=t.tensor(index.ravel(),dtype=t.int64)
    offset,stats=m.setup(y,weight,gid)
    assert t.isfinite(stats).all()
    # Both transformation statistics and fit use the training partition only.
    x,v=get_x(q,tar)
    x=t.from_numpy(x)
    u=norm(x);x=scale(x,u)
    if v is not None:
        v=t.from_numpy(v);b=norm(v)
        v=scale(v,b)
    else:b=None
    other=t.from_numpy(CONTEXT)
    ws=norm(other[train].reshape(-1,14))
    other=scale(other,ws)
    ordering=t.tensor(f.data['donors'].astype('i8'),dtype=t.int64)
    assert ordering.shape==(N,25) and 0<=ordering.min()<=ordering.max()<T
    slots=[next(z for z,r in enumerate(SLOTS)if i in r)for i in VIEWS]
    assert len(slots)==len(set(slots))
    t.manual_seed(seed)
    net=m.Witness(offset,slots,mode)
    adam=t.optim.AdamW(net.parameters(),lr=.0022,weight_decay=.014)
    pointer=np.r_[0,np.cumsum(counts)]
    graph=t.from_numpy(GRAPH)if GRAPH is not None else None
    def link(c,source):
        mask=c[:,None]==source
        return (graph[c[:,None],source]if graph is not None else None),mask
    targets=t.tensor(tar,dtype=t.int64)
    links,leave=link(targets,ordering[q])
    assert not t.any(leave.all(dim=1))
    history=[];last=0
    if checkpoint.exists():
        state=t.load(checkpoint,map_location='cpu',weights_only=True)
        assert state['config']==CONFIG and state['role']==k and state['rows']==proof['rows']
        net.load_state_dict(state['model']);adam.load_state_dict(state['optim'])
        history=state['losses'];last=len(history);t.set_rng_state(state['generator'])
    log('TRAIN',key,k,len(q),seed,slots,offset.tolist(),round(time.monotonic()-start,1))
    for epoch in range(last,CYCLES):
        net.train()
        group=np.random.default_rng(seed+1261*epoch).permutation(len(train))
        value=t.zeros(8);n=0
        lr=.00021+.5*(.0022-.00021)*(1+np.cos(np.pi*epoch/CYCLES))
        if epoch==0:lr=.0012
        for j in adam.param_groups:j['lr']=float(lr)
        for first in range(0,len(group),128):
            part=group[first:first+128]
            qidx=train[part]
            length=counts[part];ends=np.cumsum(length)
            # Flat addresses avoid padding wide screens. No target labels enter context.
            ix=t.from_numpy(np.repeat(pointer[part]-ends+length,length)+np.arange(ends[-1]))
            owner=t.from_numpy(np.repeat(np.arange(len(part)),length))
            logits=net(x[ix],v[ix]if v is not None else None,other[qidx],owner,
                       links[ix]if links is not None else None,leave[ix])
            obj,terms=m.objective(logits,stats[ix],owner,len(part))
            adam.zero_grad(set_to_none=True);obj.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),max_norm=3.,error_if_nonfinite=True)
            adam.step();n+=1
            value+=t.cat([obj[None],terms]).detach()
        assert t.isfinite(value).all()
        history.append((value/n).tolist())
        tmp=checkpoint.with_suffix('.part')
        t.save(dict(config=CONFIG,role=k,rows=proof['rows'],model=net.state_dict(),optim=adam.state_dict(),
                    losses=history,generator=t.get_rng_state(),normalise=[u,b,ws],slots=slots),tmp)
        tmp.replace(checkpoint)
        if (epoch+1)%4==0 or epoch==0:log('EPOCH',key,k,epoch+1,round(history[-1][0],5),round(time.monotonic()-start,1))
    check=t.load(checkpoint,map_location='cpu',weights_only=True)
    net.eval()
    clone=m.Witness(offset,slots,mode).eval()
    clone.load_state_dict(check['model'])
    assert len(check['losses'])==CYCLES and check['config']==CONFIG
    # Exhaustive inference, including every unmeasured candidate.
    raw=np.empty((len(held),T,len(HEADS)),'f2')
    with t.inference_mode():
        for start_at in range(0,len(held),10):
            ix=slice(start_at,start_at+10);ids=held[ix]
            a1,b1=get_x(ids)
            a1=scale(t.from_numpy(a1),u);b1=scale(t.from_numpy(b1),b)if b1 is not None else None
            own=t.arange(len(ids)).repeat_interleave(T)
            e,h=link(t.arange(T).repeat(len(ids)),ordering[ids][own])
            scores=clone(a1,b1,other[ids],own,e,h)
            if not start_at:
                t.testing.assert_close(scores,net(a1,b1,other[ids],own,e,h),rtol=0,atol=0)
                t.testing.assert_close(scores[:70],clone(a1[:70],b1[:70]if b1 is not None else None,other[ids[:1]],own[:70],
                    e[:70]if e is not None else None,h[:70]),rtol=2.e-5,atol=5.e-5)
            raw[ix]=scores.view(len(ids),T,len(HEADS)).numpy().astype('f2')
            if start_at%1500==0:log('SCORED',key,k,start_at,round(time.monotonic()-start,1))
    assert np.isfinite(raw).all()
    stamp=save(fast/'scores.npz',q=f.data['q'][held],axis=f.data['eligible'],raw=raw,heads=HEADS)
    rank=np.empty((len(held),112,len(HEADS)),'i2')
    for j in range(len(HEADS)):
        rank[:,:,j]=np.argsort(-raw[:,:,j].astype('f'),axis=1,kind='stable')[:,:112]
    sheet=save(root/'rank.npz',q=f.data['q'][held],axis=f.data['eligible'],idx=rank,heads=HEADS)
    rec=note(seal,dict(config=CONFIG,role=k,training=proof,scores=stamp,rank=sheet,model=sha(checkpoint),
          losses=history,job=os.environ['PBS_JOBID'],version=str(t.__version__),seed=seed,held_labels=0,
          seconds=time.monotonic()-start,parameters=sum(x.numel() for x in net.parameters())))
    log('SEALED',key,k,rec,round(time.monotonic()-start,1))
    return k,rec
def run(series,slot,seed,mode):
    global CONFIG,OLD,CONTEXT,VIEWS,GRAPH
    assert THREADS>=4 and THREADS%4==0
    key=ARMS[slot-1];unit=series+str(slot).zfill(2)
    OLD=package()
    axis,gram=bank.data()
    VIEWS=bank.open_views('bViewsA',key)
    GRAPH=relation(key,axis,gram)
    CONFIG=setup(key,unit,seed,mode)
    d=f.data
    CONTEXT=np.arcsinh(np.concatenate([d['raw'],d['priority'][:,:,None],d['noise'][:,:,None]],axis=2)).astype('f')
    assert CONTEXT.shape==(N,25,14)and np.isfinite(CONTEXT).all()
    log('READY',unit,key)
    with mp.get_context('fork').Pool(4)as pool:
        roles=dict(pool.map(work,range(4)))
    dest=BASE/unit/'verified.json'
    if dest.exists():
        r=signed(dest,sha(dest))
        assert r['config']==CONFIG and r['roles']=={str(k):h for k,h in roles.items()}
        return
    pin=note(dest,dict(config=CONFIG,roles=roles,held_labels=0,program=os.environ['REL'],job=os.environ['PBS_JOBID']))
    log('COMPLETED',unit,key,pin)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(sys.argv[1],*map(int,sys.argv[2:5]))
