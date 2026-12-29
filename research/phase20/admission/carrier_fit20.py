"""Matched CPU learner. Loads role-clean supervision for training cases only."""
import gc,os,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
import admit20 as c
import carrier_data20 as d
import carrier_model20 as m
import expert_data20 as data
import insert_inputs20 as ins
import incidence_inputs20 as inc

SOURCES=('carrier_fit20.py','carrier_data20.py','carrier_model20.py','carrier_graph20.py',
         'carrier_edges20.cpp','expert_model20.py','expert_data20.py','CARRIER.md','CARRIER_ALIGNMENT.md')
SEEDS=(750261,750262)
BATCH=112
EPOCHS=14
def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x))
def stats(r):
    sums=[];ns=0
    for ii in np.array_split(np.flatnonzero(r.train),64):
        v=np.concatenate([r.raw[ii].astype('f'),r.teacher[ii]],axis=-1)
        v=v[r.compact[ii]>=0].astype('d')
        sums.append(np.stack([v.sum(0),(v**2).sum(0)]));ns+=len(v)
    mean,sq=np.sum(sums,axis=0)/ns
    sd=np.sqrt((sq-mean**2).clip(min=0)).clip(min=.015)
    return tensor(np.stack([mean,sd]).astype('f'))
def table(r):
    x=r.graph
    edge=torch.empty((*x.history.shape[:3],m.EDGE),dtype=torch.float16)
    for i in range(0,len(edge),320):
        sl=slice(i,i+320)
        edge[sl]=m.messages(tensor(x.history[sl]),tensor(x.breadth[sl]))
    return NS(edge=edge,nodes=tensor(x.nodes),context=tensor(x.context),
              native=tensor(r.raw),teacher=tensor(r.teacher),mask=tensor(r.compact>=0),
              y=tensor(r.y.astype('i2')),positive=tensor(r.count.astype('f')),
              weight=tensor(r.weight),stats=stats(r))
def select(b,rows,priors=None):
    key=tensor(np.asarray(rows,dtype='i8'))
    pri=b.teacher[key]if priors is None else tensor(np.asarray(priors,'f'))
    assert len(pri)==len(key)
    return b.native[key],b.mask[key],pri,b.edge[key],b.nodes[key],b.context[key]
def forward(model,items):
    raw,valid,prior,edge,nodes,relation=items
    z=model.prepare(raw,prior,valid)
    return model(z,valid,prior,edge.float(),nodes,relation.float())
def train(b,rows,names,arm,seed,*,pilot=False):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=m.Carrier(arm)
    model.setup(b.stats,names)
    steps=(len(rows)+BATCH-1)//BATCH
    optim=torch.optim.AdamW(model.parameters(),lr=1.e-3,weight_decay=.024)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.0021,epochs=EPOCHS,
            steps_per_epoch=steps,pct_start=.13,div_factor=6,final_div_factor=42)
    history=[]
    for epoch in range(EPOCHS):
        order=rng.permutation(rows)
        clock=time.monotonic()
        batch=[]
        model.train()
        for i in range(0,len(rows),BATCH):
            sel=order[i:i+BATCH]
            items=select(b,sel)
            key=tensor(sel)
            optim.zero_grad(set_to_none=True)
            out=forward(model,items)
            progress=(epoch+i/len(rows))/EPOCHS
            loss=m.objective(out,items[1],b.y[key],b.positive[key],b.weight[key],max(progress,.25)if pilot else progress)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),2.3,error_if_nonfinite=True)
            optim.step()
            schedule.step()
            batch.append([float(loss.detach()),float(grad)])
            if pilot and i>=15*BATCH:break
        avg=np.mean(batch,0)
        assert np.isfinite(avg).all()
        history.append(avg.tolist())
        elapsed=time.monotonic()-clock
        if epoch in (0,EPOCHS//2,EPOCHS-1):
            c.log('FITTED',arm,seed,epoch,len(batch),np.round(avg,5).tolist(),
                  round(elapsed,3),'MODEL SEC',round(elapsed*EPOCHS*steps/len(batch),2))
        if pilot:break
    return model.eval(),history
def restore(arm,path,stamp):
    state=torch.load(c.pin(path,stamp),map_location='cpu',weights_only=True)
    obj=m.Carrier(arm)
    obj.load_state_dict(state,strict=True)
    return obj.eval()

def save(model,history,folder,arm,seed,b,selected):
    path=folder/f'{arm}{seed}.pt'
    digest=c.write(path,lambda f:torch.save(model.state_dict(),f))
    loaded=restore(arm,path,digest)
    with torch.inference_mode():
        ref=forward(model,select(b,selected))
        test=forward(loaded,select(b,selected))
        assert torch.isfinite(test).all()
        torch.testing.assert_close(test,ref,rtol=0,atol=0)
        rev=forward(loaded,select(b,selected[::-1]))
        one=forward(loaded,select(b,selected[:1]))
        double=forward(loaded,select(b,selected[[0,0]]))
        err=max(float((ref-rev.flip(0)).abs().max()),float((ref[0]-one[0]).abs().max()),
                float((ref[0]-double).abs().max()))
        if err>2.e-4:raise ArithmeticError((arm,'batch tolerance',err))
        c.eq(ref.argmax(1).numpy(),rev.flip(0).argmax(1).numpy())
    c.log('VERIFIED',arm,seed,round(err,8),digest)
    return dict(sha=digest,path=path.name,history=history,probe=c.sig(ref.numpy()),delta=err)

def record(index,k,src,mode,a,r,b):
    return dict(index=index,k=k,source=src,mode=mode,names=a.names,stats=c.sig(b.stats.numpy()),
                human=c.sig(a.p['eligible']),q=c.sig(a.q),fold=c.sig(a.p['fold']),
                training=data.proofs(r),graphs=r.graph_checks,teachers=ins.REGISTRY,
                generated=c.sig(r.teacher),proof=c.sig(r.raw),archive=r.archive,overlap=r.overlap,epochs=EPOCHS,batch=BATCH,
                parameters=sum(p.numel()for p in m.Carrier('linked').parameters()),
                arms=m.ARMS,seeds=SEEDS,threads=c.THREADS,numpy=np.__version__,torch=str(torch.__version__))
def task(index,k,pilot):
    torch.set_num_threads(c.THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    a,r=d.prepare(index,k)
    rows=np.flatnonzero(r.train)
    held=np.flatnonzero(~r.train)
    probes=rows[np.linspace(0,len(rows)-1,25,dtype=int)]
    b=table(r)
    mode='pilot'if pilot else 'train'
    sources=c.code(SOURCES+inc.SOURCE+ins.FILES)
    meta=record(index,k,sources,mode,a,r,b)
    c.log('LEARNING',mode,k,meta['parameters'],len(rows),len(held),c.sig(probes))
    folder=d.MODEL/mode/f'fold{k}'
    out=folder/'receipt.json'
    if out.exists():raise RuntimeError('training receipt exists')
    learners={}
    for j,seed in enumerate(SEEDS[:1]if pilot else SEEDS):
        for arm in m.ARMS:
            model,history=train(b,rows,a.names,arm,seed,pilot=pilot)
            learners[f'{arm}{seed}']=save(model,history,folder,arm,seed,b,probes)
            del model;gc.collect()
    metadata=c.save(out,dict(**meta,weights=learners))
    c.log('CARRIER TRAINED',k,metadata)
if __name__=='__main__':
    mode,index=sys.argv[1:]
    if mode not in ('pilot','train'):raise ValueError(mode)
    k=int(os.environ.get('SLOT','1'))-1
    assert k in range(4)
    with c.threadpool_limits(limits=1,user_api='blas'):
        task(index,k,mode=='pilot')
