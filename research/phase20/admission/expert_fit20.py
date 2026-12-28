"""Role-excluded set training and sealed forecasts. No evaluation code."""
import gc,os,sys,time,math
import numpy as np
import torch
import admit20 as c
import expert_data20 as d
import expert_model20 as m
import expert_probe20 as fixture

SCRIPTS=('admit20.py','expert_data20.py','expert_probe20.py','expert_model20.py','expert_fit20.py','EXPERTS.md','expert_orders20.py')
SEEDS=(593179,593197,593203)
BATCH=224
EPOCH=13
def repeats(mode):
    return 3 if mode in ('fused','decoy','source') else 1
def place(root,k,key,seed):
    return root/f'outer{k}'/(key+'-'+str(seed)+'.pt')
def restore(path,stamp,key,device):
    model=m.Model(key).to(device)
    model.load_state_dict(torch.load(c.pin(path,stamp),map_location=device,weights_only=True),strict=True)
    model.eval()
    return model
def wrap(a,k,refs,device):
    x=torch.zeros((len(a.q),72,m.NATIVE+m.SUPPORT),device=device,dtype=torch.float16)
    def cast(z,kind):return torch.as_tensor(z,device=device,dtype=kind)
    def accept(ii,raw):x[cast(ii,torch.long)]=cast(raw,x.dtype)
    r=d.role(a,k,accept)
    slots=cast(r.compact,torch.long)
    valid=slots>=0
    choose=cast(np.asarray(m.columns(a.names)),torch.long)
    pre=torch.empty((*slots.shape,m.NE,3),device=device,dtype=torch.float16)
    for j in range(0,len(a.q),256):
        sl=slice(j,j+256)
        pre[sl]=m.ballots(x[sl],valid[sl],choose)
    train=cast(np.flatnonzero(r.train),torch.long)
    held=cast(np.flatnonzero(~r.train),torch.long)
    rng=np.random.default_rng(943560+k)
    sample=cast(rng.choice(np.flatnonzero(r.train),min(1410,len(train)),replace=False),torch.long)
    return c.NS(x=x,pre=pre,slots=slots,valid=valid,
          count=cast(r.count,torch.float32),y=cast(r.y,torch.float32),weight=cast(r.weight,torch.float32),
          tr=train,test=held,sample=sample,refs=refs,doc=d.proofs(r),ids=r.compact[~r.train],
          q=a.q[~r.train],device=device)
def prepare(model,z):
    # The transformed arrays contain no outcome-based quantities. Only the
    # normalization scale is fitted; its indices are outer-training only.
    model.calibration.copy_(m.scaling(z.x,z.valid,z.sample,model.mode))
    x=torch.empty((*z.slots.shape,m.NATIVE+m.AUX+2*m.NE),device=z.device,dtype=torch.float16)
    for start in range(0,len(z.x),512):
        sl=slice(start,start+512)
        x[sl]=model.prepare(z.x[sl],z.valid[sl],z.pre[sl])
    assert torch.isfinite(x).all()
    return x
def forward(model,z,x,rows):
    return model(x[rows].float(),z.valid[rows],z.pre[rows],z.slots[rows],*z.refs)
def forecast(model,z,x,idx):
    model.eval()
    with torch.no_grad():
        score=[];attention=[]
        for h in range(0,len(idx),BATCH):
            y,v=forward(model,z,x,idx[h:h+BATCH]);score.append(y);attention.append(v)
        a,b=torch.cat(score),torch.cat(attention)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return a,b
def single(k,key,seed,z,cache,root,probe):
    start=time.perf_counter()
    device=z.device
    torch.manual_seed(seed+103*k)
    model=m.Model(key).to(device)
    # Matched controls keep initialization, round count, topology and signs.
    if cache is None:cache=prepare(model,z)
    else:model.calibration.copy_(m.scaling(z.x,z.valid,z.sample,model.mode))
    n=2 if probe else EPOCH
    idx=z.tr
    trace=[]
    opt=torch.optim.AdamW(model.parameters(),lr=2.e-3,weight_decay=.015,foreach=False)
    steps=math.ceil(len(idx)/BATCH)*n
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0024,total_steps=steps,pct_start=.16,
                                         cycle_momentum=False,div_factor=8.,final_div_factor=8.)
    for epoch in range(n):
        model.train()
        choose=idx[torch.randperm(len(idx),device=device)]
        values=[]
        for h in range(0,len(choose),BATCH):
            r=choose[h:h+BATCH]
            opt.zero_grad(set_to_none=True)
            score,_=forward(model,z,cache,r)
            loss=m.objective(score,z.y[r],z.count[r],z.valid[r],z.weight[r],key,(epoch+1)/n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,foreach=False)
            opt.step();sch.step()
            values.append(loss.detach())
        v=torch.stack(values).mean().item()
        if not math.isfinite(v):raise FloatingPointError((key,seed,epoch,v))
        trace.append(v)
    model.eval()
    out=place(root,k,key,seed)
    digest=c.write(out,lambda f:torch.save({u:r.detach().cpu()for u,r in model.state_dict().items()},f))
    stored=restore(out,digest,key,device)
    # Re-prepare a subset from raw values, including a single-molecule call.
    y,alpha=forecast(model,z,cache,z.test)
    diff=0.
    with torch.no_grad():
        for ix in ([3,17,9,3,99,0],[3]):
            r=z.test[ix]
            raw=stored.prepare(z.x[r],z.valid[r],z.pre[r]).half()
            check,gate=stored(raw.float(),z.valid[r],z.pre[r],z.slots[r],*z.refs)
            cgap=float((check-y[ix]).abs().max().item());ggap=float((gate-alpha[ix]).abs().max().item())
            diff=max(diff,cgap,ggap)
            if diff>.001:raise ArithmeticError(('altered replay',key,k,diff))
            torch.testing.assert_close(raw,cache[r],rtol=0.,atol=.002)
    doc=dict(model=digest,seed=seed+103*k,base=seed,mode=key,loss=trace,max_replay=diff,
             adapter=out.name,forecasts=c.sig(y.half().cpu().numpy()),gates=alpha.mean(0).cpu().tolist())
    c.log('SET MODEL',k,key,seed,round(time.perf_counter()-start,2),round(trace[-1],4),diff)
    return cache,doc,y,alpha
def train(args,mode,device):
    token=args[0]
    probe=mode=='probe'
    base=d.ROOT/('probe'if probe else'trained')
    if c.REMOTE:raise ValueError('Schedule locally or explicitly adapt the worker.')
    a=d.archives(token)
    bio=d.biological(a.p['eligible'])
    refs=tuple(torch.as_tensor(v,device=device,dtype=typ)for v,typ in
       ((bio,torch.float32),(a.p['assay'],torch.float32),(a.p['placement'],torch.int64)))
    del bio
    arms=('fused','decoy')if probe else m.MODES
    common=dict(source=c.code(SCRIPTS),receipt=token,torch=str(torch.__version__),probe=probe,
                arms=list(arms),epochs=2 if probe else EPOCH,batch=BATCH,seeds=list(SEEDS),
                experts=list(m.CHANNELS),preprocessing=a.names,assessed_labels=0,eligible=c.sig(a.p['eligible']))
    stamps=[]
    for k in range(1 if probe else 4):
        p=base/f'outer{k}'/'issue.json'
        if p.exists():
            doc=c.note(p,c.sha(p));assert doc['setup']==common
            for k2,h in doc['models'].items():c.pin(p.parent/h['adapter'],h['model'])
            c.pin(p.with_suffix('.npz'),doc['issued'])
            stamps.append(c.sha(p));c.log('REUSED SET',k,stamps[-1]);continue
        c.log('ROLE READING',k)
        z=wrap(a,k,refs,device)
        c.log('ROLE READY',k,len(z.tr),len(z.test),z.doc['label_sum'])
        predictions={};details={};gates={};seeds={}
        for arm in arms:
            cache=None
            all_scores=[];all_gates=[]
            for s in SEEDS[:1 if probe else repeats(arm)]:
                cache,doc,y,alpha=single(k,arm,s,z,cache,base,probe)
                details[arm+'-'+str(s)]=doc
                all_scores.append(y);all_gates.append(alpha)
            joint=torch.stack(all_scores)
            mean=joint.mean(0)
            spread=joint[:,:,:,0].std(0,unbiased=False)
            val=torch.cat((mean,spread[:,:,None]),2).half().cpu().numpy()
            assert np.isfinite(val).all()
            predictions[arm]=val
            gates[arm]=torch.stack(all_gates).mean(0).half().cpu().numpy()
            seeds[arm]=joint[:,:,:,0].argsort(dim=2,descending=True,stable=True)[:,:,:10].byte().cpu().numpy()
            del cache,all_scores,all_gates,joint
        fields=dict(q=z.q,ids=z.ids,**predictions)
        fields.update({'gates_'+key:v for key,v in gates.items()})
        fields.update({'leaders_'+key:v for key,v in seeds.items()})
        h=c.store(p.with_suffix('.npz'),fields)
        stamps.append(c.save(p,dict(setup=common,k=k,models=details,samples=z.doc,issued=h,
                 fields={name:c.sig(v)for name,v in fields.items()},held=True)))
        c.log('EXPERT COMMITTED',k,stamps[-1],h)
        del z,fields,predictions,seeds,gates
        gc.collect()
        if device.type=='cuda':c.log('VRAM',round(torch.cuda.max_memory_allocated()/2**30,3),
                                      round(torch.cuda.max_memory_reserved()/2**30,3))
    receipt=c.save(base/'ensemble.json',dict(setup=common,folds=stamps,outcomes_opened=False))
    c.log('ENSEMBLE SEALED',receipt)
if __name__=='__main__':
    torch.set_num_threads(max(1,min(3,c.THREADS)))
    torch.set_num_interop_threads(1)
    if sys.argv[1]=='fixture':
        fixture.fixture()
        raise SystemExit()
    assert sys.argv[1]in ('probe','all')
    if os.environ.get('ALLOW_XX_ADMISSION_GPU')!='1' or not torch.cuda.is_available():
        raise RuntimeError('Coordinate the local device slot before starting.')
    dev=torch.device('cuda')
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    torch.cuda.set_per_process_memory_fraction(6.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    c.log('DEVICE',torch.cuda.get_device_name(0),str(torch.__version__))
    train(sys.argv[2:],sys.argv[1],dev)
