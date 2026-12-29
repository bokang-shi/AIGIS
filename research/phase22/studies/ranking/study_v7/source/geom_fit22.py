"""Matched historical geometry refits and pre-outcome predictions on CX3.

Outcomes of submitted compounds are not accessed. Exposure prediction and
measured polarity are different tasks. Missing measurements do not contribute
a weak label to the polarity, inversion or quantitative response objectives.
"""
import argparse,gc,copy,math
from molecular_geometry22 import *
from themes22 import LIGAND
from geo_net22 import Geometry,objective,torch
NAMES=('none','topology','shape','permuted','paired','combined','chemical','permuted_bio','replicate','no_sign','wrong_molecules')
EPS=(7,22)
HEADS=('active','reported','signed','mixed','discrimination')
def locator(d,mask):
    keep=mask[:d.n]
    fit=np.flatnonzero(keep)
    counts=np.bincount(d.i,minlength=d.n)
    assert np.all(counts>0)and np.all(np.diff(d.i)>=0)
    first=np.cumsum(counts)-counts
    lookup=np.column_stack([first,counts])
    level=np.nan_to_num((d.px-6.35)/1.35,nan=0.).clip(-3,3)
    known=np.isfinite(d.px)
    obs=np.column_stack([d.t,d.y,level,known,d.endpoint]).astype('f')
    use=keep[d.i];t=d.t[use];active=d.y[use]>0
    n=np.bincount(t,minlength=S).astype('f')
    plus=np.bincount(t[active],minlength=S).astype('f')
    measured=use&known
    freq=np.bincount(d.t[measured],minlength=S)
    dose=np.bincount(d.t[measured],weights=level[measured],minlength=S)
    prior=np.stack([np.log((n+4)/(len(fit)-n+4)),np.log((plus+3)/(len(fit)-plus+4)),
            np.log((plus+2)/(n-plus+2)),dose/(freq+8)],1).astype('f')
    assert np.isfinite(prior).all()and np.isfinite(obs).all()
    return NS(fit=fit,lookup=lookup,obs=obs,prior=prior,counts=counts,
        trace=dict(fit=sig(fit),prior=sig(prior),records=int(use.sum()),known=int(measured.sum()),
               positive=int(active.sum()),observer=sig(obs),axis=sig(d.axis)))
def chemistry(d,r,device):
    path=Path(os.environ['WORK'])/'phase17/input/measured.npy'
    assert sha(path)==LIGAND
    archive=np.load(path,mmap_mode='r')
    tab=get(Path(os.environ['XVIII'])/'inputs/fixed/direction18.npz',DIRECTION,'fp','protein')
    fp=torch.empty((d.n+len(d.q),5,256),device=device,dtype=torch.uint8)
    for i in range(0,d.n,8192):
        address=d.address[i:i+8192]
        fp[i:i+len(address)].copy_(torch.from_numpy(archive[address]))
    fp[d.n:].copy_(torch.from_numpy(tab['fp'][d.q]))
    protein=tab['protein'][d.axis].astype('f')
    protein=((protein-protein.mean(0))/protein.std(0).clip(.001)).clip(-5.,5.)
    assert np.isfinite(protein).all()and protein.shape==(S,720)
    return NS(fp=fp,protein=protein,lookup=torch.as_tensor(r.lookup,device=device),
        obs=torch.as_tensor(r.obs,device=device),prior=torch.as_tensor(r.prior,device=device),
        idx=torch.as_tensor(d.compact,device=device,dtype=torch.long))
def spatial(g,ids,n,mask,name):
    x=np.zeros((len(ids),732),np.float16)
    # The single-control slot always uses the same weights. The pooled arm
    # receives both conformers, topology and a 60-number moment descriptor.
    joint=name in ('combined','chemical','permuted_bio','replicate','no_sign','wrong_molecules')
    if name!='none':x[:,:336]=view(g,ids,n,'paired'if joint else name)
    if joint:
        x[:,336:672]=view(g,ids,n,'topology')
        x[:,672:]=view(g,ids,n,'moment')
    if name=='wrong_molecules':
        rng=np.random.default_rng(89209)
        for part in (np.arange(n),np.arange(n,len(ids))):
            good=part[mask[part]];x[good]=x[rng.permutation(good)]
    x[~mask]=0
    if name=='none':assert not x.any()
    else:assert np.isfinite(x).all()and np.sum(np.any(x!=0,1))>int(mask.sum()*.99)
    return x
def observations(store,idx,total):
    z=store.lookup.index_select(0,idx)
    starts,counts=z.unbind(1)
    where=torch.repeat_interleave(torch.arange(len(idx),device=idx.device),counts,output_size=total)
    base=counts.cumsum(0)-counts
    pointer=torch.arange(total,device=idx.device)+(starts-base).index_select(0,where)
    return NS(ask=(where,store.obs.index_select(0,pointer)))
@torch.inference_mode()
def forecast(net,d,store,space,protein,mask):
    net.eval()
    ids=[];probes=[]
    device=space.device
    for i in range(0,len(d.q),768):
        loc=slice(d.n+i,d.n+i+768)
        with torch.autocast(device.type,enabled=device.type=='cuda',dtype=torch.bfloat16):
            y=net(store.fp[loc],space[loc],protein)
        logit,active,sign,level=y.unbind(2)
        z=sign*.66+level*.55
        predicted=logit.sigmoid()*z.sigmoid()
        measures=torch.stack([active,logit,predicted,active.sigmoid()*.56+predicted*.44,logit+.42*z],1)
        idx=torch.argsort(measures,dim=2,descending=True,stable=True)[:,:,:10]
        chosen=store.idx[i:i+len(idx)]
        sampled=y.gather(1,chosen[:,:,None].expand(-1,-1,4))
        ids.append(idx.cpu().numpy());probes.append(sampled.half().cpu().numpy())
    probes=np.concatenate(probes)
    assert np.isfinite(probes).all()
    return dict(q=d.q,axis=d.axis,valid=mask[d.n:],orders=d.axis[np.concatenate(ids)],probes=probes)
def fit(d,store,r,g,ids,mask,meta,name,dest,device):
    dest.mkdir(parents=True,exist_ok=True)
    seed=74802 if name=='replicate'else 6824
    weights=[.38,.5,.68,.31,.3,.26]if name!='no_sign'else[.38,.5,0.,0.,.3,0.]
    epochs=max(EPS);batch=896
    spec=dict(input=meta,seed=seed,name=name,weights=weights,epochs=epochs,batch=batch,heads=list(HEADS))
    complete=dest/'complete.json'
    if complete.exists():
        note=json.loads(complete.read_bytes())
        assert note['setup']==spec
        for k,v in note['files'].items():assert sha(dest/k)==v
        log('reused',name);return sha(complete)
    torch.manual_seed(seed)
    p=store.protein
    if name=='chemical':p=np.zeros_like(p)
    elif name=='permuted_bio':p=p[np.random.default_rng(87352).permutation(len(p))]
    protein=torch.as_tensor(p,device=device)
    w=spatial(g,ids,d.n,mask,name)
    descriptor=sig(w)
    space=torch.as_tensor(w,device=device,dtype=torch.float32)
    del w
    model=Geometry(store.prior).to(device)
    avg=copy.deepcopy(model).eval().requires_grad_(False)
    params=list(model.parameters());shadow=list(avg.parameters())
    steps=math.ceil(len(r.fit)/batch)
    opt=torch.optim.AdamW(params,lr=.0017,weight_decay=.014,fused=True)
    lr=torch.optim.lr_scheduler.OneCycleLR(opt,.00165,total_steps=epochs*steps,pct_start=.1,div_factor=12,final_div_factor=20)
    state=[];art={}
    scratch=Path(os.environ['SCR'])/'ranking'/'geo_net'/os.environ['UNIT']/name
    ptr=scratch/'checkpoint.json'
    cache=scratch/'state.pt'
    if ptr.exists()and cache.exists():
        note=json.loads(ptr.read_bytes())
        if note['setup']==spec and sha(cache)==note['sha']:
            rec=torch.load(cache,weights_only=True,map_location='cpu')
            model.load_state_dict(rec['state']);avg.load_state_dict(rec['avg'])
            opt.load_state_dict(rec['opt']);lr.load_state_dict(rec['plan'])
            torch.cuda.set_rng_state(rec['rng']);state=rec['history'];art=rec['art']
            for k,v in art.items():assert sha(dest/k)==v
            log('resumed',name,len(state));del rec
    log('start',name,'parameters',sum(x.numel()for x in params))
    for epoch in range(1+len(state),epochs+1):
        order=np.random.default_rng(seed+epoch).permutation(r.fit)
        epoch0=time.monotonic();meter=torch.zeros(8,device=device)
        for step,i in enumerate(range(0,len(order),batch)):
            loc=order[i:i+batch]
            idx=torch.as_tensor(loc,device=device)
            b=observations(store,idx,int(r.counts[loc].sum()))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=model(store.fp.index_select(0,idx),space.index_select(0,idx),protein)
                loss,terms=objective(outputs,b,model.endpoint,weights=weights)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,2.)
            opt.step();lr.step()
            k=(epoch-1)*steps+step+1
            with torch.no_grad():
                meter+=torch.cat([loss.detach()[None],terms,norm[None]])
                if k%3==0:torch._foreach_lerp_(shadow,params,min(1.,max(.037,3./k)))
            if epoch==1 and step in (0,99):log('step',name,step,float(loss.detach()),torch.cuda.max_memory_allocated())
        stats=(meter/steps).tolist();assert all(math.isfinite(x)for x in stats)
        duration=round(time.monotonic()-epoch0,3)
        state.append(dict(epoch=epoch,seconds=duration,means=stats))
        log('epoch',name,epoch,round(stats[0],6),duration)
        if epoch in EPS:
            payload=forecast(avg,d,store,space,protein,mask)
            packet=dest/f'e{epoch}.npz'
            arrays(packet,**payload);art[packet.name]=sha(packet)
        if epoch<epochs and (epoch%4==0 or epoch in EPS):
            record=dict(state=model.state_dict(),avg=avg.state_dict(),opt=opt.state_dict(),plan=lr.state_dict(),
                    rng=torch.cuda.get_rng_state(),history=state,art=art)
            atomic(cache,lambda f:torch.save(record,f))
            write(ptr,dict(sha=sha(cache),setup=spec))
    weights=dest/'model.pt'
    atomic(weights,lambda f:torch.save(avg.state_dict(),f));art[weights.name]=sha(weights)
    write(complete,dict(setup=spec,history=state,files=art,protein=sig(p),space=descriptor,environment=trace()))
    log('issued',name,art,sha(complete))
    return sha(complete)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('geometry');parser.add_argument('omit')
    parser.add_argument('methods',nargs='+',choices=NAMES)
    a=parser.parse_args()
    assert torch.cuda.is_bf16_supported()
    torch.set_num_threads(int(os.environ.get('THREADS','4')))
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    device=torch.device('cuda')
    d,g,ids,mask,receipt=prepare(a.geometry,list(map(int,a.omit.split('_'))))
    assert receipt['archive']=='7e367ed10e9752ff08a648c762ade2b92785f9694f7c0602481021bc0c1d4f53'
    r=locator(d,mask);store=chemistry(d,r,device)
    scripts=['geo_net22.py','geom_fit22.py','fragment_net22.py','themes22.py','condense22.py','molecular_geometry22.py']
    meta=dict(context=receipt,records=r.trace,inputs=LIGAND,software={k:sha(Path(__file__).parent/k)for k in scripts})
    dest=Path(os.environ['XXII'])/'results/ranking/geo_net'/os.environ['UNIT']
    log('data',meta)
    results={}
    for name in a.methods:
        results[name]=fit(d,store,r,g,ids,mask,meta,name,dest/name,device)
        gc.collect();torch.cuda.empty_cache()
    write(dest/'book.json',dict(methods=results,setup=meta,device=torch.cuda.get_device_name()))
if __name__=='__main__':main()
