"""Learn fixed-width admission and ranking with direct receptor interactions.

The model reads a set of 26 nested nominees plus six additional nominees
from exhaustive earlier receptor searches. Attention logits combine learned
query-dependent signals with sequence, domain, function, historical assay
coincidence and directional active-versus-weak relations. All learned priors
are fitted on the other three chemistry roles only.
"""
from receptor_merge22 import *
from torch import nn
import torch.nn.functional as F
import copy,math
TASKS=('active','weak','assay','sign','utility','order','select')
def interactions(d,policy):
    h=molecule_pressure(d,2024)
    all0=h.contest+h.contest.T+h.positive+h.weak
    maps={}
    if policy!='neutral':
        kind='shuffled'if policy=='shuffled'else'real'
        table=graph(d,NS(transfer=kind))
        maps.update({key:2.5*v for key,v in table.items()})
    maps.update(survey=np.log1p(h.papers)/3.,related=np.log1p(h.positive)/3.,
        burden=np.log1p(h.weak)/3.,contrast=np.log1p(h.contest)/3.,
        resistance=np.log1p(h.contest.T)/3.,purity=(h.positive-h.weak)/(all0+1.),
        direction=(h.contest-h.contest.T)/(all0+1.),
        current=np.log1p(h.current)-np.log1p(h.current.T))
    for a in maps.values():np.fill_diagonal(a,0.)
    values=np.ascontiguousarray(np.stack(list(maps.values()),2),dtype='f')
    assert np.isfinite(values).all()
    return NS(matrix=torch.from_numpy(values),sources=list(maps),anchor=digest(values))
def normalize(z,rows):
    # Every transform uses only predictors, with fitted moments computed
    # on the training roles. Tail candidates have no promoted metadata.
    keep=[i for i,k in enumerate(z.columns)if not k.startswith('reassigned_')]
    names=[z.columns[t]for t in keep]
    blocks=[]
    for i in range(0,len(z.x),512):
        raw=z.x[i:i+512][:,:,keep].astype('f')
        blocks.append(np.ascontiguousarray(np.arcsinh(raw)))
    x=np.concatenate(blocks)
    del blocks
    train=x[rows.fit].reshape(-1,len(keep))
    mu=train.mean(0,dtype='f8').astype('f')
    scale=train.std(0,dtype='f8').astype('f').clip(min=.0005)
    del train
    x-=mu;x/=scale
    np.clip(x,-8.,8.,out=x)
    assert np.isfinite(x).all()
    return NS(x=torch.from_numpy(x),names=names,mu=torch.from_numpy(mu),sd=torch.from_numpy(scale))
class Interact(nn.Module):
    def __init__(self,width,heads,c,p):
        super().__init__()
        self.h=heads;self.r=width//heads
        self.linear=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*3))
        self.graph=nn.Linear(c,heads,bias=False)
        self.scale=nn.Parameter(torch.tensor(.8))
        self.out=nn.Sequential(nn.Linear(width,width),nn.Dropout(p))
        self.next=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Dropout(p),
              nn.Linear(2*width,width),nn.Dropout(p))
    def forward(self,x,features):
        n,m,d=x.shape
        q,k,v=self.linear(x).view(n,m,3,self.h,self.r).permute(2,0,3,1,4).unbind(0)
        weight=(q@k.transpose(2,3))*(self.r**-.5)+self.scale*self.graph(features).permute(0,3,1,2)
        att=weight.softmax(3)@v
        z=x+self.out(att.transpose(1,2).reshape(n,m,d))
        return z+self.next(z)
class Panel(nn.Module):
    def __init__(self,features,channels,h=96,layers=2,heads=4,p=.16):
        super().__init__()
        self.evidence=nn.Sequential(nn.Linear(features,h),nn.LayerNorm(h),nn.GELU())
        self.gate=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,h),nn.Sigmoid())
        self.units=nn.ModuleList([Interact(h,heads,channels,p)for i in range(layers)])
        self.read=nn.Sequential(nn.LayerNorm(2*h),nn.Linear(2*h,h),nn.GELU(),nn.Dropout(p),nn.Linear(h,len(TASKS)))
        self.bypass=nn.Linear(features,len(TASKS))
        self.offsets=nn.Parameter(torch.tensor([-3.5,-3.9,-2.8,.8,-3.8,0.,0.]))
        self.p=.09
    def forward(self,x,relation):
        if self.training:
            x=x*F.dropout(torch.ones_like(x[:,:1]),self.p,training=True)
        local=self.evidence(x)
        gate=self.gate(local.mean(1,keepdim=True))
        z=local*(.65+gate)
        for unit in self.units:z=unit(z,relation)
        return self.read(torch.cat([z,local],2))+self.bypass(x)+self.offsets
def objective(pred,y,totals,weights):
    active,weak,assay,sign,utility,order,select=pred.unbind(2)
    hit=(y>0).float();miss=(y<0).float();measured=hit+miss
    norm=totals.clamp_min(1.)
    m=measured.sum(1).clamp_min(1.)
    def ce(x,v):return F.softplus(x)-v*x
    literal=(ce(active,hit).sum(1)+.46*ce(weak,miss).sum(1)+.51*ce(assay,measured).sum(1))/m.pow(.7)
    status=(ce(sign,hit)*measured).sum(1)/m
    share=ce(utility,hit/norm[:,None]).sum(1)
    listwise=-(F.log_softmax(order,1)*hit).sum(1)/norm
    harmful=(F.softmax(select,1)*miss).sum(1)
    # Dynamic emphasis follows the model's current exposure at the
    # first, third and tenth slots. The target signs set the direction
    # only for pairs in the training roles.
    with torch.no_grad():
        permutation=torch.argsort(select,1,descending=True)
        rank=permutation.argsort(1).float()
        discount=1./(1.+rank)+.31*(rank<3)+.10*(rank<10)
        delta=torch.abs(discount[:,:,None]-discount[:,None,:])
        good=hit[:,:,None]*(1-hit[:,None,:])
        difficult=1.+1.18*miss[:,None,:]+.34*(rank[:,None,:]<4)
        scope=good*(.021+delta)*difficult
        norm0=scope.sum((1,2)).clamp_min(1.)
    risk=(scope*F.softplus(select[:,None,:]-select[:,:,None])).sum((1,2))/norm0
    value=.16*literal+.7*status+.16*share+.73*listwise+.30*harmful+.97*risk
    return (value*weights).mean(),torch.stack([v.detach().mean()for v in (literal,status,share,listwise,harmful,risk)])
def make_batch(z,view,relation):
    target=np.searchsorted(z.axis,z.ids);EQ(z.axis[target],z.ids)
    protein=torch.from_numpy(target)
    def batch(index):
        t=protein[index]
        pairs=relation.matrix[t[:,:,None],t[:,None,:]]
        return view.x[index],pairs
    return batch

@torch.inference_mode()
def emit(model,rows,dataset,z,view,root,step,timeline,protocol):
    model.eval()
    selected=np.flatnonzero(rows.test)
    idx=torch.from_numpy(selected)
    raw=torch.cat([model(*dataset(t))for t in idx.split(256)],0).numpy()
    assert np.isfinite(raw).all()and raw.shape==(len(idx),32,len(TASKS))
    # Numerical batch effects are bounded by an independent singleton pass.
    singles=torch.cat([model(*dataset(t[None]))for t in idx[::347]],0).numpy()
    effect=float(np.abs(raw[::347]-singles).max());assert effect<.001
    order=torch.arange(31,-1,-1)
    xx,gg=dataset(idx[:32])
    back=model(xx[:,order],gg[:,order][:,:,order])[:,order].numpy()
    permute=float(np.abs(raw[:32]-back).max());assert permute<.001
    tag='e'+str(step)
    body=dict(predictions=raw,ids=z.ids[selected],axis=z.axis,q=z.q[selected])
    save=root/(tag+'.npz')
    atomic(save,lambda f:np.savez_compressed(f,**body))
    weights=root/(tag+'.pt')
    atomic(weights,lambda f:torch.save(dict(network=model.state_dict(),mean=view.mu,scale=view.sd),f))
    memo=root/(tag+'.json')
    record(memo,dict(procedure=protocol,epoch=step,history=timeline,model=sha(weights),payload=sha(save),
            fields={k:digest(v)for k,v in body.items()},singleton=effect,permutation=permute))
    log(z.mode,'sealed',step,sha(memo),effect,permute)
    return sha(memo)
def optimize(z,rows,view,interactions,cfg,root,registration):
    seed=cfg.seed+z.role_id
    torch.manual_seed(seed)
    total=cfg.epochs
    settings=dict(features=len(view.names),channels=len(interactions.sources),h=cfg.width,
                    layers=cfg.layers,heads=4,p=.16)
    model=Panel(**settings)
    avg=copy.deepcopy(model).requires_grad_(False)
    train=torch.from_numpy(np.flatnonzero(rows.fit))
    target=torch.from_numpy(rows.truth)
    tot=torch.from_numpy(rows.total.astype('f'))
    weight=torch.from_numpy(rows.size.astype('f')).pow(-.30)
    weight/=weight.mean()
    get_batch=make_batch(z,view,interactions)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0011,weight_decay=.041,betas=(.9,.98))
    rounds=math.ceil(len(train)/cfg.batch)
    plan=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0012,total_steps=total*rounds,
               pct_start=.13,div_factor=6.,final_div_factor=16.)
    manifest=dict(inputs=registration,features=view.names,relation=interactions.sources,values=interactions.anchor,
        network=settings,heads=list(TASKS),options=vars(cfg),role=z.role_id,mode=z.mode,seed=seed,train=len(train),held_signs=0,
        counters=rows.proof,roster=digest(z.q),training=digest(z.q[rows.fit]),test=digest(z.q[rows.test]),
        code=sha(Path(__file__)),job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    header=root/'protocol.json';record(header,manifest)
    receipt=sha(header)
    start=int(1);timeline=[];results={}
    last=root/'progress.json'
    if last.is_file():
        memo=json.loads(last.read_bytes())
        assert memo['protocol']==receipt
        binary=root/('resume'+str(memo['slot'])+'.pt')
        assert sha(binary)==memo['file']
        data0=torch.load(binary,map_location='cpu',weights_only=True)
        model.load_state_dict(data0['fit']);avg.load_state_dict(data0['average'])
        optimizer.load_state_dict(data0['optimizer']);plan.load_state_dict(data0['plan'])
        torch.set_rng_state(data0['rng'])
        timeline,results,start=memo['history'],memo['models'],memo['epoch']+1
    log('starting',z.mode,z.role_id,settings,rounds)
    for epoch in range(start,total+1):
        t=time.monotonic()
        model.train()
        acc=torch.zeros(7)
        for j,ids in enumerate(torch.randperm(len(train)).split(cfg.batch)):
            optimizer.zero_grad(set_to_none=True)
            raw=model(*get_batch(train[ids]))
            loss,parts=objective(raw,target[ids],tot[ids],weight[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();plan.step()
            with torch.no_grad():
                rate=min(.976,1.-1./max(1,(epoch-1)*rounds+j+1))
                for current,live in zip(avg.parameters(),model.parameters()):current.lerp_(live,1.-rate)
            acc[0]+=loss.detach();acc[1:]+=parts
            if epoch==1 and j==5:log('timing',z.mode,j,round(time.monotonic()-t,3))
        means=(acc/rounds).tolist()
        assert np.isfinite(means).all()
        timeline.append(dict(epoch=epoch,loss=means,seconds=time.monotonic()-t))
        log('epoch',z.mode,epoch,round(means[0],6),round(time.monotonic()-t,2))
        if epoch in {5,11,18,total}:
            results[str(epoch)]=emit(avg,rows,get_batch,z,view,root,epoch,timeline,receipt)
        if epoch%3==0 or epoch==total:
            slot=(epoch//3)%2
            binary=root/('resume'+str(slot)+'.pt')
            atomic(binary,lambda f:torch.save(dict(fit=model.state_dict(),average=avg.state_dict(),
                optimizer=optimizer.state_dict(),plan=plan.state_dict(),rng=torch.get_rng_state()),f))
            record(last,dict(epoch=epoch,protocol=receipt,slot=slot,file=sha(binary),history=timeline,models=results))
    return dict(protocol=receipt,traces=results,history=sha(last))
def task(d,mode,cfg,root,threads):
    key=cfg.joint if mode=='joint'else cfg.ind
    study=archive(d,key,threads)
    base=verified('rkPanelA',mode,cfg.role)
    z=assemble(base,study,EXTRA,'none')
    note=dict(entry=base.source,profiles=base.pins,registration=study.references,
              evidence=digest(z.x),candidates=digest(z.ids),data=ARCHIVE,labels=LATER,source=proof())
    del study,base
    rows=truth(z)
    view=normalize(z,rows);del z.x
    graph0=interactions(d,cfg.relations)
    dest=root/mode;dest.mkdir(exist_ok=True)
    return optimize(z,rows,view,graph0,cfg,dest,note)
def run():
    p=argparse.ArgumentParser()
    p.add_argument('role',type=int,choices=range(4))
    p.add_argument('--ind',default='rkReachB');p.add_argument('--joint',default='rkReachD')
    p.add_argument('--modes',nargs='+',default=['ind','joint'])
    p.add_argument('--seed',type=int,default=73818);p.add_argument('--batch',type=int,default=288)
    p.add_argument('--width',type=int,default=96);p.add_argument('--layers',type=int,default=2)
    p.add_argument('--relations',choices=['real','shuffled','neutral'],default='real')
    p.add_argument('--epochs',type=int,default=24)
    c=p.parse_args()
    root,temp=folder(os.environ['UNIT'])
    for path in (root,temp):path.mkdir(exist_ok=True,parents=True)
    d=registered();threads=int(os.environ['THREADS'])
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    studies={}
    for mode in c.modes:
        assert mode in ('ind','joint')
        studies[mode]=task(d,mode,c,root,threads)
        gc.collect()
    marker=root/'assembled.json';record(marker,dict(hold=c.role,actions=studies,held_signs=0,code=sha(Path(__file__)),
       job=os.environ['PBS_JOBID'],release=os.environ['REL']))
    log('verified',sha(marker))
if __name__=='__main__':run()
