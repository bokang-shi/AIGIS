"""Contextual mixtures of receptor-specific evidence for retrieval.

Families of chemical, pharmacological, nomination and relationship evidence
have separate encoders. A candidate can attend to its own evidence families
and to competing receptors. The agreement network predicts per-candidate
expert reliability, while a separate signed interaction path controls swaps.
A smooth AP and measured weak penalty train the order alongside its sign.
"""
from receptor_set22 import *
def pathways(names):
    def home(k):
        if k.startswith('native_'):return 'fitted'
        if k.startswith('graph_chemical_'):return 'chemical'
        if k.startswith(('graph_documented_','graph_through19_')):return 'calendar'
        if k.startswith(('graph_common_','graph_no_bitset_')):return 'molecular'
        if k.startswith(('graph_','contrast_','xgraph_')):return 'alternates'
        if k.startswith(('annual_a','xannual_')):return 'measured'
        if k.startswith('annual_b'):return 'collective'
        if k.startswith('scan_'):return 'exhaustive'
        if k.startswith(('route_','library_')):return 'messaging'
        if k.startswith(('related_','previous_')):return 'history'
        if k.startswith(('history_','pressure_')):return 'support'
        return 'source'
    table={}
    for index,k in enumerate(names):table.setdefault(home(k),[]).append(index)
    assert len(table)>=9 and sorted(sum(table.values(),[]))==list(range(len(names)))
    return dict(sorted(table.items()))
class Coalition(nn.Module):
    def __init__(self,partitions,channels,h=112,layers=2,heads=4,p=.21):
        super().__init__()
        w=28
        count=len(partitions)
        self.register_buffer('index',torch.tensor(sum(partitions.values(),[])))
        self.subsets=list(map(len,partitions.values()))
        self.sources=nn.ModuleList([nn.Linear(length,w)for length in self.subsets])
        self.modality=nn.Parameter(torch.randn(count,w)*.1)
        self.weigh=nn.Sequential(nn.Linear(3*w,w),nn.SiLU(),nn.Linear(w,3))
        self.individual=nn.Sequential(nn.LayerNorm(w),nn.SiLU(),nn.Linear(w,len(TASKS)))
        self.encoder=nn.Sequential(nn.Linear(count*w,h),nn.LayerNorm(h),nn.SiLU())
        self.coalition=nn.Sequential(nn.Linear(w*3,h),nn.LayerNorm(h),nn.SiLU())
        self.coverage=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,h),nn.Sigmoid())
        self.conversation=nn.ModuleList([Interact(h,heads,channels,p)for _ in range(layers)])
        self.control=nn.Sequential(nn.Linear(2*h,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(p),
            nn.Linear(h,len(TASKS)))
        self.shortcut=nn.Linear(sum(self.subsets),len(TASKS),bias=False)
        nn.init.zeros_(self.shortcut.weight)
        self.prior=nn.Parameter(torch.tensor([-3.65,-4.3,-2.7,.65,-3.8,0.,0.]))
    def forward(self,x,rel):
        n,m,_=x.shape
        if self.training:
            x=x*F.dropout(torch.ones_like(x[:,:1]),p=.085,training=True)
        parts=torch.index_select(x,2,self.index).split(self.subsets,dim=2)
        local=torch.stack([layer(v)for layer,v in zip(self.sources,parts)],2)
        local=F.silu(local+self.modality)
        if self.training:
            local=local*F.dropout(torch.ones_like(local[:,:1,:,:1]),p=.14,training=True)
        context=local.mean(1,keepdim=True)
        best=local.amax(1,keepdim=True)
        votes=self.weigh(torch.cat([local,local-context,local-best],3)).softmax(2)
        pooled=(votes.transpose(2,3)@local).flatten(2)
        direct=self.encoder(local.flatten(2))
        integrated=self.coalition(pooled)
        gate=self.coverage(torch.cat([integrated,direct],2))
        centre=gate*direct+(1.-gate)*integrated
        state=centre
        for layer in self.conversation:state=layer(state,rel)
        shallow=(votes.mean(3,keepdim=True)*self.individual(local)).sum(2)
        return self.control(torch.cat([state,centre],2))+self.prior+shallow+.25*self.shortcut(x)
def criterion(pred,y,totals,weights,charge):
    hit=(y>0).float();weak=(y<0).float()
    truth=hit+weak;cnt=truth.sum(1).clamp_min(1.)
    denom=totals.clamp_min(1.)
    active,negative,measured,sign,utility,order,choice=pred.unbind(2)
    def ce(x,t):return F.softplus(x)-t*x
    proper=(ce(active,hit)+.5*ce(negative,weak)+.5*ce(measured,truth)).sum(1)/cnt.pow(.68)
    conditional=(ce(sign,hit)*truth).sum(1)/cnt
    mass=ce(utility,hit/denom[:,None]).sum(1)
    # The query-symmetric listwise term separates truly recorded weak
    # interactions from alternatives lacking laboratory measurements.
    target=hit/hit.sum(1,keepdim=True).clamp_min(1.)
    relative=-(target*F.log_softmax(order,1)).sum(1)
    temperature=.58
    match=choice[:,None,:]-choice[:,:,None]
    ahead=torch.sigmoid(match/temperature)
    ordinal=.5+ahead.sum(2)
    numerator=.5*hit+(ahead*hit[:,None,:]).sum(2)
    inclusion=torch.sigmoid((10.5-ordinal)/.55)
    correct=(inclusion*numerator*hit/ordinal).sum(1)/denom
    risk=(inclusion*weak*(1./ordinal+.20)).sum(1)/cnt.pow(.57)
    with torch.no_grad():
        hard=hit[:,:,None]*(1.-hit[:,None,:])
        direction=hard*(.045+1./ordinal[:,None,:]+.50*weak[:,None,:])
    contrast=(direction*F.softplus(match)).sum((1,2))/direction.sum((1,2)).clamp_min(1.)
    objective=.20*proper+.52*conditional+.11*mass+.71*relative+.65*(1.-correct)+charge*risk+.79*contrast
    return (weights*objective).mean(),torch.stack([v.detach().mean()for v in (proper,conditional,mass,relative,correct,risk)])
def optimize(z,rows,view,interactions,cfg,root,registration):
    seed=cfg.seed+z.role_id
    torch.manual_seed(seed)
    total=cfg.epochs
    settings=dict(partitions=pathways(view.names),channels=len(interactions.sources),h=cfg.width,
                    layers=cfg.layers,heads=4,p=.22)
    model=Coalition(**settings)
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
    manifest=dict(inputs=registration,base=sha(Path(__file__).with_name('receptor_set22.py')),features=view.names,relation=interactions.sources,values=interactions.anchor,
        network=settings,heads=list(TASKS),options=vars(cfg),role=z.role_id,mode=z.mode,seed=seed,train=len(train),held_signs=0,
        counters=rows.proof,roster=digest(z.q),training=digest(z.q[rows.fit]),test=digest(z.q[rows.test]),
        code=sha(Path(__file__)),job=os.environ['PBS_JOBID'],release=os.environ['REL'])
    header=root/'protocol.json';record(header,manifest)
    receipt=sha(header)
    start=int(1);timeline=[];results={}
    scratch=folder(os.environ['UNIT'])[1]/z.mode;scratch.mkdir(exist_ok=True)
    last=scratch/'progress.json'
    if last.is_file():
        memo=json.loads(last.read_bytes())
        assert memo['protocol']==receipt
        binary=scratch/('resume'+str(memo['slot'])+'.pt')
        assert sha(binary)==memo['file']
        data0=torch.load(binary,map_location='cpu',weights_only=True)
        model.load_state_dict(data0['fit']);avg.load_state_dict(data0['average'])
        optimizer.load_state_dict(data0['optimizer']);plan.load_state_dict(data0['plan'])
        torch.set_rng_state(data0['rng'])
        timeline,results,start=memo['history'],memo['models'],memo['epoch']+1
    log('starting',z.mode,z.role_id,settings['h'],rounds)
    for epoch in range(start,total+1):
        t=time.monotonic()
        model.train()
        acc=torch.zeros(7)
        for j,ids in enumerate(torch.randperm(len(train)).split(cfg.batch)):
            optimizer.zero_grad(set_to_none=True)
            raw=model(*get_batch(train[ids]))
            loss,parts=criterion(raw,target[ids],tot[ids],weight[ids],cfg.charge)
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
        if epoch in {4,8,12,total}:
            results[str(epoch)]=emit(avg,rows,get_batch,z,view,root,epoch,timeline,receipt)
        if epoch%3==0 or epoch==total:
            slot=(epoch//3)%2
            binary=scratch/('resume'+str(slot)+'.pt')
            atomic(binary,lambda f:torch.save(dict(fit=model.state_dict(),average=avg.state_dict(),
                optimizer=optimizer.state_dict(),plan=plan.state_dict(),rng=torch.get_rng_state()),f))
            record(last,dict(epoch=epoch,protocol=receipt,slot=slot,file=sha(binary),history=timeline,models=results))
    record(root/'progress.json',json.loads(last.read_bytes()))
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
    p.add_argument('--seed',type=int,default=284641);p.add_argument('--batch',type=int,default=224)
    p.add_argument('--width',type=int,default=112);p.add_argument('--layers',type=int,default=2)
    p.add_argument('--relations',choices=['real','shuffled','neutral'],default='real')
    p.add_argument('--epochs',type=int,default=17);p.add_argument('--charge',type=float,default=.36)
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
