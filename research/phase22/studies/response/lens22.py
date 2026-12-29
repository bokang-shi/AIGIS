"""Receptor-conditioned chemistry and matched quantitative preferences in the D history."""
import os,time,sys,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import fraction22 as f
import landmark22 as m
from fraction22 import ROOT,BASE,SCR,CHANNELS,T,Q,sha,note,log,ARMS
from landmark22 import THREADS,PLAN,PREVIOUS
import math
import torch.nn.functional as F
from fraction22 import MATCH,DOSE,sample,estimates,block
import field22 as common
ARCH='df51ecf07b76e68aaed8beb549c8cdad8086a32202270c616591eb3287f30f46'
RULE=Path(__file__).with_name('CONTRAST.md')
# biology, percentage setting, amount weights, reversal emphasis, attention, add contrast
OPTIONS={
    'context':('aligned','inhibition',.35,.35,2.65,True,True),
    'pooled':('aligned','inhibition',.35,.35,2.65,False,True),
    'base':('aligned','inhibition',.35,.35,2.65,True,False),
    'chemical':('none','inhibition',.35,.35,2.65,True,True),
    'reassigned':('reassigned','inhibition',.35,.35,2.65,True,True),
    'silent':('aligned','inhibition',0.,0.,2.65,True,True),
}
SEEDS=[460411,707717,820957,987613]
class Lens(nn.Module):
    def __init__(self,documents,adaptive,width=80):
        super().__init__()
        self.adaptive=adaptive
        self.expert=nn.Parameter(torch.randn(5,192,width)*.065)
        self.view=nn.Parameter(torch.randn(5,width)*.12)
        self.norm=nn.LayerNorm(width)
        self.bio=nn.Sequential(nn.Linear(192,128),nn.LayerNorm(128),nn.SiLU(),
                               nn.Dropout(.12),nn.Linear(128,width))
        self.owner=nn.Embedding(T,width)
        self.endpoint=nn.Embedding(4,width)
        self.attend=nn.Linear(width,width)
        self.prot=nn.LayerNorm(width)
        self.lig=nn.Sequential(nn.Linear(width*2,width),nn.LayerNorm(width),nn.SiLU(),
                              nn.Dropout(.14),nn.Linear(width,width),nn.LayerNorm(width))
        self.pair=nn.Sequential(nn.Linear(width*3,152,bias=False),nn.LayerNorm(152),
              nn.SiLU(),nn.Dropout(.13),nn.Linear(152,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,6))
        self.marginal=nn.Linear(width*2,6,bias=False)
        self.origin=nn.Embedding(documents,1)
        self.category=nn.Embedding(2,1)
        nn.init.zeros_(self.origin.weight);nn.init.zeros_(self.category.weight)
    def encode(self,x):
        v=torch.bmm(x.reshape(-1,5,192).transpose(0,1),self.expert).transpose(0,1)
        return F.silu(self.norm(v+self.view))
    def targets(self,bio):
        return self.prot(self.owner.weight+.91*self.bio(bio))
    def predict(self,x,p,e):
        a=self.endpoint(e)
        query=self.attend(p+.55*a).tanh()
        wt=(query[:,None]*x).sum(-1)*.205
        if not self.adaptive:wt=wt*0.
        mix=(x*wt.softmax(1)[:,:,None]).sum(1)
        h=self.lig(torch.cat([x.mean(1),mix],1))
        r=p+.35*a
        u=h*r
        return self.pair(torch.cat([u,h+r,a],1))+.36*self.marginal(torch.cat([h,r],1))
    def forward(self,x,p,e):
        return self.predict(self.encode(x),p,e)
def additional(d,inputs):
    # Construct pairs from within-study measurements. Compare distinct partners
    # without crossing molecules when the ligand is fixed, or vice versa.
    path=SCR/inputs/'doc.npy'
    card=json.loads((ROOT/'results/response'/inputs/'verified.json').read_bytes())
    assert sha(path)==card['arrays']['doc']
    doc=np.load(path,allow_pickle=False)
    m,t,e=d.complex.numpy().T
    value=d.value.numpy();c=d.limit.numpy()
    assert set(np.unique(c))<={-1.,0.,1.}and len(doc)==len(m)
    chosen=[];pins={}
    for j,(same,other)in enumerate(((m,t),(t,m))):
        group=np.column_stack([doc,e,same])
        keys,ix,n=np.unique(group,axis=0,return_inverse=True,return_counts=True)
        ix=ix.ravel()
        order=np.argsort(ix,kind='stable')
        size=np.minimum(n*4,112)*(n>1)
        g=np.repeat(np.arange(len(n)),size)
        rng=np.random.default_rng(134112+j)
        start=n.cumsum()-n
        a=order[start[g]+rng.integers(n[g])]
        b=order[start[g]+rng.integers(n[g])]
        high=np.where(value[a]>value[b],a,b)
        low=np.where(value[a]>value[b],b,a)
        use=(other[high]!=other[low])&(c[high]>=0)&(c[low]<=0)&(value[high]-value[low]>=.50)
        data=np.unique(np.column_stack((high[use],low[use],g[use])),axis=0)
        good,bad=data[:,:2].T
        assert np.array_equal(group[good],group[bad])and len(data)>200
        assert (value[good]-value[bad]>=.50).all()
        chosen.append(block(data,'cpu'))
        pins[str(j)]=dict(n=len(good),groups=int(len(chosen[-1][1])),
                    exact=int(((c[good]==0)&(c[bad]==0)).sum()),
                    sha=__import__('hashlib').sha256(data.astype('<i8').tobytes()).hexdigest())
    d.extra=chosen
    return pins
def trial(net,d,ix,settings):
    protein,mode,wt,other,factor,attention,supervise=settings
    n=len(ix)
    itm=[d.complex[ix]]
    pairs=[]
    for g in (d.byquery,d.bytarget):
        ids=sample(g,MATCH)
        repeated=d.complex[ids.flatten()]
        assert repeated.shape==(2*MATCH,3)
        pairs.append(repeated)
    first,second,ep,x,y=sample(d.both,MATCH).T
    pair=torch.stack([torch.stack([first,first,second,second],1),torch.stack([x,y,y,x],1),
                      ep[:,None].expand(-1,4)],2).reshape(-1,3)
    itm.extend(pairs+[pair])
    extra=torch.cat([sample(g,MATCH) for g in d.extra])
    itm.append(d.complex[extra.flatten()])
    perc=torch.cat([r[torch.randint(len(r),(DOSE,),device=ix.device)]for r in d.samples])
    itm.append(d.tested[perc])
    m,t,e=torch.cat(itm).T
    with torch.autocast(device_type=ix.device.type,dtype=torch.bfloat16,enabled=ix.is_cuda):
        outputs=net(common.coordinates(d,m),net.targets(d.bio[protein])[t],e)
    mu,sd,margin,score,shift,slope=estimates(outputs)
    residual=(d.value[ix]-mu[:n])/sd[:n]
    # A logistic location model handles censored endpoints without replacing a
    # reported bound by a point measurement. Positive bounds are lower bounds.
    exact=sd[:n].log()+F.softplus(residual)+F.softplus(-residual)
    c=d.limit[ix]
    logloss=torch.where(c==0,exact,F.softplus(c*residual))
    w=d.weight[ix]
    ll=(logloss*w).sum()/w.sum()
    known=d.activity[ix].abs()*w
    activity=(F.softplus(-d.activity[ix]*margin[:n])*known).sum()/known.sum().clamp_min(1.)
    a=score[n:n+MATCH*8].view(-1,2)
    gap=a[:,0]-a[:,1]
    first,second,third=gap.split([MATCH,MATCH,2*MATCH])
    ligand=F.softplus(-.77*first).mean()
    target=F.softplus(-.77*second).mean()
    switch=F.softplus(-.54*third.reshape(MATCH,2).sum(1)).mean()
    steps=mu[-2*DOSE:]+.35*torch.tanh(shift[-2*DOSE:])
    offset=net.origin(d.doc[perc]).flatten()
    category=net.category(d.condition[perc]).flatten()
    amount=d.amount[perc] if mode!='constant' else d.amount[perc]*0
    exposure=(steps+amount+.4*offset+.25*category)*math.log(10.)*(.48+.95*torch.sigmoid(slope[-2*DOSE:]))
    loss=F.binary_cross_entropy_with_logits(exposure,d.fraction[mode][perc],reduction='none')
    tiled=loss+.017*offset.square()+.01*category.square()
    dose,standard=tiled.view(2,DOSE).mean(1)
    # Insist on the two individual choices as well as ordering the difference.
    row=third.reshape(MATCH,2)
    blockscore=a[2*MATCH:].view(MATCH,4)
    column=blockscore[:,:1]-blockscore[:,3:]
    column2=blockscore[:,2]-blockscore[:,1]
    both=.55*F.softplus(-.55*row).mean()+.45*F.softplus(-.55*torch.cat((column.flatten(),column2))).mean()
    k=n+MATCH*8
    new=mu[k:k+4*MATCH].view(-1,2)
    diff=new[:,0]-new[:,1]
    gap=(d.value[extra[:,0]]-d.value[extra[:,1]]).clamp(.5,4.)
    tied=d.limit[extra].abs().sum(1)==0
    target_delta=torch.where(tied,diff-gap,(diff-gap).clamp(max=0.))
    magnitude=F.smooth_l1_loss(target_delta,torch.zeros_like(diff))
    ordinal=F.softplus(-1.15*diff).mean()
    costs=torch.stack([ll,activity,ligand,target,switch,dose,standard,both,magnitude,ordinal])
    result=.65*ll+activity+.54*ligand+.38*target+.46*factor*switch+wt*dose+other*standard
    if supervise:result=result+.74*both+.39*magnitude+.29*ordinal
    return result,costs.detach()
def fit(inputs,features,tag,arm,seed,epochs):
    start=time.monotonic();assert sha(Path(f.__file__))==PREVIOUS
    seed=int(seed);epochs=int(epochs)
    torch.set_num_threads(THREADS);torch.set_num_interop_threads(1)
    d=f.history(inputs,'cpu')
    del d.x
    d.x=torch.empty(0)
    assert sha(Path(common.__file__))==ARCH
    mapping=common.rep(d,features)
    pairs=additional(d,inputs)
    log("RELATIVE",pairs)
    # The loss and f.all_pairs both request the same representation by chemical address.
    f.decode=common.coordinates
    settings=OPTIONS[arm]
    target=BASE/tag/f'{arm}_{seed}';target.mkdir(parents=True,exist_ok=True)
    work=SCR/tag/f'{arm}_{seed}';work.mkdir(parents=True,exist_ok=True)
    card=target/'issued.json';cursor=target/'progress.json'
    config=dict(inputs=inputs,source=sha(Path(__file__)),data=d.pin,seed=seed,arm=arm,number=features,projection=mapping,
                plan=sha(RULE),layers=ARCH,relative=pairs,settings=list(settings),epochs=epochs,parent=PREVIOUS,threads=THREADS)
    if card.exists():
        closed=json.loads(card.read_bytes());assert closed['cfg']==config
        for fname,h in closed['archive'].items():assert sha(work/fname)==h
        for fname,h in closed['checkpoints'].items():assert sha(target/fname)==h
        return
    torch.manual_seed(seed)
    net=Lens(d.nsource,settings[5])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.018,foreach=True)
    begin=1;losses=[];files={}
    if cursor.exists():
        status=json.loads(cursor.read_bytes());assert status['cfg']==config
        files=status['checkpoints'];last=target/status['latest']
        assert sha(last)==files[last.name]
        state=torch.load(last,weights_only=True,map_location='cpu')
        net.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['rng'])
        begin=state['epoch']+1;losses=state['log']
    log('START',arm,seed,begin,round(time.monotonic()-start,2))
    for epoch in range(begin,epochs+1):
        net.train();history=[]
        for k,batch in enumerate(torch.randperm(d.a).split(f.BS)):
            progress=(epoch-1+k*f.BS/d.a)/epochs
            for g in opt.param_groups:g['lr']=.000075+.00225*min(.24+progress*15.,1.)*(1.-progress)**.72
            opt.zero_grad(set_to_none=True)
            obj,terms=trial(net,d,batch,settings)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step();history.append(terms)
            if epoch==begin and k in (0,15,63):
                log('BATCH',k,round(float(obj.detach()),4),round(time.monotonic()-start,2))
        measures=torch.stack(history).mean(0).tolist()
        assert np.isfinite(measures).all()
        losses.append(measures)
        log('EPOCH',arm,seed,epoch,np.round(measures,4).tolist(),round(time.monotonic()-start,2))
        if epoch in {2,6,12,epochs}:
            file=target/f'epoch{epoch}.pt';tmp=file.with_suffix('.partial')
            torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),epoch=epoch,log=losses),tmp)
            tmp.replace(file);files[file.name]=sha(file)
            note(cursor,dict(cfg=config,latest=file.name,checkpoints=files))
    restored=Lens(d.nsource,settings[5])
    final=target/f'epoch{epochs}.pt'
    restored.load_state_dict(torch.load(final,weights_only=True,map_location='cpu')['model'])
    net.eval();restored.eval()
    with torch.no_grad():
        probe=common.coordinates(d,torch.arange(137));assert torch.equal(net.encode(probe),restored.encode(probe))
    grid=f.all_pairs(restored,d,settings)
    path=work/f'epoch{epochs}.npy';tmp=path.with_suffix('.partial')
    with tmp.open('wb')as h:np.save(h,grid)
    tmp.replace(path)
    info=dict(cfg=config,checkpoints=files,archive={path.name:sha(path)},program=os.environ['REL'],job=os.environ['PBS_JOBID'],
              order=CHANNELS,training=losses,held_labels=False,seconds=time.monotonic()-start,version=str(torch.__version__))
    log('VALID',arm,seed,note(card,info))
if __name__=='__main__':
    label,arms,rep,index,epochs=sys.argv[1:]
    step=int(os.environ.get('SLOT','1'))-1 if rep=='AUTO' else int(rep)
    arm=arms.split(',')[int(index)-1]
    with threadpool_limits(1,user_api='blas'):
        fit('amountA','frMapA',label,arm,SEEDS[step],int(epochs))
