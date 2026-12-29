"""Concentration-aware pharmacology with a shared response representation.

Only the historical bank can supply an endpoint, interval or assay response.
Each trained model emits complete matrices before a separate grader receives
the addresses for retrospective comparisons.
"""
import os,sys,time,math,json
from pathlib import Path
from types import SimpleNamespace as Box
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from slice22 import ROOT,BASE,sha
HISTORY='a550c661a4db17d83e3b6e84236f3f60c4d25a36efacf1deaa2c5f36f0fdca66'
INPUT='f03ac6d9fc42587dfefabd39c2fe3d84e94cf46e1e3ac41f9fe8739699647abc'
SCR=Path(os.environ['SCR'])/'response'
Q=573;T=2607
BS=3072
DOSE=896
MATCH=256
CHANNELS=['Ki','Kd','IC50','EC50']
# Protein features, dose assignment, two-dose weight, other weight, ordering emphasis
ARMS={
    'basic':('aligned','inhibition',0.,0.,1.),
    'curve':('aligned','inhibition',.7,0.,1.),
    'texts':('aligned','inhibition',0.,.55,1.),
    'complete':('aligned','inhibition',.45,.4,1.),
    'chemical':('none','inhibition',.45,.4,1.),
    'relabel':('reassigned','inhibition',.45,.4,1.),
    'scramble':('aligned','shuffle',.45,.4,1.),
    'moved':('aligned','swap',.45,.4,1.),
    'special':('aligned','inhibition',1.,.45,1.85),
    'ordered':('aligned','inhibition',.35,.35,2.65),
    'hybrid':('nocavity','inhibition',.45,.4,1.),
    'censor':('aligned','constant',.45,.4,1.),
}
def log(*items):print(time.strftime('%FT%TZ',time.gmtime()),*items,flush=True)
def note(f,v):
    tmp=f.with_suffix('.w')
    tmp.write_text(json.dumps(v,sort_keys=True,indent=1,allow_nan=False)+'\n')
    tmp.replace(f)
    return sha(f)
def block(a,device):
    _,ix,n=np.unique(a[:,-1],return_inverse=True,return_counts=True)
    order=np.argsort(ix.ravel(),kind='stable')
    y=torch.as_tensor(np.ascontiguousarray(a[order,:-1]),device=device,dtype=torch.long)
    n=torch.as_tensor(n,device=device)
    return y,n,n.cumsum(0)-n
def sample(g,k):
    data,n,start=g
    q=torch.randint(len(n),(k,),device=n.device)
    return data[start[q]+(torch.rand(k,device=n.device)*n[q]).long()]
def history(inputs,device):
    m=ROOT/'results/response'/inputs/'verified.json'
    card=json.loads(m.read_bytes())
    assert card['source']==HISTORY and card['amounts']==INPUT and not card['held_labels']
    assert card['concentration']==639648 and card['train_molecules']==328029 and card['test_molecules']==Q
    assert card['titration']==59933 and card['additional']==50499
    def raw(k):
        p=SCR/inputs/(k+'.npy')
        assert sha(p)==card['arrays'][k]
        return np.load(p,allow_pickle=False)
    def tensor(q,dtype=torch.long):return torch.as_tensor(q,device=device,dtype=dtype)
    a=Box(n=card['train_molecules'],pin=sha(m))
    a.x=tensor(raw('x'),torch.uint8)
    a.bits=tensor(np.arange(8),torch.uint8)
    assert a.x.shape==(a.n+Q,5,256)
    a.a=card['concentration']
    m=raw('m');t=raw('target');e=raw('endpoint')
    a.complex=tensor(np.column_stack([m,t,e]))
    a.limit=tensor(raw('limit'),torch.float)
    a.activity=tensor(raw('activity'),torch.float)
    a.value=tensor(raw('value').clip(-4.,6.),torch.float)
    _,v,n=np.unique(m*(T*4)+t*4+e,return_inverse=True,return_counts=True)
    weight=(np.bincount(m)[m]+.5)**-.25*(np.bincount(t)[t]+16.)**-.14/n[v.ravel()]
    weight*=np.bincount(e)[e]**-.27
    a.weight=tensor((weight/weight.mean()).clip(.03,8.),torch.float)
    a.byquery=block(raw('compare_mol'),device)
    a.bytarget=block(raw('compare_prot'),device)
    m1,m2,ep,left,right=raw('opposed').T
    assert not np.any(m1==m2)and not np.any(left==right)
    a.both=block(np.column_stack([m1,m2,ep,left,right,ep*T*T+np.minimum(left,right)*T+np.maximum(left,right)]),device)
    a.bio={}
    seen=tensor(np.unique(t))
    for key,src in [('aligned','biology'),('nocavity','nocavity')]:
        vec=tensor(raw(src),torch.float)
        vec=(vec-vec[seen].mean(0))/vec[seen].std(0).clamp_min(.00001)
        a.bio[key]=vec.clamp(-6.,6.)
    a.bio['none']=a.bio['aligned']*0
    a.bio['reassigned']=a.bio['aligned'][tensor(np.random.default_rng(709611).permutation(T))]
    # Unknown assay offsets are fitted and strongly regularised on the source
    # only. Numeric concentration is always separate from the response fraction.
    k=raw('pkind')
    _,doc=np.unique(raw('pdoc'),return_inverse=True)
    a.nsource=int(doc.max()+1)
    a.doc=tensor(doc.ravel())
    a.amount=tensor(raw('amount')-3.5,torch.float)
    a.tested=tensor(np.column_stack([raw('pm'),raw('pt'),np.full(len(k),2)]))
    a.fraction={key:tensor(raw(key),torch.float)for key in ['inhibition','shuffle','swap']}
    a.fraction['constant']=a.fraction['inhibition']
    a.condition=tensor(raw('pk'))
    a.samples=[tensor(np.flatnonzero(k==int(flag)))for flag in [True,False]]
    assert a.complex[:,0].max()<a.n and a.tested[:,0].max()<a.n and a.tested[:,1].max()<T
    return a
def decode(a,q):
    packed=a.x[q]
    x=((packed[:,:,:,None]>>a.bits)&1).flatten(2).float()
    return x/(x.sum(2,keepdim=True)+4.).sqrt()*9.
class Response(nn.Module):
    def __init__(self,nsource,h=192):
        super().__init__()
        self.chem=nn.Parameter(torch.empty(5,2048,144))
        nn.init.normal_(self.chem,0.,.048)
        self.register_buffer('views',torch.arange(5))
        self.mix=nn.Sequential(nn.LayerNorm(5*144),nn.Linear(5*144,384),nn.SiLU(),nn.Dropout(.19),
                      nn.Linear(384,h),nn.LayerNorm(h))
        self.receptor=nn.Embedding(T,h)
        self.bio=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,256),nn.SiLU(),nn.Dropout(.14),nn.Linear(256,h))
        self.endpoint=nn.Embedding(4,h)
        self.film=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2))
        self.queries=nn.Linear(h,h)
        self.field=nn.Sequential(nn.LayerNorm(h*3),nn.Linear(h*3,320),nn.SiLU(),nn.Dropout(.14),
                                 nn.Linear(320,h),nn.LayerNorm(h))
        self.lanes=nn.Sequential(nn.Linear(h,112),nn.SiLU(),nn.Linear(112,6))
        self.origin=nn.Embedding(nsource,1)
        self.category=nn.Embedding(2,1)
        nn.init.zeros_(self.origin.weight)
        nn.init.zeros_(self.category.weight)
    def encode(self,x):
        u=torch.bmm(x.transpose(0,1).contiguous(),self.chem).transpose(0,1)
        return self.mix(F.silu(u).flatten(1))
    def targets(self,bio):
        return self.receptor.weight+.88*self.bio(bio)
    def predict(self,x,p,e):
        e=self.endpoint(e)
        a,b=self.film(p+.35*e).chunk(2,1)
        q=self.queries(x)*(1.+.66*a.tanh())+b
        state=self.field(torch.cat([q,x*p,p+.5*e],1))
        return self.lanes(state).float()
    def forward(self,x,protein,e):
        return self.predict(self.encode(x),protein,e)
def estimates(output):
    mean,logwidth,binary,interaction,shift,gain=output.unbind(1)
    width=.32+1.5*torch.sigmoid(logwidth)
    margin=1.45*mean/width+.72*binary
    score=.56*margin+.75*interaction
    return mean,width,margin,score,shift,gain
def trial(net,d,ix,settings):
    protein,mode,wt,other,factor=settings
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
    perc=torch.cat([r[torch.randint(len(r),(DOSE,),device=ix.device)]for r in d.samples])
    itm.append(d.tested[perc])
    m,t,e=torch.cat(itm).T
    with torch.autocast(device_type=ix.device.type,dtype=torch.bfloat16,enabled=ix.is_cuda):
        outputs=net(decode(d,m),net.targets(d.bio[protein])[t],e)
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
    costs=torch.stack([ll,activity,ligand,target,switch,dose,standard])
    result=.65*ll+activity+.54*ligand+.38*target+.46*factor*switch+wt*dose+other*standard
    return result,costs.detach()
@torch.inference_mode()
def all_pairs(net,d,settings):
    net.eval()
    x=net.encode(decode(d,torch.arange(d.n,d.n+Q,device=d.x.device)))
    p=net.targets(d.bio[settings[0]])
    packets=[]
    for k in range(0,Q*T,14336):
        idx=torch.arange(k,min(k+14336,Q*T),device=d.x.device).repeat_interleave(4)
        e=torch.arange(4,device=d.x.device).repeat(len(idx)//4)
        parts=estimates(net.predict(x[idx//T],p[idx%T],e))
        score=torch.stack([parts[2],parts[0],parts[3]],1).view(-1,4,3)
        packets.append(score.cpu().numpy())
    out=np.concatenate(packets).reshape(Q,T,4,3)
    assert np.isfinite(out).all() and (out.std(axis=(0,1))>1.e-6).all()
    return out
def fit(bank,tag,d,arm,seed,epochs):
    path=BASE/tag/f'{arm}_{seed}'
    dest=SCR/tag/f'{arm}_{seed}'
    path.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    cfg=dict(inputs=bank,source=sha(Path(__file__)),data=d.pin,seed=seed,arm=arm,
         settings=list(ARMS[arm]),epochs=epochs,objective='dose and interval')
    complete=path/'issued.json';pointer=path/'progress.json'
    if complete.exists():
        rec=json.loads(complete.read_bytes());assert rec['cfg']==cfg
        assert all(sha(path/name)==h for name,h in rec['checkpoints'].items())
        assert all(sha(dest/name)==h for name,h in rec['archive'].items())
        return
    net=Response(d.nsource).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.016,fused=True)
    start=1;rows=[];files={};archives={}
    if pointer.exists():
        a=json.loads(pointer.read_bytes())
        assert a['cfg']==cfg and sha(path/a['latest'])==a['checkpoints'][a['latest']]
        rec=torch.load(path/a['latest'],weights_only=True,map_location='cpu')
        net.load_state_dict(rec['model']);opt.load_state_dict(rec['opt'])
        torch.cuda.set_rng_state(rec['rng'])
        start=rec['epoch']+1;rows=rec['rows'];files=a['checkpoints'];archives=a['archive']
    stamp=time.monotonic()
    for epoch in range(start,epochs+1):
        net.train()
        losses=[]
        for step,ix in enumerate(torch.randperm(d.a,device='cuda').split(BS)):
            progress=((epoch-1)+step*BS/d.a)/epochs
            lr=.00009+.00159*min(.22+progress*18.,1.)*(1.-progress)**.76
            for g in opt.param_groups:g['lr']=lr
            opt.zero_grad(set_to_none=True)
            loss,pieces=trial(net,d,ix,ARMS[arm])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            losses.append(pieces)
        values=torch.stack(losses).mean(0).cpu().tolist()
        assert np.isfinite(values).all()
        log('LOSS',arm,seed,epoch,np.round(values,5).tolist(),round(time.monotonic()-stamp,2))
        rows.append(values)
        if epoch in (6,13,epochs):
            ck=f'epoch{epoch}.pt'
            p=path/ck;tmp=p.with_suffix('.temp')
            torch.save(dict(rows=rows,model=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),epoch=epoch),tmp)
            tmp.replace(p)
            files[ck]=sha(p)
            if epoch==epochs:
                forecast=all_pairs(net,d,ARMS[arm]);f=dest/f'epoch{epoch}.npy';tmp=f.with_suffix('.temp')
                with tmp.open('wb')as out:np.save(out,forecast)
                tmp.replace(f);archives[f.name]=sha(f)
            note(pointer,dict(cfg=cfg,latest=ck,checkpoints=files,archive=archives))
    info=dict(cfg=cfg,checkpoints=files,archive=archives,program=os.environ['REL'],job=os.environ['PBS_JOBID'],
        order=CHANNELS,training=rows,held_labels=False,seconds=time.monotonic()-stamp,version=str(torch.__version__),
        device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    log('VERIFIED',arm,seed,note(complete,info))
def run(bank,tag,arms,seeds,epochs):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    d=history(bank,'cuda')
    log('BEGIN',d.pin,d.a,d.n,d.nsource,len(d.both[0]))
    for seed in map(int,seeds.split(',')):
        for arm in arms.split(','):
            fit(bank,tag,d,arm,seed,int(epochs));torch.cuda.empty_cache()
if __name__=='__main__':run(*sys.argv[1:])
