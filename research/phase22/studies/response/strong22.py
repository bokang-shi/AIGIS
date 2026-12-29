"""Historical, interval-censored response distribution with pharmacological endpoint heads.

Multi-task fit predicts probabilities on log concentration bins. Each history
record contributes its exact bin or the compatible tail. Comparisons add a
within-molecule, within-receptor or double-difference objective. The receiving
matrix is always scored in full before any comparison rows are supplied.
"""
import sys,os,json,time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import dose22 as old
from dose22 import r,N,RECEIVERS,MATRIX,INDEX,STORE

ROOT=Path(os.environ['XXII'])/'models/response'
SCORES=Path(os.environ['SCR'])/'response'
BINS=33
GRID=np.linspace(-3.,5.,BINS,dtype='f')
BATCH=4096
SIZE=384
# First block exactly repeats the historical selective loss under four
# different receptor encodings. The second adds an ordinal probability
# loss and optimises expected response differences directly.
ARMS={
 'clone':('biology',.65,.73,.11,.28,True),
 'rotate':('reassigned',.65,.73,.11,.28,True),
 'omit':('none',.65,.73,.11,.28,False),
 'decoy':('decoy',.65,.73,.11,.28,True),
 'ordinal':('biology',.70,.72,.14,.38,True),
 'ordinalR':('reassigned',.70,.72,.14,.38,True),
 'ordinalN':('none',.70,.72,.14,.38,False),
 'ordinalD':('decoy',.70,.72,.14,.38,True),
 'inverse':('biology',.75,.18,.77,.48,True),
 'turnover':('biology',.65,.22,.33,1.12,True),
 'turnoverR':('reassigned',.65,.22,.33,1.12,True),
 'turnoverN':('none',.65,.22,.33,1.12,False),
}
STANDARD={'clone','rotate','omit','decoy'}
def out(path,x):
    f=path.with_suffix('.tmp')
    f.write_text(json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+'\n')
    f.replace(path)

def gpu(x,dtype=torch.float):
    return torch.as_tensor(x,device='cuda',dtype=dtype)
def ints(x):return gpu(x,torch.long)

class Curves(nn.Module):
    def __init__(self,condition,width=128):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(146,width),nn.LayerNorm(width),nn.GELU(),
                               nn.Dropout(.14),nn.Linear(width,width))
        self.cond=condition
        self.bio=nn.Sequential(nn.Linear(192,96),nn.LayerNorm(96),nn.SiLU(),
                               nn.Dropout(.14),nn.Linear(96,width*2))
        self.endpoint=nn.Embedding(4,width)
        self.gate=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.SiLU(),
                               nn.Dropout(.14),nn.Linear(width*2,width))
        self.separate=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Dropout(.08),
                                    nn.Linear(width,width*2))
        self.ln=nn.LayerNorm(width)
        self.distribution=nn.Linear(width,BINS)
        self.score=nn.Linear(width,1)
        self.register_buffer('grid',torch.tensor(GRID))
    def forward(self,x,protein,e):
        h=self.phi(x)
        a,b=self.bio(protein).chunk(2,1)
        if self.cond:h=h*(1.+.55*torch.tanh(a))+.5*b
        h=h+self.gate(h)
        # Bi-directional modulation. Endpoint conditioning changes both
        # the intercept and the response to one molecular neighbourhood.
        v,w=self.separate(self.endpoint(e)).chunk(2,1)
        h=self.ln(h*(1.+.40*torch.tanh(v))+w)
        logits=self.distribution(h)
        binary=self.score(h)[:,0]
        l=logits.log_softmax(1)
        dist=torch.logsumexp(l[:,14:],1)-torch.logsumexp(l[:,:11],1)
        expected=(l.exp()*self.grid).sum(1)
        return l,dist,binary,expected

class Modulated(nn.Module):
    """Separate the latent scale of the dose curve from its endpoint shift."""
    def __init__(self,condition,width=224,experts=6):
        super().__init__()
        self.cond=condition
        self.input=nn.Sequential(nn.Linear(146,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.15))
        self.protein=nn.Sequential(nn.Linear(192,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.16),nn.Linear(128,width))
        self.endpoint=nn.Embedding(4,width)
        self.routing=nn.Sequential(nn.Linear(4*width,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.14),nn.Linear(width,experts))
        self.experts=experts
        self.adjust=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,112),nn.GELU(),nn.Dropout(.12),nn.Linear(112,2*width))
        self.project=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Dropout(.14),nn.Linear(width,width))
        self.inform=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,experts*(BINS+1)))
        self.register_buffer('grid',torch.tensor(GRID))
    def forward(self,x,protein,e):
        a=self.input(x)
        b=self.protein(protein)
        if not self.cond:b=torch.zeros_like(b)
        c=self.endpoint(e)
        w=self.routing(torch.cat([a,b,c,a*b],dim=1)).log_softmax(1)
        scale,shift=self.adjust(b+c).chunk(2,1)
        u=a*(1.+.62*torch.tanh(scale))+.6*shift
        raw=self.inform(u+self.project(u)).view(-1,self.experts,BINS+1)
        l=torch.logsumexp(raw[:,:,:BINS].log_softmax(-1)+w[:,:,None],1)
        dist=torch.logsumexp(l[:,14:],1)-torch.logsumexp(l[:,:11],1)
        sign=(w.exp()*raw[:,:,-1]).sum(1)
        return l,dist,sign,(l.exp()*self.grid).sum(1)

def ordinal_loss(l,possible):
    # A censored outcome constrains only CDF thresholds lying outside
    # its compatible range. All thresholds beyond a boundary are scored
    # relative to the sign actually established at that boundary.
    p=l.exp().cumsum(1)[:,:-1]
    left=possible.int().cumsum(1)[:,:-1]
    right=possible.int().sum(1,keepdim=True)-left
    valid=(left==0)|(right==0)
    error=(p-(right==0).float()).square()*valid
    return error.sum(1)/valid.float().sum(1).clamp_min(1.)

def costs(model,d,ix,config):
    # Direct optimisation of the signed mean improves conditioning far
    # from a binary cut. The same two predictions are issued at inference.
    _,likelihood,ld,lp,lr,_=config
    n=len(ix)
    i=[d['ix'][ix]];e=[d['ep'][ix]]
    for g in d['groups']:
        a,b=draw(g)
        i.append(a);e.append(b)
    i=torch.cat(i);e=torch.cat(e)
    l,s,q,mean=model(d['x'][i],d['h'][d['recipient'][i]],e)
    signed=d['sign'][ix];certain=signed!=0
    weights=d['w'][ix]
    possible=d['allowed'][ix]
    p=.60*s+.40*q
    nll=-torch.logsumexp(l[:n].masked_fill(~possible,-torch.inf),1)
    ordloss=ordinal_loss(l[:n],possible)
    value=(weights*nll).sum()/weights.sum()
    order=(weights*ordloss).sum()/weights.sum()
    flags=weights*certain
    unary=F.softplus(-signed*p[:n])
    binary=(flags*unary).sum()/flags.sum().clamp_min(1.)
    def pairs(v,rate):
        edges=v[n:].view(-1,2)
        diff=edges[:,0]-edges[:,1]
        a,b,c=diff.split([SIZE,SIZE,2*SIZE])
        def risk(y):
            u=F.softplus(-y)
            # Stabilise rare hard comparisons with a gradient bound.
            return (.72*u+.28*torch.sigmoid(-y)).mean()
        return torch.stack([risk(rate*a),risk(rate*b),risk(.75*rate*c.view(-1,2).sum(1))])
    ranking=.45*pairs(p,.64)+.55*pairs(mean,1.72)
    loss=.19*likelihood*value+binary+1.9*order+ld*ranking[0]+lp*ranking[1]+lr*ranking[2]
    terms=torch.cat((torch.stack([value,binary,order]),ranking))
    return loss,terms.detach()

def data(arm,seed):
    assert r.sha(STORE/'index.json')==INDEX and r.sha(STORE/'evidence.npy')==MATRIX
    info=json.loads((STORE/'index.json').read_bytes())
    assert not info['receiving_labels'] and info['rows']==N
    a=r.get_rows(False)
    ref,index,inv=np.unique(a.m*r.T+a.t,return_index=True,return_inverse=True)
    inv=inv.ravel()
    assert len(ref)==N and len(a.y)==639648 and a.n==323810
    raw=np.load(STORE/'evidence.npy',mmap_mode='r',allow_pickle=False)
    assert raw.shape==(N+RECEIVERS*r.T,146)
    x=gpu(np.array(raw,copy=True,dtype='f'))
    assert x.isfinite().all()
    avg=x[:N].mean(0);sd=x[:N].std(0).clamp_min(.001)
    x.sub_(avg).div_(sd).clamp_(-7.,7.)
    mode=ARMS[arm][0]
    bio=np.asarray(a.bio['biology' if mode in ('reassigned','none')else mode],dtype='f')
    if mode=='none':bio=np.zeros_like(bio)
    if mode=='reassigned':bio=bio[np.random.default_rng(7919+seed).permutation(r.T)]
    assert bio.shape==(r.T,192)and np.isfinite(bio).all()
    b=gpu(bio)
    seen=ints(np.unique(a.t))
    b=(b-b[seen].mean(0))/b[seen].std(0).clamp_min(1.e-5)
    b=b.clamp(-6.,6.)
    ct=a.t[index]
    recipient=ints(np.r_[ct,np.tile(np.arange(r.T),RECEIVERS)])
    # Measurements repeated on a molecule-receptor pair share its mass.
    count=np.bincount(inv)
    weight=(np.bincount(a.m[index])[a.m]**-.28)*(np.bincount(ct)[a.t]+12.)**-.19/count[inv]
    coverage=np.bincount(a.e)
    weight*=(coverage.mean()/coverage[a.e])**.36
    weight=(weight/weight.mean()).clip(.03,8.)
    # The two activity thresholds coincide with grid points. Round censoring inward.
    z=(a.p+3)*4
    bins=np.clip(np.where(a.c>0,np.ceil(z),np.where(a.c<0,np.floor(z),np.rint(z))),0,BINS-1).astype('i4')
    allowed=(bins[:,None]==np.arange(BINS))|((a.c[:,None]>0)&(np.arange(BINS)>=bins[:,None]))|((a.c[:,None]<0)&(np.arange(BINS)<=bins[:,None]))
    assert np.logical_or(a.c!=0,allowed.sum(1)==1).all() and np.all(allowed.sum(1)>0)
    def find(q,t):
        j=q*r.T+t
        loc=np.searchsorted(ref,j)
        np.testing.assert_array_equal(ref[loc],j)
        return loc
    pairs,turns=r.cross(a)
    q,e,j,k=pairs.T
    ligand=pack([find(q,j),find(q,k)],e,q,seed)
    u,v,g=old.receptor_pairs(a,seed)
    protein=pack([inv[u],inv[v]],a.e[u],g,seed+2)
    q,p,e,j,k=turns.T
    opposite=pack([find(q,j),find(q,k),find(p,k),find(p,j)],e,(e*r.T+np.minimum(j,k))*r.T+np.maximum(j,k),seed+4)
    return dict(x=x,h=b,recipient=recipient,ix=ints(inv),ep=ints(a.e),allowed=gpu(allowed,torch.bool),sign=gpu(a.y),w=gpu(weight),
               normalization=dict(mean=avg.cpu(),sd=sd.cpu(),representation=b.cpu()),groups=(ligand,protein,opposite),
               sizes=[len(a.y),len(pairs),len(u),len(turns)])

def pack(indices,e,g,seed):
    # One random block of comparisons per group, capped per epoch in draw().
    u,inv,cnt=np.unique(g,return_inverse=True,return_counts=True)
    order=np.argsort(inv.ravel(),kind='stable')
    return (ints(np.column_stack(indices)[order]),ints(e[order]),ints(cnt),ints(cnt.cumsum()-cnt))

def draw(block):
    ix,e,n,start=block
    take=torch.randint(len(n),(SIZE,),device='cuda')
    j=start[take]+(torch.rand(SIZE,device='cuda')*n[take]).long()
    return ix[j].flatten(),e[j].repeat_interleave(ix.size(1))

def one(model,d,ix,config):
    _,likelihood,ld,lp,lr,_=config
    n=len(ix)
    i=[d['ix'][ix]];e=[d['ep'][ix]]
    for g in d['groups']:
        a,b=draw(g)
        i.append(a);e.append(b)
    i=torch.cat(i);e=torch.cat(e)
    l,p,q,mean=model(d['x'][i],d['h'][d['recipient'][i]],e)
    certain=d['sign'][ix]
    flags=(certain!=0).float()
    weight=d['w'][ix]
    score=(.60*p+.40*q)if likelihood else q
    sign=F.softplus(-score[:n]*certain)
    collapse=-torch.logsumexp(l[:n].masked_fill(~d['allowed'][ix],-torch.inf),1)
    point=(weight*sign*flags).sum()/(weight*flags).sum().clamp_min(1.)
    mass=(weight*collapse).sum()/weight.sum()
    choice=score[n:].view(-1,2)
    diff=choice[:,0]-choice[:,1]
    a,b,c=diff.split([SIZE,SIZE,2*SIZE])
    cmp1=F.softplus(-.62*a).mean()
    cmp2=F.softplus(-.62*b).mean()
    cmp3=F.softplus(-.44*c.reshape(-1,2).sum(1)).mean()
    # The optional response distribution must not influence the sign-only control.
    parts=torch.stack((mass,point,cmp1,cmp2,cmp3))
    loss=.27*likelihood*mass+point+ld*cmp1+lp*cmp2+lr*cmp3
    return loss,parts.detach()

@torch.no_grad()
def issue(model,d,arm):
    model.eval()
    total=RECEIVERS*r.T
    result=[]
    for i in range(N,N+total,32768):
        j=min(i+32768,N+total)
        e=torch.arange(4,device='cuda').repeat(j-i)
        x=d['x'][i:j].repeat_interleave(4,0)
        v=d['h'][d['recipient'][i:j]].repeat_interleave(4,0)
        l,p,q,y=model(x,v,e)
        s=.6*p+.4*q if ARMS[arm][1]>0 else q
        result.append(torch.stack((s,y if ARMS[arm][1]>0 else q),1).view(j-i,4,2).cpu())
    raw=torch.cat(result).numpy().reshape(RECEIVERS,r.T,4,2)
    assert np.isfinite(raw).all()
    return raw

def fit(tag,arm,seed,epochs):
    t=time.monotonic()
    home=ROOT/tag/f'{arm}_{seed}'
    folder=SCORES/tag/f'{arm}_{seed}'
    home.mkdir(exist_ok=True,parents=True);folder.mkdir(exist_ok=True,parents=True)
    record=home/'issued.json'
    code=r.sha(Path(__file__))
    cfg=dict(arm=arm,seed=seed,epochs=epochs,evidence=MATRIX,index=INDEX,source=code,legacy=r.sha(Path(old.__file__)))
    if record.exists():
        h=json.loads(record.read_bytes())
        assert h['cfg']==cfg and all(r.sha(home/k)==v for k,v in h['checkpoints'].items())
        assert all(r.sha(folder/k)==v for k,v in h['archive'].items())
        print('REUSED',arm,seed,flush=True)
        return
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    d=data(arm,seed)
    control=ARMS[arm]
    model=(Curves(control[-1])if arm in STANDARD else Modulated(control[-1])).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.028,fused=True)
    n=len(d['ix']);steps=(n+BATCH-1)//BATCH
    start=1;history=[];checks={};forecasts={}
    resume=home/'resume.json'
    if resume.exists():
        h=json.loads(resume.read_bytes())
        assert h['cfg']==cfg and h['digest']==r.sha(home/h['checkpoint'])
        state=torch.load(home/h['checkpoint'],map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.cuda.set_rng_state(state['rng'])
        start=int(state['epoch'])+1;history=state['history'];checks=h['checkpoints'];forecasts=h['archive']
        assert all(r.sha(folder/k)==v for k,v in forecasts.items())
    print('FITTING',arm,seed,d['sizes'],epochs,start,torch.cuda.get_device_name(),flush=True)
    for ep in range(start,epochs+1):
        model.train()
        pieces=[]
        for step,ix in enumerate(torch.randperm(n,device='cuda').split(BATCH)):
            optimizer.zero_grad(set_to_none=True)
            a=((ep-1)*steps+step)/(steps*epochs)
            for group in optimizer.param_groups:
                group['lr']=.00014+.00165*(1.-a)**.75
            loss,record_step=(one if arm in STANDARD else costs)(model,d,ix,control)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optimizer.step()
            pieces.append(record_step)
        log=torch.stack(pieces).mean(0).cpu().numpy()
        assert np.isfinite(log).all()
        history.append(log.tolist())
        print('EPOCH',ep,log.round(4).tolist(),round(time.monotonic()-t,1),flush=True)
        if ep in {4,10,epochs}:
            arr=issue(model,d,arm)
            source=folder/f'epoch{ep}.npy'
            tmp=source.with_suffix('.part')
            with tmp.open('wb')as f:np.save(f,arr,allow_pickle=False)
            tmp.replace(source)
            forecasts[source.name]=r.sha(source)
            path=home/f'epoch{ep}.pt';temp=path.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),normalization=d['normalization'],
                       epoch=ep,rng=torch.cuda.get_rng_state(),history=history),temp)
            temp.replace(path)
            checks[path.name]=r.sha(path)
            out(resume,dict(cfg=cfg,digest=checks[path.name],checkpoint=path.name,checkpoints=checks,archive=forecasts))
    out(record,dict(cfg=cfg,program=os.environ['REL'],job=os.environ['PBS_JOBID'],checkpoints=checks,archive=forecasts,
                    order=r.CODES,shape=[RECEIVERS,r.T,4,2],members=d['sizes'],training=history,held_labels=False,
                    seconds=round(time.monotonic()-t,2),device=torch.cuda.get_device_name(),torch_version=torch.__version__))
    print('ISSUED',tag,arm,seed,r.sha(record),flush=True)

if __name__=='__main__':
    tag,arms,seeds,epochs=sys.argv[1:]
    for seed in map(int,seeds.split(',')):
        for arm in arms.split(','):fit(tag,arm,seed,int(epochs))
