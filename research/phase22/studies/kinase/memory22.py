"""Retrieval-augmented receptor set transformer for measured kinase panels.

Molecule-specific receptor tokens attend to their own prior assay records.
Four relation heads then exchange context over the entire 424-way set.
Loss masks exist only on the training split, downstream of the network.
"""
from pathlib import Path
import numpy as np
import os,sys,time,math,json
from types import SimpleNamespace as Box
import torch
from torch import nn
from torch.nn import functional as F
import approved22 as u
from io22 import sha,save,log,load,signed,note,provenance
import examples22 as e

# relation, example bank, nested estimates, objective
ARMS={'instance':('aligned','full',True,'ap'),
      'rewire':('shuffled','full',True,'ap'),
      'ordinary':('none','full',True,'ap'),
      'unrelated':('control','full',True,'ap'),
      'sequence':('domain','full',True,'ap'),
      'region':('cavity','full',True,'ap'),
      'crossed':('aligned','permuted',True,'ap'),
      'absent':('aligned','absent',True,'ap'),
      'achiral':('aligned','achiral',True,'ap'),
      'hit':('aligned','full',True,'hit'),
      'quantitative':('aligned','full',True,'graded'),
      'sparse':('aligned','full',True,'rare'),
      'scratch':('aligned','full',False,'ap'),
      'scrambled':('shuffled','full',False,'ap'),
      'ligands':('none','full',False,'ap'),
      'limits':('aligned','binary',False,'ap')}
DIM=128
BATCH=32
T=424
def tensor(v):
    return torch.as_tensor(np.ascontiguousarray(v),device='cuda')

def history(tag,digest):
    doc=signed(u.OUTPUT/tag/'verified.json',digest)
    assert doc['axis']==e.INDEX and doc['surface']==u.SCREEN and not doc['panels_read']
    w=load(e.TMP/tag/'evidence.npz',doc['evidence'])
    ids=w['ids'].astype('i8')
    available=ids>=0
    # Training-side historical response means are computed once from prior registrations.
    prior=w['metadata']
    centered=(prior-prior.mean(0))/prior.std(0).clip(.01)
    vals=w['signs']
    return Box(idx=tensor(ids.clip(0)),ok=tensor(available),sim=tensor(w['sim']),
        meta=tensor(centered.clip(-5,5).astype('f')),signs=tensor(vals),moved=tensor(vals[w['permutation']]),
        pin=digest)

def graph(d,kind):
    r=d.reg
    def similarity(m):
        x=np.asarray(m,'f').copy()
        np.fill_diagonal(x,-1.)
        x=(x-np.mean(x,axis=1,keepdims=True))/np.maximum(np.std(x,axis=1,keepdims=True),.015)
        x=x.clip(-3.,6.)
        np.fill_diagonal(x,0.)
        return x
    family=1.*(r.family[:,None]==r.family[None,:])
    joint=.37*r.modern_esm+.63*r.modern_esm_domain
    suffix='_control'if kind=='control'else ''
    cavity=.51*getattr(r,'modern_esm_sites'+suffix)+.49*getattr(r,'modern_esm_cavity'+suffix)
    aa=r.residues
    mask=aa<20
    same=((aa[:,None,:]==aa[None,:,:])&mask[:,None,:]).sum(2)
    total=(mask[:,None,:]&mask[None,:,:]).sum(2)
    pocket=.72*same/np.maximum(total,1)+.28*r.relation_pocket
    channels=[joint,cavity,pocket,family]
    if kind=='domain':channels=[joint,r.modern_esm,joint,r.modern_esm_domain]
    if kind=='cavity':channels=[cavity,pocket,cavity,pocket]
    h=np.stack([similarity(x)for x in channels])
    if kind=='shuffled':
        g=np.random.default_rng(312277).permutation(T)
        h=h[:,g][:,:,g]
    if kind=='none':h*=0.
    assert np.isfinite(h).all()
    return tensor(h.astype('f'))

def prepare(fold):
    d=u.inputs(fold)
    x=np.concatenate([d.x,d.aux[d.tr]],-1)
    v=np.concatenate([d.v,d.aux[d.te]],-1)
    # Source-omitted empirical response is available only through inner predictions.
    train=np.isfinite(d.y)
    strength=np.nan_to_num(d.y,nan=0.).clip(-20,120)/100.
    assays=np.concatenate([train,train*strength,train*(strength>.65)],axis=1).astype('f')
    def evidence(values,index,mask):
        from scipy.special import softmax
        a,b,c,r,h=[d.grams[k][index]for k in u.VIEWS]
        items=[values]
        for sel,power in [(.6*a+.4*b,14.),(.47*c+.27*r+.26*h,24.)]:
            w=softmax(np.where(mask,sel*power,-1.e7),1)
            assert not (w[~mask]>0).any()
            n,y,p=np.split(w@assays,3,axis=1)
            items.append(np.stack([n,y/(n+.02),p/(n+.02)],2))
        return tensor(np.concatenate(items,2).astype('f'))
    allowed=d.inner&(d.group[:,None]!=d.group)&(d.source[:,None]!=d.source)
    assert allowed.any(1).all()
    a=evidence(x,d.tr,allowed)
    b=evidence(v,d.te,np.ones((len(d.te),len(d.tr)),bool))
    assert torch.isfinite(a).all()and torch.isfinite(b).all()
    _,group,num=np.unique(d.group,return_inverse=True,return_counts=True)
    _,source,cnt=np.unique(d.source,return_inverse=True,return_counts=True)
    factor=(num[group.ravel()]**(-.4)*cnt[source.ravel()]**(-.24))
    return Box(x=a,v=b,tr=tensor(d.tr.astype('i8')),te=tensor(d.te.astype('i8')),
        anchor=tensor(d.anchor),seed=tensor(d.seed),y=tensor(d.y),
        importance=tensor((factor/factor.mean()).astype('f')),d=d)

class Relation(nn.Module):
    def __init__(self,dim,level):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim*3))
        self.combine=nn.Sequential(nn.Linear(dim,dim),nn.Dropout(.13))
        self.local=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim*2),nn.SiLU(),
                                 nn.Dropout(.16),nn.Linear(dim*2,dim),nn.Dropout(.08))
        self.scale=nn.Parameter(torch.tensor([1.18,.94,1.14,.35])*(1.-.18*level))
    def forward(self,v,r):
        b,m,k=v.shape
        q,s,z=self.qkv(v).view(b,m,3,4,k//4).permute(2,0,3,1,4).unbind(0)
        bias=self.scale[:,None,None].clamp(-2.,2.1)*r
        h=F.scaled_dot_product_attention(q,s,z,attn_mask=bias[None].to(q.dtype),
            dropout_p=.08 if self.training else 0.)
        v=v+self.combine(h.transpose(1,2).reshape(b,m,k))
        return v+self.local(v)

class Reader(nn.Module):
    def __init__(self,n,arm):
        super().__init__()
        self.arm=arm
        self.nested=nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Dropout(.18),nn.Linear(128,96))
        self.events=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.context=nn.Linear(96,64)
        self.match=nn.Sequential(nn.SiLU(),nn.Linear(64,4))
        self.rescale=nn.Parameter(torch.tensor([20.,8.,20.,12.]))
        self.first=nn.Sequential(nn.Linear(96+64+14+2,DIM),nn.LayerNorm(DIM),nn.SiLU(),nn.Dropout(.1))
        self.blocks=nn.ModuleList([Relation(DIM,j)for j in range(3)])
        self.last=nn.Sequential(nn.LayerNorm(DIM),nn.Linear(DIM,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,4))
    def forward(self,b,i,x,a,r):
        _,task,fusion,_=ARMS[self.arm]
        if not fusion:x=torch.zeros_like(x);a=torch.zeros_like(a)
        ctx=self.nested(x)
        ref=b.idx[i];valid=b.ok[i]
        sims=b.sim[i].float()
        hist=b.moved[ref] if task=='permuted'else b.signs[ref]
        if task=='achiral':
            # A readout sensitivity only. Retrieval already used stereo-sensitive descriptors.
            sims[:,:,:,1]=sims[:,:,:,0];sims[:,:,:,6]=sims[:,:,:,0];sims[:,:,:,10:]=0.
        if task=='binary':
            hist=hist*hist.new_tensor([0,1,0,0,0,0,0,0,0,0,0,0,0,0])
        detail=torch.cat([sims*2,b.meta[ref],hist],dim=-1)
        v=self.events(detail)
        score=self.match(v+self.context(ctx).unsqueeze(2))
        basis=torch.stack([sims[...,1],sims[...,2],sims[...,6],sims[...,8]],dim=-1)
        w=score.float()+self.rescale*basis
        w=F.softmax(w.masked_fill(~valid.unsqueeze(-1),-1.e4),dim=2)*valid.unsqueeze(-1)
        mem=(w.unsqueeze(-1)*v.unflatten(-1,(4,16))).sum(2).flatten(2)
        response=(w.mean(3,keepdim=True)*hist).sum(2)
        obs=torch.cat((mem,response,sims[:,:,:,1].amax(2,keepdim=True),valid.float().mean(2,keepdim=True)),dim=2)
        if task=='absent':obs=torch.zeros_like(obs)
        v=self.first(torch.cat([ctx,obs],dim=2))
        for layer in self.blocks:v=layer(v,r)
        rank,logit,level,conf=self.last(v).float().unbind(2)
        return rank+.81*a,logit+.78*a-2.,level,conf

def objective(outputs,truth,importance,kind,step):
    rank,logit,level,conf=outputs
    seen=truth.isfinite()
    y=truth.nan_to_num(0.).clamp(-15,120)/100.
    act=(truth>65.)&seen
    decoy=seen&~act
    hit=act.sum(1)
    mask=hit>0
    n=seen.sum(1).clamp_min(1)
    inv=1./hit.clamp_min(1)
    prop=importance*(1.+hit.float()/4.).pow(-(.79 if kind=='rare'else .31))
    def mean(v,ok=mask):
        weight=ok*prop
        return (weight*v).sum()/weight.sum().clamp_min(1.e-5)
    # An unbiased subsample of up to 22 positives to estimate smooth precision.
    j=(torch.rand_like(rank)+act.float()*2.).topk(22,dim=1).indices
    ok=act.gather(1,j)
    own=rank.gather(1,j)
    d=rank[:,None]-own[:,:,None]
    near=torch.sigmoid(d/(.44-.25*step))
    ahead=(near*seen[:,None]).sum(2)+.5
    good=(near*act[:,None]).sum(2)+.5
    recall=torch.sigmoid((10.5-ahead)/1.6)
    denom=ok.sum(1).clip(min=1)
    ap=mean(((1.-good/ahead*recall)*ok).sum(1)/denom)
    # Prioritise the most competitive measured weak targets.
    hard=torch.logsumexp(rank.masked_fill(~decoy,-1.e4)*1.35,1)/1.35
    p=mean((F.softplus(hard[:,None]-own+.25)*ok).sum(1)/denom)
    front=mean(F.softplus(hard-torch.logsumexp(rank.masked_fill(~act,-1.e4)*1.35,1)/1.35))
    co=(F.binary_cross_entropy_with_logits(logit,act.float(),reduction='none')*seen)
    ce=mean((co*(.35/n[:,None]+.70*act*inv[:,None])).sum(1),n>0)
    z=F.smooth_l1_loss(level,y,beta=.16,reduction='none')*seen
    err=mean((z*(1.+2.*act)).sum(1)/n,n>0)
    boundary=(truth>=45.)&(truth<=85.)
    near65=F.binary_cross_entropy_with_logits(conf,boundary.float(),reduction='none')
    qual=mean((near65*seen).sum(1)/n,n>0)
    weights={'ap':(1.55,.31,.19,.28,.40),'hit':(.84,.19,.72,.23,.33),
             'graded':(.55,.12,.10,.52,2.50),'rare':(1.6,.37,.27,.19,.24)}
    terms=torch.stack([ap,p,front,ce,err,qual])
    total=(terms*rank.new_tensor([*weights[kind],.04])).sum()
    return total,terms.detach()

@torch.no_grad()
def issue(model,d,h,relation):
    model.eval()
    forecasts=[]
    for k in range(0,len(d.te),32):
        l=k+32
        r,z,y,p=model(h,d.te[k:l],d.v[k:l],d.seed[k:l],relation)
        a=r+.25*z+.70*y
        forecasts.append(torch.stack([a,r,z,y],-1).cpu())
    return torch.cat(forecasts,0).numpy()

def write_state(path,value):
    temp=path.with_suffix('.partial')
    torch.save(value,temp);temp.replace(path)
    return sha(path)

def train(d,fold,home,arm,seed,h,epochs):
    name=f'{arm}_{seed}'
    stem=u.OUTPUT/home/name
    models=u.MODEL/home/name/fold
    stem.mkdir(exist_ok=True,parents=True);models.mkdir(exist_ok=True,parents=True)
    card=stem/(fold+'.json')
    package=stem/(fold+'.npz')
    weights=ARMS[arm]
    cfg=dict(code=sha(Path(__file__)),bank=h.pin,fold=fold,arm=arm,seed=seed,epochs=epochs)
    if card.exists():
        old=json.loads(card.read_bytes())
        assert cfg==old['cfg'] and sha(package)==old['scores']
        assert all(sha(models/k)==v for k,v in old['checkpoints'].items())
        log('CONTINUE',name,fold);return
    since=time.monotonic()
    torch.manual_seed(seed)
    rel=graph(d.d,weights[0])
    model=Reader(d.x.shape[2],arm).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00145,weight_decay=.065,fused=True)
    n=len(d.tr)
    path=models/'resume.json'
    start=1;keys={};series={};losses=[]
    if path.exists():
        doc=json.loads(path.read_bytes());keys=doc['checkpoints']
        assert doc['cfg']==cfg and sha(models/doc['last'])==keys[doc['last']]
        old=torch.load(models/doc['last'],map_location='cpu',weights_only=True)
        model.load_state_dict(old['state']);optimizer.load_state_dict(old['optimizer'])
        torch.cuda.set_rng_state(old['rng'])
        start=old['epoch']+1;losses=doc['losses']
        series=load(models/f'pass{start-1}.npz',doc['issued'])
    for ep in range(start,epochs+1):
        model.train()
        perm=torch.randperm(n,device='cuda')
        track=[]
        for j,ix in enumerate(perm.split(BATCH)):
            progress=(ep-1+j*BATCH/n)/epochs
            eta=.00008+.00112*(1.-progress)**.82
            optimizer.param_groups[0]['lr']=eta
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(h,d.tr[ix],d.x[ix],d.anchor[ix],rel)
            loss,logdata=objective(out,d.y[ix],d.importance[ix],weights[-1],progress)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optimizer.step();track.append(logdata)
        check=torch.stack(track).mean(0).cpu().numpy()
        assert np.isfinite(check).all()
        losses.append(check.tolist())
        if ep in {6,14,epochs}:
            score=issue(model,d,h,rel)
            assert score.shape==(len(d.te),T,4) and np.isfinite(score).all()
            series[f'e{ep}']=score
            checkpoint=f'epoch{ep}.pt'
            keys[checkpoint]=write_state(models/checkpoint,dict(epoch=ep,state=model.state_dict(),
                optimizer=optimizer.state_dict(),rng=torch.cuda.get_rng_state()))
            packet=save(models/f'pass{ep}.npz',**series)
            note(path,dict(cfg=cfg,checkpoints=keys,last=checkpoint,losses=losses,issued=packet))
            log('EPOCH',name,fold,ep,check.round(3).tolist(),round(time.monotonic()-since,1))
    code=save(package,idx=d.d.te,**series)
    signature=note(card,dict(**provenance(__file__),cfg=cfg,bank=h.pin,
         scores=code,checkpoints=keys,held_measurement_mask=False,source=u.SCREEN,prior=u.NESTED,
         dose=u.DOSE,losses=losses,training=n,receivers=len(d.te),columns=d.x.shape[-1],
         execution=torch.cuda.get_device_name(),runtime=torch.__version__,seconds=round(time.monotonic()-since,1)))
    log('FORECAST',fold,name,signature)

def main(bank,mark,tag,arms,seeds,epochs):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    h=history(bank,mark)
    log('READY',tag,arms,seeds,torch.cuda.get_device_name(),h.signs.shape)
    for fold in u.b.FOLDS:
        d=prepare(fold)
        for arm in arms.split(','):
            for seed in seeds.split(','):train(d,fold,tag,arm,int(seed),h,int(epochs))

if __name__=='__main__':main(*sys.argv[1:])
