"""Receptor-biased candidate interaction with separate ranking, coverage and sign heads.

The only labelled features at fit are the two-omission development instrument
and objective targets. No reference score, molecule key or late-frame
outcome is available to the trained model at prediction.
"""
import os,sys,time,json,math,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from io22 import MODEL,OUT,load,note,sha,save,log,read,groups,provenance
REGIONS='6549cd29820674a4435c07247835cf39f55f21e2ea0ed05275eb7b5a0b420a11'

def regional(axis,labels,arm):
    data=load(Path(os.environ['XIX'])/'inputs/independent/profiles/regions.npz',REGIONS)
    np.testing.assert_array_equal(data['eligible'],axis)
    mask=data['valid'].astype(bool);u=data['protein'].astype('f')
    assert u.shape==(2117,10,1280) and int(mask[:,0].sum())==2111
    u[:,1:]-=u[:,:1]
    u[~mask]=0.
    rng=np.random.default_rng(98452)
    # Sequence, domain, four segments and four cavities are response-free.
    for j in range(10):
        subset=u[mask[:,j],j]
        sd=subset.std(0)
        u[mask[:,j],j]=np.clip((subset-subset.mean(0))/sd.clip(max(.00001,np.median(sd)*.20)),-6.,6.)
    n=(labels!=0).sum(0)
    status=32*(mask.astype('i4')*(1<<np.arange(10))).sum(1)+np.floor(np.log2(1+n)/2)
    order=np.arange(len(n))
    for group in np.unique(status):
        entries=rng.permutation(np.flatnonzero(status==group))
        order[entries]=np.roll(entries,1)
    np.testing.assert_array_equal(mask[order],mask)
    if arm=='reassigned':u=u[order]
    if arm=='identity':u.fill(0)
    if arm=='backbone':u[:,1:]=0
    if arm=='pocket':u[:,:6]=0
    if arm=='family':u[:,6:]=0
    if arm=='none':u.fill(0)
    # Fixed projection makes the shared supervised component small.
    proj=rng.normal(size=(1280,64)).astype('f')/np.sqrt(np.float32(1280))
    vectors=u@proj
    views=[]
    for sl in [slice(0,1),slice(1,2),slice(2,6),slice(6,10)]:
        a=u[:,sl].sum(1)
        a/=np.linalg.norm(a,axis=1,keepdims=True).clip(1.e-6)
        k=a@a.T
        np.fill_diagonal(k,0.)
        views.append(np.clip(k,-.75,.95))
    return vectors,mask,np.stack(views,axis=-1),int((order!=np.arange(len(order))).sum())

class Block(nn.Module):
    def __init__(self,h,heads,p):
        super().__init__()
        self.heads=heads
        self.scale=nn.Parameter(torch.eye(4,heads)*2.5)
        self.norm=nn.LayerNorm(h)
        self.mix=nn.Linear(h,3*h)
        self.out=nn.Linear(h,h)
        self.drop=nn.Dropout(p)
        self.mlp=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,2*h),nn.GELU(),nn.Dropout(p),
            nn.Linear(2*h,h),nn.Dropout(p*.5))
    def forward(self,x,edge):
        b,n,h=x.shape
        q,k,v=self.mix(self.norm(x)).view(b,n,3,self.heads,h//self.heads).permute(2,0,3,1,4).unbind()
        bias=(edge@self.scale).permute(0,3,1,2).to(q.dtype)
        add=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        x=x+self.drop(self.out(add.transpose(1,2).reshape(b,n,h)))
        return x+self.mlp(x)

class CandidateNetwork(nn.Module):
    def __init__(self,h,layers,p,arm,vectors,mask,edges,centre,scale):
        super().__init__()
        self.arm=arm
        for name,x in [('protein',vectors),('present',mask),('edges',edges),('mu',centre),('sd',scale)]:
            self.register_buffer(name,torch.as_tensor(x),persistent=name in ('mu','sd'))
        self.chem=nn.Sequential(nn.Linear(10240,h,bias=False),nn.LayerNorm(h),nn.GELU(),nn.Dropout(.20))
        self.regions=nn.Linear(64,h,bias=False)
        self.kind=nn.Parameter(torch.randn(10,h)*.12)
        self.identity=nn.Embedding(2117,h)
        nn.init.normal_(self.identity.weight,std=.08)
        self.gate=nn.Linear(h,h)
        self.numeric=nn.Sequential(nn.Linear(213,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h))
        self.feature=nn.Linear(3*h,h)
        self.blocks=nn.ModuleList([Block(h,4,p) for _ in range(layers)])
        self.readout=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h//2),nn.SiLU(),nn.Dropout(p),nn.Linear(h//2,5))
        self.short=nn.Linear(213,5)
    def forward(self,x,t,fp):
        z=((x.float()-self.mu)/self.sd).clamp(-6,6)
        x=self.numeric(z)
        # Target-specific choice among regions using the same query vector.
        ligand=self.chem(fp.float()).unsqueeze(1)
        regional=self.regions(self.protein).to(ligand.dtype)
        query=self.gate(ligand)
        relevance=torch.einsum('bqh,tmh->btm',query,regional+self.kind.to(ligand.dtype))/math.sqrt(x.shape[-1])
        relevance=relevance.masked_fill(~self.present[None],-500.)
        weights=relevance.softmax(-1)
        gathered=weights.gather(1,t[...,None].expand(-1,-1,10))
        token=(gathered[...,None]*regional[t]).sum(2)
        token=token+self.identity(t)
        if self.arm=='none':token=token*0.;ligand=ligand*0.
        x=x+self.feature(torch.cat([x,token,token*ligand],dim=-1))
        edge=self.edges[t[:,:,None],t[:,None,:]]
        for layer in self.blocks:x=layer(x,edge)
        score=self.short(z)+self.readout(x)
        # Anchors are fixed offsets, learned score, reporting and conditional sign remain distinct.
        return score.float()+score.new_tensor([-3.5,-4.25,-3.25,0.,-3.3]).float()

def per_set(pred,y,den,policy):
    active=(y>0).float();measured=(y!=0).float()
    weak=measured-active
    a,rate,cover,sign,rare=pred.unbind(-1)
    def bce(x,t):return F.binary_cross_entropy_with_logits(x,t,reduction='none')
    def dist(x):
        return -(x.log_softmax(-1)*active).sum(1)/den
    def top(x):
        propensity=x.softmax(-1)
        return -torch.log((propensity*active).sum(-1).clamp_min(1.e-8))*(active.sum(-1)>0)
    # Smooth AP: each positive estimates the fraction of actives among
    # entries above it, concentrating the penalty at the first ten.
    def ap(x):
        idx,at=(y>0).nonzero(as_tuple=True)
        value=x[idx];pt=x[idx,at]
        level=torch.sigmoid((value-pt[:,None])/.59)
        full=level.sum(1)+.5;good=(level*active[idx]).sum(1)+.5
        credit=(good/full)*torch.sigmoid((10.5-full)*1.4)
        return x.new_zeros(len(x)).scatter_add_(0,idx,(1.-credit)/den[idx])
    sign_loss=(bce(sign,active)*measured).sum(1)/measured.sum(1).clamp_min(1)
    weak_pen=(weak*a.softmax(-1)).sum(1)
    primary=bce(a,active/den[:,None]).sum(1)
    report=bce(cover,measured).sum(1)/measured.sum(1).clamp_min(1)
    retrieval=bce(rate,active).sum(1)/den
    focus=dist(rare)+.22*bce(rare,active/den[:,None]).sum(1)
    loss=.31*primary+.18*report+.20*retrieval+.45*sign_loss+.24*focus
    loss+=.67*dist(a)+.14*top(a)+.38*ap(a)
    if policy=='utility':loss+=1.65*ap(a)+.34*top(a)
    if policy=='pharm':loss+=1.40*sign_loss+.70*weak_pen+.32*dist(cover+F.logsigmoid(sign))
    return loss

def tensors(d):
    shape=d['fp'].shape
    assert shape[1:]==(5,256)
    fp=np.unpackbits(d['fp'],axis=-1).reshape(-1,10240)
    return (torch.as_tensor(d['x'],device='cuda'),torch.as_tensor(d['ids'],device='cuda',dtype=torch.long),
            torch.as_tensor(fp,device='cuda',dtype=torch.uint8))
def run(framed,pin,series,arm,policy,h,nlayer,epochs,seed,ks):
    torch.backends.cuda.matmul.allow_tf32=True
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    log('GPU',torch.cuda.get_device_name())
    assert arm in ('aligned','reassigned','identity','none','backbone','pocket','family')
    params=dict(arm=arm,policy=policy,h=h,layers=nlayer,epochs=epochs,seed=seed)
    for k in ks:
        start=time.monotonic()
        folder=OUT/series;folder.mkdir(parents=True,exist_ok=True)
        root=MODEL/series;root.mkdir(parents=True,exist_ok=True)
        tag=folder/f'{k}.json';target=folder/f'{k}.npz';weights=root/f'{k}.pt'
        source=provenance(__file__)
        if tag.is_file():
            r=json.loads(tag.read_text())
            assert r['packet']==sha(target) and r['weights']==sha(weights) and r['code']==source['code'] and r['params']==params
            continue
        t,v=read(framed,pin,k,train=('q','fp','x','ids','axis','group','fold','labels','y','size'),
            issue=('q','fp','x','ids','axis','group','base'))
        assert np.array_equal(t['y'],np.take_along_axis(t['labels'],t['ids'],axis=1))
        vectors,mask,edges,moved=regional(t['axis'],t['labels'],arm)
        centre=t['x'].mean((0,1),dtype='d').astype('f')
        scale=t['x'][::7].astype('f').std((0,1),dtype='d').astype('f').clip(1.e-4)
        torch.manual_seed(seed+k)
        model=CandidateNetwork(h,nlayer,.125,arm,vectors,mask,edges,centre,scale).cuda()
        train=tensors(t);ev=tensors(v)
        y=torch.as_tensor(t['y'],device='cuda')
        den=torch.as_tensor(t['size'],device='cuda',dtype=torch.float32)
        w=torch.as_tensor(groups(t['group']),device='cuda',dtype=torch.float32)
        batch=96
        optim=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.055,fused=True)
        updates=math.ceil(len(y)/batch)*epochs
        scheduler=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.00115,total_steps=updates,pct_start=.12,div_factor=9,final_div_factor=40)
        history=[];issued={}
        for ep in range(1,epochs+1):
            model.train();losses=[]
            for select in torch.randperm(len(y),device='cuda').split(batch):
                optim.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=model(*[x[select] for x in train])
                loss=(per_set(pred,y[select],den[select],policy)*w[select]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.65)
                optim.step();scheduler.step();losses.append(loss.detach())
            val=float(torch.stack(losses).mean())
            assert np.isfinite(val)
            history.append(val)
            log('EPOCH',series,k,ep,round(val,5),round(time.monotonic()-start,1))
            if ep in {epochs//3,2*epochs//3,epochs}:
                model.eval()
                with torch.inference_mode():
                    pred=torch.cat([model(*[x[j:j+batch]for x in ev])for j in range(0,len(ev[0]),batch)])
                    issued['ep'+str(ep)]=pred.cpu().numpy()
                    assert np.isfinite(issued['ep'+str(ep)]).all()
                tmp=weights.with_suffix('.partial')
                torch.save(dict(state=model.state_dict(),params=params,k=k,epoch=ep,regions=REGIONS),tmp)
                tmp.replace(weights)
                if ep<epochs:
                    # Keep early stages available for integration without a retrain.
                    early=root/f'{k}_ep{ep}.pt'
                    if not early.exists():os.link(weights,early)
        packet=save(target,q=v['q'],ids=v['ids'],axis=v['axis'],base=v['base'],**issued)
        receipt=dict(**source,frames=framed,pin=pin,params=params,moved=moved,region_source=REGIONS,
                     packet=packet,weights=sha(weights),k=k,history=history,issued=len(v['q']),labels_opened=False,
                     checkpoints={f.name:sha(f)for f in root.glob(f'{k}_*.pt')},seconds=time.monotonic()-start,
                     peak_bytes=torch.cuda.max_memory_allocated())
        log('SEALED',k,note(tag,receipt))
        del train,ev,model,optim,scheduler,issued,t,v
if __name__=='__main__':
    fr,pin,name,arm,policy,h,l,e,seed,ks=sys.argv[1:]
    run(fr,pin,name,arm,policy,int(h),int(l),int(e),int(seed),[int(n)for n in ks])
