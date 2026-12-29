"""Protect five leaders and exchange likely weak tail entries on a historical offer.

The optional signed response module operates after the incumbent and a
matched pair of older W slates have been computed. No missing assay is
classified as weak. Existing W offers constrain replacements.
"""
import numpy as np
from types import SimpleNamespace as NS
K=10
def check(a):
    if a.ndim!=2 or a.shape[1]!=K or a.dtype.kind not in 'iu':raise ValueError('integer slates expected')
    if (a<0).any()or(np.diff(np.sort(a,axis=1),axis=1)<=0).any():raise ValueError('invalid identity')
def contains(left,right):return (left[:,:,None]==right[:,None,:]).any(2)
def request(current,reference,challenger,allowed,protect=5):
    for sl in (current,reference,challenger):check(sl)
    if reference.shape!=current.shape or challenger.shape!=current.shape:raise ValueError('matched shape')
    if allowed.shape!=(len(current),)or allowed.dtype!=bool or protect not in range(1,K):
        raise ValueError('eligibility or protection')
    new=(~contains(challenger,reference))&(~contains(challenger,current))
    risk=contains(current,reference)&(~contains(current,challenger))
    risk[:,:protect]=False
    source=np.argsort(np.where(risk,-np.arange(K)[None,:],K),axis=1,kind='stable')
    target=np.argsort(~new,axis=1,kind='stable')
    valid=allowed[:,None]&np.take_along_axis(risk,source,axis=1)&np.take_along_axis(new,target,axis=1)
    q,j=np.where(valid)
    slot=source[q,j]
    return NS(current=current,query=q,slot=slot,incumbent=current[q,slot],alternative=challenger[q,target[q,j]],
               lead=current[q,0],protected=protect)
def assess(act,delta,potency):
    negative=act<=-4.
    against=delta<=-8.
    gap=potency<=-2.
    return NS(negative=negative,against=against,gap=gap,all=negative&against&gap,
        majority=(negative.astype('i2')+against.astype('i2')+gap.astype('i2'))>=2,
        any=negative|against|gap)
def issue(request,accept):
    if accept.shape!=request.query.shape or accept.dtype!=bool:raise ValueError('one decision per exchange')
    z=request.current.copy()
    z[request.query[accept],request.slot[accept]]=request.alternative[accept]
    check(z)
    assert np.array_equal(z[:,:request.protected],request.current[:,:request.protected])
    return z

import torch
from torch import nn
import torch.nn.functional as F
S=2117
def unpack(x):
 # Frozen packed-bit order across library, transfer and inference.
 a=torch.arange(8,dtype=torch.uint8,device=x.device)
 return ((x.unsqueeze(-1)>>a)&1).flatten(-2).float()
class Cell(nn.Module):
 def __init__(self,d,p):
  super().__init__()
  self.g=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.GLU(),nn.Dropout(p),nn.Linear(d,d))
 def forward(self,x):return x+self.g(x)
class Response(nn.Module):
    def __init__(self,width=512,depth=3,size=192,rate=.28,no_id=False):
        super().__init__()
        self.dropout=rate
        self.no_id=no_id
        self.start=nn.Linear(5*2048,width,bias=False)
        self.body=nn.Sequential(nn.LayerNorm(width),nn.SiLU(),*(Cell(width,rate)for _ in range(depth)),
            nn.LayerNorm(width),nn.Linear(width,size*2))
        self.id=nn.Parameter(torch.randn(S,size)*.45)
        self.bio=nn.Sequential(nn.Linear(720,384,bias=False),nn.LayerNorm(384),nn.GELU(),
                               nn.Dropout(rate*.5),nn.Linear(384,size,bias=False))
        self.compound=nn.Sequential(nn.Linear(size*3,size*2),nn.GLU(),nn.LayerNorm(size),nn.Dropout(rate))
        self.sign=nn.Linear(size,2)
        self.direction=nn.Sequential(nn.Linear(size*3,size),nn.SiLU(),nn.Dropout(rate),nn.Linear(size,size))
        self.response=nn.Linear(size,1,bias=False)
    def receptors(self,p):
        return F.layer_norm(self.bio(p)+(self.id if not self.no_id else .0),self.id.shape[1:])
    def molecules(self,q):
        x=unpack(q)
        if self.training:
            x=F.dropout(x,.08)*F.dropout(torch.ones_like(x[:,:,:1]),.05)
        return self.body(self.start(x.flatten(1)))
    def outcome(self,z,r):
        a,b=z.chunk(2,-1)
        a,b=torch.broadcast_tensors(a,r)[0],torch.broadcast_tensors(b,r)[0]
        h=self.compound(torch.cat([a,r,b*r],-1))
        return h,self.sign(h)
    def pair(self,z,r,s):
        u,lu=self.outcome(z,r)
        v,lv=self.outcome(z,s)
        context=self.direction(torch.cat([u+v,(u-v).abs(),u*v],-1))
        change=self.response((u-v)*torch.tanh(context)).squeeze(-1)
        direct=lu[...,0]-lv[...,0]
        px=lu[...,1]-lv[...,1]
        return torch.stack([direct+change,direct,px,lu[...,0],lv[...,0]],-1).float()
    def forward(self,x,params,l,r):
        z=self.molecules(x)
        p=self.receptors(params)
        return self.pair(z,p[l],p[r])

def score(offers,packed,manifest,device='cpu'):
    """Recompute selected responses from verified, trusted project checkpoints.

    Packed molecular features are uint8 [batch,5,256] for the original r2,
    feat, path, pairs and torsion bit order. Every file is SHA-256 pinned
    before trusted deserialisation. Do not accept a manifest from another
    party. Three raw response quantities are averaged over the ensemble.
    """
    import torch,hashlib
    if not manifest or packed.shape!=(len(offers.current),5,256)or packed.dtype!=np.uint8:
        raise ValueError('model or input format')
    q=offers.query
    if not len(q):return NS(act=np.empty(0,'f'),delta=np.empty(0,'f'),potency=np.empty(0,'f'))
    result=np.zeros((len(q),3),'f')
    for filename,expected in manifest:
        with open(filename,'rb')as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1<<20),b''):h.update(block)
            if h.hexdigest()!=expected:raise ValueError('checkpoint hash mismatch')
            f.seek(0);model=torch.load(f,weights_only=False,map_location=device)
        net=Response(**model['spec']['architecture']).to(device)
        net.load_state_dict(model['state'],strict=True)
        net.eval()
        bank=model['eligible']
        loc=np.stack([offers.incumbent,offers.lead],1)
        cols=np.searchsorted(bank,loc)
        if np.any(cols>=len(bank))or not np.array_equal(bank[cols],loc):raise ValueError('unsupported receptor')
        with torch.inference_mode():
            for begin in range(0,len(q),1024):
                sel=slice(begin,begin+1024)
                ids=torch.as_tensor(cols[sel],device=device,dtype=torch.long)
                x=torch.as_tensor(packed[q[sel]],device=device)
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=torch.device(device).type=='cuda'):
                    y=net(x,model['protein'],ids[:,0],ids[:,1])
                delta=y[:,0]+model['spec']['prior']*model['history'][ids[:,0],ids[:,1]].float()
                result[sel]+=torch.stack([y[:,3],delta,y[:,2]],1).cpu().numpy()/len(manifest)
        del model,net
    return NS(act=result[:,0],delta=result[:,1],potency=result[:,2])
