"""Two layers of attention over receptor views and historical target witnesses."""
import math
import torch as t
from torch import nn
import torch.nn.functional as F

def block(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))
def norm(v):
    # Training rows only. Protect sparse columns against extremely large multipliers.
    a=v.mean(dim=0)
    b=v.std(dim=0,unbiased=False).clamp(min=.005)
    return a,b
def scale(v,stats):
    return ((v-stats[0])/stats[1]).clamp(-9.,9.)

class Witness(nn.Module):
    """An unordered set of chemical witnesses. No molecular or target identifiers as features."""
    def __init__(self,offset,active,kind=0):
        super().__init__()
        self.register_buffer('offset',t.as_tensor(offset,dtype=t.float32))
        self.register_buffer('active',t.as_tensor(active,dtype=t.int64))
        self.kind=kind
        self.chem=nn.Sequential(nn.Linear(83,104),nn.SiLU(),nn.Linear(104,64),nn.LayerNorm(64))
        self.view=block(17,40,32)
        self.identity=nn.Parameter(t.randn(6,32)*.13)
        self.gate=nn.Linear(64,32,bias=False)
        self.direct=nn.Linear(64,32,bias=False)
        self.embed=nn.Sequential(nn.Linear(14,48),nn.SiLU(),nn.Linear(48,64))
        self.relation=nn.Parameter(t.zeros(6,4))
        self.spread=nn.Parameter(t.zeros(6,4))
        nn.init.normal_(self.relation,mean=.06,std=.11)
        nn.init.normal_(self.spread,mean=.05,std=.06)
        self.reader=nn.Linear(96,32,bias=False)
        self.cross=nn.Linear(32,32,bias=False)
        self.left=nn.Linear(64,32,bias=False)
        self.right=nn.Linear(64,32,bias=False)
        self.join=nn.Sequential(nn.Linear(160,128),nn.SiLU(),nn.Dropout(.09),nn.Linear(128,80),nn.LayerNorm(80))
        self.core=nn.Sequential(nn.Linear(80,120),nn.SiLU(),nn.Dropout(.09),nn.Linear(120,80))
        self.output=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,5))
        self.skip=nn.Linear(83,5)
        self.shape=nn.Linear(64,5)

    def forward(self,x,v,w,ix,edges,mask):
        # All address queries attend to their own receptor views, plus a direct fallback.
        a=self.chem(x)
        base=self.direct(a).unsqueeze(1)
        if self.active.numel():
            views=self.view(v)+self.identity[self.active]
            options=t.cat((base,views),1)
            score=(self.gate(a)[:,None,:]*options).sum(2)/math.sqrt(32)
            prob=t.softmax(score,dim=1)
            b=(prob.unsqueeze(-1)*options).sum(dim=1)
        else:
            b=base.squeeze(1)
        # Witnesses are shared by recipients of the same molecule, with the recipient
        # itself excluded at attention time. Graphs bias only receptor-to-witness links.
        f=self.embed(w)
        keys,values=f.view(len(f),f.shape[1],4,16).chunk(2,dim=-1)
        query=self.reader(t.cat((a,b),-1)).view(-1,4,8)
        dots=(keys[ix]*query[:,None,:,:]).sum(-1)/math.sqrt(8)
        if self.active.numel() and self.kind!=1:
            g=t.asinh(12.*edges)
            direct=self.relation[self.active]
            bias=g@direct+g.abs()@self.spread[self.active]
            gates=prob[:,1:]*float(len(self.active)+1)
            dots=dots+bias+.5*((g*gates.unsqueeze(1))@direct)
        attention=(dots.masked_fill(mask[:,:,None],-1.e4)).softmax(dim=1)
        c=(values[ix]*attention.unsqueeze(-1)).sum(1).flatten(1)
        h=self.join(t.cat((a,b,c,self.cross(b)*self.left(a)+c*self.right(a)),-1))
        return self.output(h+self.core(h))+self.skip(x)+self.shape(a)+self.offset

def logit(a):
    return t.log(a/(1-a))

def setup(y,w,index):
    pos=y>0;seen=y!=0
    counts=t.bincount(index,weights=pos.float())
    row=w*pos.float()/counts[index].clamp(min=1.)
    scale=t.ones(len(counts))
    scale[index[seen]]=w[seen]
    assert t.equal(w[seen],scale[index[seen]])
    neg=w*(~pos).float()/scale[index]
    pa=w[pos].sum()/w.sum();pd=w[seen].sum()/w.sum()
    ps=pa/pd
    prior=logit(pa)
    offset=t.stack((prior,prior,prior,logit(pd),logit(ps)))
    assert t.isfinite(offset).all()
    return offset,t.stack((row,neg,neg*(1.+7.*(y<0).float()),w,pos.float(),seen.float()),1)

def objective(pred,stats,index,n):
    row,neg,heavy,w,pos,seen=stats.unbind(1)
    x=pred[:,1:3].clamp(-30.,21.)
    pools=t.zeros((n,2),dtype=pred.dtype)
    pools.index_add_(0,index,t.exp(x)*t.stack((neg,heavy),dim=1))
    per=F.softplus(t.log(pools[index].clamp(min=1.e-15))-x)
    rank=(row[:,None]*per).sum(0)/row.sum().clamp(min=.1)
    z=pred[:,:4];lab=t.stack((pos,pos,pos,seen),1)
    # Absolute likelihood with original training weights. Keep a small calibration
    # term on the two ranking channels to constrain arbitrary within-query offsets.
    scale=(lab*w[:,None]).sum(0).clamp_min(1.)
    binary=((F.softplus(z*(1.-2.*lab)))*w[:,None]).sum(0)/scale
    sign=(F.softplus(pred[:,4]*(1.-2.*pos))*seen*w).sum()/(w*seen).sum().clamp_min(1.)
    total=rank.mean()+.54*binary[0]+.10*binary[1:3].mean()+.27*binary[3]+1.85*sign
    return total,t.cat((rank,binary,sign[None]))

def check():
    # Swap witness order, score a row alone, check assignment of every loss term.
    import numpy as np
    t.manual_seed(294)
    w=t.randn(3,25,14);x=t.randn(11,83);v=t.randn(11,3,17)
    index=t.tensor([0,0,0,1,1,1,1,2,2,2,2])
    y=t.tensor([1,1,-1,0,0,1,0,-1,0,0,0])
    mass=t.tensor([.7,.7,.7,1.,8.,.6,2.,.5,2.,4.,5.])
    edges=t.randn(11,25,3)
    mask=t.zeros((11,25),dtype=t.bool);mask[3,6]=True
    offset,info=setup(y,mass,index)
    m=Witness(offset,[1,3,5]).eval()
    p=m(x,v,w,index,edges,mask)
    j=t.randperm(25)
    t.testing.assert_close(m(x,v,w[:,j],index,edges[:,j],mask[:,j]),p)
    t.testing.assert_close(m(x[3:4],v[3:4],w[1:2],index[3:4]-1,edges[3:4],mask[3:4]),p[3:4])
    value,term=objective(p,info,index,3)
    for m0 in [1,2]:
        v0=0.
        for r in t.where(y>0)[0]:
            rivals=(index==index[r])&(y!=1)
            v0+=info[r,0]*t.log1p((info[rivals,m0]*t.exp(p[rivals,m0]-p[r,m0])).sum())
        t.testing.assert_close(v0/info[:,0].sum(),term[m0-1])
    value.backward()
    assert t.isfinite(value) and all(b.grad is None or t.isfinite(b.grad).all() for b in m.parameters())
    direct=Witness(offset,[]).eval()
    t.testing.assert_close(direct(x,None,w,index,None,mask),direct(x,v,w,index,edges,mask))
    return True
if __name__=='__main__': print('Attention and objective invariants',check())
