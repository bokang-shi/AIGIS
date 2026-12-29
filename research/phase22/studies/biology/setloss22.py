"""Predict corrections to a fixed ten-item slate with an equivariant network."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Layer(nn.Module):
    def __init__(self,hidden,attend):
        super().__init__()
        self.attend=attend
        self.norm=nn.LayerNorm(hidden)
        self.qkv=nn.Linear(hidden,3*hidden)
        self.mix=nn.Linear(hidden,hidden)
        self.edit=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,2*hidden),nn.SiLU(),
                                nn.Dropout(.15),nn.Linear(2*hidden,hidden))
    def forward(self,v):
        n,m,d=v.shape
        q,k,x=self.qkv(self.norm(v)).reshape(n,m,3,4,d//4).unbind(2)
        q,k,x=[s.transpose(1,2) for s in (q,k,x)]
        if self.attend:
            p=torch.softmax((q@k.transpose(-2,-1))*(d//4)**(-.5),-1)
            u=p@x
        else:
            # No candidate interaction. Keep parameter counts equal.
            u=2.*torch.sigmoid((q*k).sum(-1,keepdim=True)*(d//4)**(-.5))*x
        w=v+self.mix(u.transpose(1,2).reshape(n,m,d))
        return w+self.edit(w)

class Revise(nn.Module):
    def __init__(self,width,attend,hidden=48):
        super().__init__()
        self.pre=nn.Sequential(nn.Linear(width,hidden),nn.SiLU(),nn.Dropout(.12))
        self.layers=nn.Sequential(Layer(hidden,attend),Layer(hidden,attend))
        self.out=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,4))
        nn.init.normal_(self.out[-1].weight,std=.02)
        nn.init.zeros_(self.out[-1].bias)
    def forward(self,x):
        return self.out(self.layers(self.pre(x)))

def prior(y):
    a=(y>0).float();w=(y<0).float()
    def odds(v,n):
        return torch.log((v+3.)/(n-v+3.)).clamp(-7.,7.)
    s=a.sum(0);b=w.sum(0)
    z=odds(s,len(y))
    return torch.stack([z,odds(b,len(y)),odds(s,s+b),z],-1)
def costs(y,count):
    # For i < j compute the exact magnitude of the AP change. Unknown
    # entries have no retrieval credit and are excluded from the sign loss.
    n,k=y.shape
    a=(y>0).float()
    idx=torch.arange(1,k+1,dtype=a.dtype)
    ahead=F.pad(a.cumsum(1),(1,0))
    weighted=F.pad((a/idx).cumsum(1),(1,0))
    left,right=torch.triu_indices(k,k,offset=1)
    delta=(ahead[:,left]+1.)/(left+1.)-(ahead[:,right]+1.-a[:,left])/(right+1.)
    delta+=weighted[:,right]-weighted[:,left+1]
    delta/=count.clamp(min=1.)[:,None]
    valid=a[:,left]!=a[:,right]
    assert (delta[valid]>=-1.e-6).all()
    value=(.27+torch.sqrt(delta.clamp(min=0.)*8.))*valid
    pair=value/value.sum(1,keepdims=True).clamp(min=.3)
    return torch.stack([a,(y<0).float(),(y!=0).float()],2),pair
def loss(offset,x,truth,pairs,weights):
    a,w,measured=truth.unbind(2)
    active,weak,sign,order=(x+offset[None]).unbind(2)
    likelihood=lambda score,label:F.binary_cross_entropy_with_logits(score,label,reduction='none')
    active_loss=likelihood(active,a)
    other=likelihood(weak,w)
    label=(likelihood(sign,a)*measured).sum(1)/measured.sum(1).clamp(min=1.)
    l,r=torch.triu_indices(a.shape[1],a.shape[1],offset=1)
    compare=(order[:,l]-order[:,r])*(a[:,l]-a[:,r])
    mistake=(pairs*F.softplus(-compare)).sum(1)
    margin=.44*mistake+.36*active_loss.sum(1)+.14*other.sum(1)+.22*label
    return (margin*weights).mean()+.018*x.square().mean()
def synthetic():
    rows=torch.arange(1024)[:,None]
    y=((rows>>(torch.arange(10)))%2).float()
    count=y.sum(1)
    _,pair=costs(y,count)
    def grade(x):return (x*x.cumsum(1)/torch.arange(1,11)).sum(1)/count.clamp(min=1)
    base=grade(y)
    for k,(i,j)in enumerate(torch.triu_indices(10,10,offset=1).T.tolist()):
        test=y.clone();test[:,i]=y[:,j];test[:,j]=y[:,i]
        if k==0:measured=[]
        measured.append((grade(test)-base).abs())
    delta=torch.stack(measured,1)
    v=torch.where(delta>1.e-7,.27+torch.sqrt(delta*8.),0.)
    assert torch.max((pair-v/v.sum(1,keepdims=True).clamp(min=.3)).abs())<2.e-5
    x=torch.randn(7,10,15)
    y=torch.randint(-1,2,(7,10))
    truth,pairs=costs(y,(y>0).sum(1))
    for attend in (False,True):
        model=Revise(15,attend).eval()
        out=model(x)
        perm=torch.randperm(10)
        torch.testing.assert_close(model(x[:,perm]),out[:,perm],atol=2.e-6,rtol=1.e-5)
        l=loss(prior(y),out,truth,pairs,torch.ones(len(x)))
        l.backward()
        assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in model.parameters())
if __name__=='__main__':
    torch.set_num_threads(1);synthetic()
