"""A candidate-set receptor model for transitions to new analogue series.

The candidate stream receives only reactions documented prior to the
ligand's debut year. A separate query-conditioned distribution over every
eligible receptor may discover targets outside this local neighbourhood.
Three sources of heterogeneity are modelled explicitly: the receptor's
history, chemical series and which target measurements were reported.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from themes22 import unpack,S

class Block(nn.Module):
    def __init__(self,d,p):
        super().__init__()
        self.layers=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GLU(),nn.Dropout(p),nn.Linear(2*d,d))
    def forward(self,x):return x+self.layers(x)

class SetLayer(nn.Module):
    def __init__(self,d,p):
        super().__init__()
        self.start=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.mix=nn.Sequential(nn.Linear(d,d),nn.Dropout(p))
        self.post=Block(d,p)
    def forward(self,x,valid):
        n,k,d=x.shape
        q,u,v=self.qkv(self.start(x)).view(n,k,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,u,v,attn_mask=valid[:,None,None,:])
        return self.post(x+self.mix(y.transpose(1,2).reshape(n,k,d)))

class Forecast(nn.Module):
    def __init__(self,d=160,r=112,width=448,depth=2,drop=.24,bits=True,identity=False,
                 history=True,bio=True,local=True,catalogue=True,channels=720):
        super().__init__()
        self.bits=bits;self.local=local;self.identity=identity;self.history=history
        self.bio=bio;self.catalogue=catalogue;self.r=r;self.depth=depth
        self.n=5
        self.learned=nn.Parameter(torch.randn(S,d)*.3)
        self.protein=nn.Sequential(nn.Linear(channels,2*d,bias=False),nn.LayerNorm(2*d),nn.GELU(),
                 nn.Dropout(drop*.7),nn.Linear(2*d,d,bias=False))
        self.time=nn.Sequential(nn.Linear(34,d),nn.LayerNorm(d),nn.SiLU(),Block(d,drop*.7))
        self.relation=nn.Sequential(nn.Linear(3*d,d),Block(d,drop*.6),nn.LayerNorm(d))
        self.vector=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,self.n*r),nn.Unflatten(-1,(self.n,r)),nn.LayerNorm(r))
        self.offset=nn.Linear(d,self.n)
        self.bits_bank=nn.Parameter(torch.randn(5,2048,d)*.055)
        self.norm=nn.LayerNorm(d)
        self.mix=nn.Sequential(nn.Flatten(start_dim=1),nn.Linear(5*d,width),nn.LayerNorm(width),nn.GELU(),
                 nn.Dropout(drop),Block(width,drop),nn.Linear(width,d),nn.LayerNorm(d))
        self.sample=nn.Sequential(nn.Linear(64,d),nn.LayerNorm(d),nn.SiLU(),Block(d,drop*.65),nn.LayerNorm(d))
        self.input=nn.Sequential(nn.Linear(5*d,d),nn.LayerNorm(d),nn.Dropout(drop*.36))
        self.layers=nn.ModuleList([SetLayer(d,drop*.55)for k in range(depth)])
        self.account=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,self.n))
        self.direct=nn.Sequential(nn.LayerNorm(d*3),nn.Dropout(drop*.5),nn.Linear(3*d,width),
                 Block(width,drop),nn.LayerNorm(width),nn.Linear(width,self.n*r))
        self.start=nn.Parameter(torch.randn(1,1,d)*.27)
        self.scale=nn.Parameter(torch.tensor([.60,.60,.42,.25,.68]))
        self.bias=nn.Parameter(torch.tensor([-6.,-6.,0.,0.,0.]))
        self.level=nn.Parameter(torch.tensor([1.2,1.3,.60,.36,1.2]))
    def targets(self,features,calendar):
        base=self.protein(features)
        ident=self.learned if self.identity else self.learned*0.
        if not self.bio:base=base*0.
        history=self.time(calendar)
        if not self.history:history=history*0.
        receptor=self.relation(torch.cat([base,history,ident],1))
        prior=self.offset(receptor).float()+self.bias
        key=self.vector(receptor).permute(1,2,0)
        return receptor,key,prior
    def forward(self,bits,index,assay,target):
        receptor,key,prior=target
        n=len(index)
        if self.bits:
            raw=unpack(bits)
            if self.training:raw=F.dropout(raw,.072)*F.dropout(torch.ones_like(raw[:,:,:1]),.048)
            x=torch.bmm(raw.transpose(0,1),self.bits_bank).transpose(0,1)
            query=self.mix(self.norm(x))
        else:query=self.start.expand(n,-1,-1)[:,0]
        mask=index>=0;idx=index.clamp(min=0)
        top=receptor[idx]
        if not self.local:assay=assay*0.
        profile=self.sample(assay.float())
        if not self.local:profile=profile*0.
        molecule=query[:,None].expand_as(top)
        state=self.input(torch.cat([profile,top,molecule,top*profile,top*molecule],-1))
        prefix=query[:,None]+self.start
        state=torch.cat([prefix,state],1)
        valid=torch.cat([torch.ones_like(mask[:,:1]),mask],1)
        for update in self.layers:state=update(state,valid)
        positioned=state[:,1:]
        context=state[:,0]
        center=(positioned*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        detail=self.account(positioned).float()*self.level
        local=(detail*mask[:,:,None])if self.local else detail*0.
        body=self.direct(torch.cat([query,context,center],1)).view(n,self.n,self.r).transpose(0,1)
        score=torch.bmm(body,key).permute(1,2,0).float()*self.scale+prior
        if not self.catalogue:score=score*0.+self.bias
        score=score.scatter_add(1,idx[:,:,None].expand_as(local),local)
        return score
def loss(score,obs,weights,power):
    s,a,l,p,r=score.unbind(2)
    n=len(score)
    rows=obs.row;indices=rows,obs.t
    y=obs.y.float()
    positive=torch.zeros(n,device=y.device).scatter_add_(0,rows,y)
    labels=torch.zeros_like(positive).scatter_add_(0,rows,torch.ones_like(y))
    quantity=positive[rows].clamp(min=1.)
    reported=labels[rows].clamp(min=1.)
    def binary(logit,target,norm):
        return ((F.softplus(logit).sum(1)/(1.+norm)**power).sum()-
            (logit[indices]*target/(1.+norm[rows])**power).sum())/n
    report=binary(s,torch.ones_like(y),labels)
    active=binary(a,y,positive)
    reverse=F.binary_cross_entropy_with_logits(l[indices],y,reduction='none')
    sign=(reverse/reported**power).sum()/n
    potency=F.smooth_l1_loss(p[indices],obs.px,reduction='none')
    concentration=(potency*obs.available/reported**power).sum()/n
    # Direct, measured and combined list heads have identical query weights.
    ranking=-(F.log_softmax(r,1)[indices]*y/quantity).sum()/n
    measured=F.logsigmoid(s)+F.logsigmoid(l)
    consensus=torch.logaddexp(F.logsigmoid(a),measured)
    likelihood=-(F.log_softmax(consensus,1)[indices]*y/quantity).sum()/n
    weak=(F.softplus(r[indices]-r.mean(1)[rows]-.75)*(1.-y)/reported).sum()/n
    terms=torch.stack([report,active,sign,concentration,ranking,likelihood,weak])
    return torch.sum(terms*torch.as_tensor(weights,device=terms.device)),terms.detach()
