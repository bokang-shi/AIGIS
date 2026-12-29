"""Per-query masked nomination and genuine challenger/incumbent exchange.

A pair has three alternatives. The challenger alone is labelled active, the
incumbent alone is labelled active or both agree in retrieval status. An absent
observation never enters the measured-sign term. Use a directional low-rank
interaction and a symmetric co-occurrence adjustment on the common budget.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NATIVE=72
RAW=204
VOTES=16
DIM=48
STRIPE=16
MATCH=('linked','rotated','single','chemical')
def extract(v,loc):
    if v.ndim==2:return v.gather(1,loc)
    return v.gather(1,loc[:,:,None].expand(-1,-1,v.shape[-1]))
def ballots(raw,valid,pick):
    from expert_model20 import ballots as base
    # The priors are evidence only. Final incumbent orders are never passed
    # when deriving the training anchors.
    x=base(raw,valid,pick).half().float()
    relative=x[:,:,:,1:].flatten(2)
    mass=x[:,:,:,0].exp()
    logmass=torch.log(mass.mean(2).clamp_min(1.e-10))
    return relative,logmass,mass
def native_z(raw,valid,choice,scale):
    n=raw.float()
    relative,prior,mass=ballots(n,valid,choice)
    z=torch.asinh((n-scale[0])/scale[1]).clamp(-5.,5.)
    z=torch.cat((z,relative),2).masked_fill(~valid[:,:,None],0.)
    return z.half(),prior.half(),mass.half()
def perturb(mass,valid,rng):
    """Vary list strength without role labels, prevalence or query identity."""
    b,n,k=mass.shape
    weights=torch.randn((b,k),device=mass.device,generator=rng)
    choice=F.softmax(weights*1.5,1)
    base=(mass.float()*choice[:,None,:]).sum(2).clamp_min(1.e-10)
    jitter=torch.randn(base.shape,device=mass.device,generator=rng)
    noise=torch.rand((b,1),device=mass.device,generator=rng)
    order=base.log()+jitter*(.08+.78*noise)
    idx=order.masked_fill(~valid[:,:n],-1.e3).topk(10,1).indices
    # Hide the native branch for a random fraction of non-anchors. Its only
    # purpose is to give the exchange head more deep-only positive examples.
    # This is marginalization of features, never deletion of a receptor.
    blind=torch.rand(base.shape,device=mass.device,generator=rng)<.17
    blind.scatter_(1,idx,False)
    return idx,blind
def project(tags,mode):
    # Aligned and decoy have identical dimensions. Only the aligned GP block
    # and structural links change. All cases and masked encoders stay fixed.
    choice=tags[:,:,17:20]if mode=='rotated'else tags[:,:,14:17]
    if mode=='chemical':choice=torch.zeros_like(choice)
    ranks=tags[:,:,20:23]
    x=torch.cat((tags[:,:,:14],choice,ranks),2).float()/55.
    return torch.cat((x,(ranks>0).float()),2)
def relationships(ids,anchor,bio,panel,matched,mode):
    here=ids.clamp_min(0)
    other=extract(here,anchor)
    panelled=panel[here[:,:,None],other[:,None,:]].float()
    if mode=='rotated':
        here=matched[here];other=matched[other]
    graph=bio[here[:,:,None],other[:,None,:]].float()
    if mode=='chemical':graph=torch.zeros_like(graph)
    return graph,panelled
class Exchange(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MATCH:raise ValueError(mode)
        self.mode=mode
        self.register_buffer('scale',torch.stack((torch.zeros(RAW),torch.ones(RAW))))
        self.embed=nn.Sequential(nn.Linear(23,DIM),nn.LayerNorm(DIM),nn.SiLU(),nn.Linear(DIM,DIM))
        self.add=nn.Sequential(nn.Linear(RAW+VOTES*2,DIM),nn.LayerNorm(DIM),
                                    nn.SiLU(),nn.Dropout(.16),nn.Linear(DIM,DIM))
        self.flag=nn.Parameter(torch.zeros(DIM))
        self.norm=nn.LayerNorm(DIM)
        self.head=nn.Sequential(nn.Linear(2*DIM,DIM),nn.SiLU(),nn.Dropout(.12),
                    nn.Linear(DIM,4+STRIPE*3+6))
        self.info=nn.Parameter(torch.zeros(2))
    def encode(self,z,prior,tags,visible,anchor,blind=None):
        first=visible[:,:NATIVE]
        if blind is not None:first=first&~blind
        add=self.add(z.float())+self.flag
        h=self.embed(project(tags,self.mode))
        h0=h[:,:NATIVE]+add*first[:,:,None]
        h=self.norm(torch.cat((h0,h[:,NATIVE:]),1))
        # No anchor position, name, assay reporting role or question identity.
        seats=extract(h,anchor)
        context=seats.mean(1)
        raw=self.head(torch.cat((h,context[:,None,:].expand_as(h)),2))
        strength,report,sign,slope=raw[:,:,:4].unbind(2)
        offset=torch.where(first,prior.float().clamp(-13.,0.)+.9,0.)
        bias=offset*(.35+.60*torch.sigmoid(slope[:,:NATIVE]))
        # Predict both overall and conditional status. Reporting rates are
        # sparse among these many suggestions, so the initial offset is small.
        logit=strength-4.+F.pad(bias,(0,strength.shape[1]-NATIVE))
        return logit,report-4.,sign,raw[:,:,4:]
    def forward(self,z,prior,tags,ids,anchor,bio,panel,matched,blind=None):
        valid=ids>=0
        strength,report,sign,latent=self.encode(z,prior,tags,valid,anchor,blind)
        pivot=extract(strength,anchor)
        if self.mode=='single':
            direction=0.;correlation=0.
        else:
            u,v,w,local=latent.split((STRIPE,STRIPE,STRIPE,6),2)
            l=extract(u,anchor).transpose(1,2)
            h=extract(v,anchor).transpose(1,2)
            m=extract(w,anchor).transpose(1,2)
            g,a=relationships(ids,anchor,bio,panel,matched,self.mode)
            left=local[:,:,:3];right=extract(left,anchor)
            signed=left[:,:,None,:]-right[:,None,:,:]
            proj=(u@h-v@l)*(.55/math.sqrt(STRIPE))
            direction=proj+g*signed[:,:,:,0]+a*signed[:,:,:,1]+(a*g)*signed[:,:,:,2]
            shared=local[:,:,3:]
            both=shared[:,:,None,:]+extract(shared,anchor)[:,None,:,:]
            correlation=(w@m)*(.3/math.sqrt(STRIPE))
            correlation=correlation+g*(both[:,:,:,0]+self.info[0])+a*(both[:,:,:,1]+self.info[1])
            correlation=correlation+both[:,:,:,2]
        agree=torch.logaddexp(torch.zeros_like(strength[:,:,None]),strength[:,:,None]+pivot[:,None,:])+correlation
        # Exchanging two members changes the sign of the directional term,
        # leaving agreement unchanged even for nonzero protein associations.
        gain=strength[:,:,None]+.5*direction
        loss=pivot[:,None,:]-.5*direction
        gain,loss=torch.broadcast_tensors(gain,loss)
        return strength,report,sign,gain,loss,agree
def objective(result,valid,y,anchor,weight):
    s,r,h,gain,loss,agree=result
    good=y>0;weak=y<0
    seen=good|weak
    active=good.float()
    denom=(active.sum(1)).clamp_min(1.)
    n=(seen.float().sum(1)).clamp_min(1.)
    def hit(t,u,mask):
        element=F.binary_cross_entropy_with_logits(t,u,reduction='none')
        return (element*mask).sum(1)
    # The first loss is catalogue recording, not a binary measurement.
    exposure=hit(r,seen.float(),valid)/(2.+n)
    condition=hit(h,active,seen)/n
    calibration=hit(s,active,valid)/(2.+denom)
    rival=torch.logsumexp(s.masked_fill(good|~valid,-1.e3),1)
    opportunity=(F.softplus(rival[:,None]-s)*active).sum(1)/denom
    # Give a fixed limited fraction of gradient to the long tail while
    # retaining every prospect. The rest concerns plausible displacements.
    prior=torch.softmax(s.detach().masked_fill(~valid,-1.e3)/1.55,1)
    b=extract(good,anchor)
    win=good[:,:,None]&~b[:,None,:]
    miss=(~good[:,:,None])&b[:,None,:]
    either=win|miss
    equal=torch.arange(s.shape[1],device=s.device)[None,:,None]==anchor[:,None,:]
    face=valid[:,:,None]&~equal
    paired=torch.logaddexp(gain,loss)
    logz=torch.logaddexp(paired,agree)
    probability=logz-torch.where(win,gain,torch.where(miss,loss,agree))
    # Pair probability is evaluated for every opponent. Normalize by ten
    # seats and per-query alternatives rather than by role frequencies.
    shape=(.42/valid.sum(1,keepdim=True).float()+.58*prior)*valid
    estimate=(shape[:,:,None]*face*probability).sum((1,2))*.1
    # Recoverable positives which otherwise have tiny proposal mass receive
    # an explicit contrast against a random, plausible incumbent.
    benefit=((F.softplus(loss-gain)*win).sum((1,2))*.1)/denom
    harm=(F.softplus(gain-loss)*miss*shape[:,:,None]).sum((1,2))*.1
    # Only measured A/W sign contrasts enter here.
    direct=good[:,:,None]&extract(weak,anchor)[:,None,:]
    direct_cost=(F.softplus(loss-gain)*direct).sum((1,2))/direct.sum((1,2)).clamp_min(1)
    z=.47*opportunity+.55*calibration+.17*exposure+.32*condition+estimate+.82*benefit+.67*harm+.15*direct_cost
    return (weight*z).sum()/weight.sum().clamp_min(.1)

