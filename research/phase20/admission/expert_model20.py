"""Single-molecule competition among nominations.

All transformation and forward methods take arrays for one or more queries. No
query-to-query attention, caller identity, external files or responses are used.
"""
import math
from typing import NamedTuple
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CHANNELS=('leader','anchor','initial','prior','first','order','record','sort','bio',
          'chem','drug','core','mol_log','attention_log','state_log','adjust_log')
NATIVE=204
SUPPORT=46
AUX=36
NE=len(CHANNELS)
WIDTH=64
NHEAD=4
MODES=('fused','decoy','source','plain','ungated','point','list')
def columns(names):
    if len(names)!=NATIVE or len(set(names))!=NATIVE:raise ValueError('Require the complete historical feature vector.')
    return tuple(names.index(k)for k in CHANNELS)
def ballots(raw,valid,index):
    """Rank scores at the midpoint of each exact tie, including the all-tied case."""
    expert=raw.index_select(-1,index).float().transpose(1,2).contiguous()
    expert.masked_fill_(~valid[:,None,:],-1.e6)
    sort=expert.sort(dim=2).values
    first=torch.searchsorted(sort,expert,side='left')
    last=torch.searchsorted(sort,expert,side='right')
    rank=(expert.size(2)+.5)-.5*(first+last).float()
    logrank=-torch.log(rank)
    # Absolute calibrated scores vary by column; use the range of the
    # strongest ten as a local scale and restrict the contribution of outliers.
    spread=(sort[:,:,-1:]-sort[:,:,-10:-9]).clamp_min(.6)
    margin=((expert-sort[:,:,-1:])/spread).clamp_min(-4.)
    logits=1.15*logrank+1.4*margin
    ball=F.log_softmax(logits.masked_fill(~valid[:,None,:],-100.),2)
    return torch.stack((ball,.5*logrank,margin),3).transpose(1,2).contiguous()
def stack(raw,valid,pre,mode):
    if mode not in MODES:raise ValueError(mode)
    n=raw[:,:,:NATIVE]
    support=raw[:,:,NATIVE:]
    # Reassignment applies to both GP graph projections and static attention.
    obj=support[:,:,26:36]if mode=='decoy'else support[:,:,16:26]
    if mode in ('source','plain'):obj=torch.zeros_like(obj)
    panel=support[:,:,36:46]
    direct=support[:,:,:16]
    if mode=='plain':
        panel=torch.zeros_like(panel);direct=torch.zeros_like(direct)
    inputs=torch.cat((n,direct,obj,panel),dim=2).float()
    inputs.masked_fill_(~valid[:,:,None],0.)
    return inputs

def scaling(raw,mask,idx,mode):
    # Exclusively preselected outer training rows. For irregular or constant
    # columns, use a bounded scale instead of an unstable denominator.
    x=stack(raw[idx],mask[idx],None,mode)
    x=x[mask[idx]]
    mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(.015)
    return torch.stack((mu,sd),0)
def features(raw,valid,pre,mode,scale):
    x=stack(raw,valid,pre,mode)
    z=torch.asinh((x-scale[0])/scale[1]).clamp(-5.,5.)
    r=pre[:,:,:,1:].float().reshape(*z.shape[:2],2*NE)
    out=torch.cat((z,r),2)
    return out.masked_fill(~valid[:,:,None],0.)

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(WIDTH,3*WIDTH,bias=False)
        self.merge=nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.GELU(),nn.Dropout(.12),nn.Linear(WIDTH,WIDTH))
        self.norm=nn.LayerNorm(WIDTH)
    def forward(self,x,a,b,valid,speaker):
        batch,n,_=x.shape
        q,k,v=self.qkv(x).reshape(batch,n,3,NHEAD,WIDTH//NHEAD).permute(2,0,3,1,4).unbind(0)
        weights=(q@k.transpose(2,3))*.25
        bias=torch.stack((torch.zeros_like(a),5.*a,5.*b,3.*(a+b)),1)
        weights=weights+bias+speaker[:,None,None,:].clamp(-5.,.5)
        eye=torch.eye(n,dtype=torch.bool,device=valid.device)
        adj=valid[:,None,None,:]&(~eye[None,None])
        att=F.softmax(weights.masked_fill(~adj,-1.e4),3)
        value=(att@v.float()).transpose(1,2).reshape(batch,n,WIDTH)
        return self.norm(x+self.merge(torch.cat([x,value],2)))
class Model(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        self.embed=nn.Sequential(nn.Linear(NATIVE+AUX+2*NE,WIDTH),nn.LayerNorm(WIDTH),
              nn.GELU(),nn.Dropout(.13),nn.Linear(WIDTH,WIDTH),nn.LayerNorm(WIDTH))
        self.relate=Layer()
        self.read=nn.Sequential(nn.Linear(WIDTH*2,WIDTH),nn.GELU(),nn.Dropout(.12),nn.Linear(WIDTH,4))
        self.gate=nn.Sequential(nn.Linear(2*WIDTH+2*NE,WIDTH),nn.GELU(),nn.Dropout(.12),nn.Linear(WIDTH,NE))
        self.register_buffer('calibration',torch.stack((torch.zeros(NATIVE+AUX),torch.ones(NATIVE+AUX))))
    def prepare(self,raw,valid,pre):
        return features(raw,valid,pre,self.mode,self.calibration)
    def forward(self,z,valid,pre,idx,biological,assay,matched):
        mask=valid[:,:,None]
        slots=idx.clamp_min(0).long()
        h=self.embed(z)
        votes=pre[:,:,:,0].float().exp().masked_fill(~mask,0.)
        total=votes.mean(2)
        signal=torch.log(total.clamp_min(1.e-7))
        if self.mode!='point':
            i=matched[slots]if self.mode=='decoy'else slots
            a=biological[i[:,:,None],i[:,None,:]].float()
            b=assay[slots[:,:,None],slots[:,None,:]].float()
            if self.mode in ('source','plain'):a=torch.zeros_like(a)
            if self.mode=='plain':b=torch.zeros_like(b)
            h=self.relate(h,a,b,valid,signal)
        safe=h.masked_fill(~mask,0.).float()
        average=safe.sum(1)/mask.sum(1).float()
        pivotal=(safe*total[:,:,None]).sum(1)
        peaks=votes.max(1).values
        alignment=F.cosine_similarity(votes,total[:,:,None],dim=1,eps=1.e-6)
        gate=self.gate(torch.cat((average,pivotal,peaks,alignment),dim=1))
        alpha=F.softmax(gate.float(),1)
        mixture=torch.log((votes*alpha[:,None,:]).sum(2).clamp_min(1.e-9))
        query=pivotal[:,None].expand_as(safe)
        if self.mode=='point':query=torch.zeros_like(query)
        factors=self.read(torch.cat((safe,query),2)).float()
        utility,report,sign,beta=factors.unbind(2)
        if self.mode!='ungated':
            # Center the prior within row so confidence modulation does not
            # introduce a query-dependent intercept into the competitive score.
            prior=mixture-mixture.max(1,keepdim=True).values
            utility=utility+prior*(.5+.9*torch.sigmoid(beta))
        score=torch.stack((utility,report-2.8,sign,mixture),2).masked_fill(~mask,-100.)
        return score,alpha

def smooth_ap(z,positive,valid,count,tau):
    # Row i counts the alternatives predicted above i, excluding the diagonal.
    n=z.size(1)
    compare=torch.sigmoid((z[:,None,:]-z[:,:,None])/tau)
    eye=torch.eye(n,dtype=torch.bool,device=z.device)
    compare=compare.masked_fill(eye,0.)
    rank=1.+(compare*valid[:,None,:]).sum(2)
    active=1.+(compare*positive[:,None,:]).sum(2)
    precision=active/rank
    return (positive*precision*torch.sigmoid((10.5-rank)*1.25)).sum(1)/count.clamp_min(1.)
def objective(scores,y,count,mask,groupweight,mode,progress):
    rank,report,sign,mix=scores.unbind(2)
    pos=(y>0)&mask
    neg=(y<0)&mask
    obs=pos|neg
    a=pos.sum(1).float().clamp_min(1.)
    r=obs.sum(1).float().clamp_min(1.)
    def against(z,other):
        total=torch.logsumexp(z.masked_fill(~other,-1.e3),1,keepdim=True)
        return (F.softplus(total-z)*pos).sum(1)/a
    # Other positive labels do not compete in this term. Eligibility for the
    # sign contrast is restricted to explicit activity vs explicit weak response.
    activity=against(rank,mask&~pos)
    conditional=against(rank,neg)
    affirmative=(F.binary_cross_entropy_with_logits(sign,pos.float(),reduction='none')*obs).sum(1)/r
    detected=(F.binary_cross_entropy_with_logits(report,obs.float(),reduction='none')*mask).sum(1)/(r+2.)
    loss=activity
    if mode!='list':
        loss=loss+.19*detected+.26*affirmative+.22*conditional
    if mode not in ('ungated','point'):loss=loss+.12*against(mix,mask&~pos)
    if progress>=.22 and mode!='point':
        ap=smooth_ap(rank,pos,mask,count,.82-.48*progress)
        loss=loss-1.65*ap
    return (loss*groupweight).sum()/groupweight.sum().clamp_min(.1)
