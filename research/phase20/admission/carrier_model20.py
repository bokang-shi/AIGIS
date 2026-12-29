"""Independent, query-local evidence propagation and residual order learning."""
import torch
from torch import nn
import torch.nn.functional as F
from expert_model20 import columns,smooth_ap

ARMS=('linked','rematched','rewired','isolated','exposure')
D=48
B=8
W=72
K=12
P=220
V=18
INPUT=P+2+3*V
EDGE=16

def evidence(x,mask,native):
    """Score rank, normalized score margin and gap to rank ten in 18 channels."""
    v=x.index_select(-1,native).transpose(1,2).contiguous().float()
    v.masked_fill_(~mask[:,None,:],-1.e5)
    sorted_v=v.sort(2).values
    i0=torch.searchsorted(sorted_v,v,side='left')
    i1=torch.searchsorted(sorted_v,v,side='right')
    rank=72.5-.5*(i0+i1).float()
    gap=(sorted_v[:,:,-1:]-sorted_v[:,:,-10:-9]).clip(min=.9)
    ten=torch.asinh(2.*(v-sorted_v[:,:,-10:-9])/gap)
    lead=((v-sorted_v[:,:,-1:])/gap).clip(min=-5.)
    return torch.cat([-.8*torch.log(rank),lead,ten],1).transpose(1,2)

def messages(x,breadth):
    role=x[:,:,:,0].long()
    valid=(role>0).unsqueeze(3)
    # B exposure, contradictory or unresolved, and no evidence each have distinct codes.
    a=F.one_hot(role,7)[:,:,:,1:].float()
    ratio=x[:,:,:,1:].float()/255.
    center=(ratio.sum(3,keepdim=True)+ratio[:,:,:,:1])/6.
    confidence=2.*torch.log1p(center)
    neighbor=center-center[:,:,:1]
    count=torch.log1p(breadth.float()).unsqueeze(3)*.5
    rank=torch.arange(1,K+1,dtype=torch.float32,device=role.device)
    strength=torch.rsqrt(rank)[None,None,:,None].expand_as(center)
    return torch.cat([a,ratio*2.,confidence,4.*neighbor,count,strength,
                      valid.float()],3).masked_fill(~valid,0.)

class Carrier(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:raise KeyError(arm)
        self.arm=arm
        self.register_buffer('transform',torch.stack([torch.zeros(P+2),torch.ones(P+2)]))
        self.register_buffer('ballots',torch.zeros(V,dtype=torch.int64))
        self.encode=nn.Sequential(nn.Linear(INPUT,D),nn.LayerNorm(D),nn.SiLU(),nn.Dropout(.13),
                                  nn.Linear(D,D),nn.LayerNorm(D))
        self.signal=nn.Linear(D,B)
        self.occurrence=nn.Linear(EDGE,B)
        self.combine=nn.Sequential(nn.Linear(EDGE+4+2*B,20),nn.SiLU(),nn.Linear(20,13))
        self.read=nn.Sequential(nn.Linear(D+12,D),nn.LayerNorm(D),nn.SiLU(),nn.Dropout(.1),nn.Linear(D,D))
        self.decide=nn.Sequential(nn.Linear(3*D,D),nn.SiLU(),nn.Dropout(.15),nn.Linear(D,5))
        self.delegate=nn.Sequential(nn.Linear(2*D,D),nn.SiLU(),nn.Dropout(.1),nn.Linear(D,V))
    def setup(self,calibration,names):
        self.transform.copy_(calibration)
        self.ballots.copy_(torch.as_tensor(columns(names)+(P,P+1)))
    def prepare(self,raw,prior,mask):
        x=torch.cat([raw[:,:,:P].float(),prior.float()],2)
        scaled=torch.asinh((x-self.transform[0])/self.transform[1]).clamp(-5.,5.)
        votes=evidence(x,mask,self.ballots)
        return torch.cat([scaled,votes],2).masked_fill(~mask[:,:,None],0.)
    def share(self,h,attrs,nodes,relation):
        n=h.size(0)
        if self.arm=='exposure':
            attrs=attrs.clone()
            attrs[:,:,:,:6]=0.
        valid=attrs[:,:,:,-1:]>.5
        source=torch.tanh(self.signal(h)[:,:,None,:]+self.occurrence(attrs))
        source=source.masked_fill(~valid,0.)
        if self.arm=='isolated':
            contribution=torch.zeros_like(source)
            similarity=torch.zeros_like(relation[:,:,:,:4])
        else:
            index=nodes[:,:,:,int(self.arm=='rewired')].long()
            index=(index+torch.arange(n,device=nodes.device)[:,None,None]*(W*K)).reshape(-1)
            # Profile keys never cross a molecule boundary. Subtract each incoming
            # edge to leave messages from other nominated receivers only.
            send=source.reshape(n*W*K,B)
            groups=torch.zeros_like(send).index_add_(0,index,send)
            peers=(groups.index_select(0,index)-send).reshape(n,W,K,B)
            count=relation[:,:,:,:1].float()
            contribution=peers/count.clamp_min(1.).pow(.75)
            i=7 if self.arm=='rewired'else 4 if self.arm=='rematched'else 1
            binding=relation[:,:,:,i:i+3].float()
            if self.arm=='exposure':binding=binding.clone();binding[:,:,:,2]=0.
            similarity=torch.cat([torch.log1p(count),binding*3.],3)
        both=torch.cat([attrs,similarity,source,contribution],3)
        u=self.combine(both)
        weight=F.softmax(u[:,:,:,0].masked_fill(~valid[:,:,:,0],-100.),2)
        return (weight[:,:,:,None]*u[:,:,:,1:].masked_fill(~valid,0.)).sum(2)
    def forward(self,z,mask,prior,edge,nodes,relation):
        h=self.encode(z)
        link=self.share(h,edge,nodes,relation)
        h=h+self.read(torch.cat([h,link],2))
        pooled=h.masked_fill(~mask[:,:,None],0.).sum(1)/mask.sum(1,keepdim=True)
        entry,utility=prior.float().unbind(2)
        start=.37*entry+.63*utility
        beta=F.softmax(start.masked_fill(~mask,-1.e4),1)
        lead=(h*beta.unsqueeze(2)).sum(1)
        scores=self.decide(torch.cat([h,pooled[:,None,:].expand_as(h),lead[:,None,:].expand_as(h)],2))
        correction,risk,sign,dose,diff=scores.unbind(2)
        alpha=F.softmax(self.delegate(torch.cat([pooled,lead],1)),1)
        offset=P+2
        votes=1.1*z[:,:,offset:offset+V]+1.5*z[:,:,offset+V:offset+2*V]
        m=F.softmax(votes.masked_fill(~mask[:,:,None],-1.e4),1)
        context=torch.log((alpha[:,None,:]*m).sum(2).clamp_min(1.e-9))
        context=context-context.amax(1,keepdim=True)
        rank=correction+(.56+.52*torch.sigmoid(dose))*start+.44*context
        # The rank residual and study propensity are intentionally independent
        # terminal heads. Conditional response uses measured contrasts alone.
        out=torch.stack([rank,risk-2.7,sign,context,diff+.56*utility],2)
        return out.masked_fill(~mask[:,:,None],-100.)
def objective(out,mask,y,npos,weight,progress):
    main,risk,sign,context,relative=out.unbind(2)
    pos=(y>0)&mask;weak=(y<0)&mask
    observed=pos|weak
    p=pos.sum(1).float().clamp_min(1.)
    occ=observed.sum(1).float().clamp_min(1.)
    def contrast(x,neg):
        total=torch.logsumexp(x.masked_fill(~neg,-1.e3),dim=1,keepdim=True)
        return (pos*F.softplus(total-x)).sum(1)/p
    occurrence=F.binary_cross_entropy_with_logits(risk,observed.float(),reduction='none')
    conditional=F.binary_cross_entropy_with_logits(sign,pos.float(),reduction='none')
    loss=contrast(main,mask&~pos)+.24*contrast(main,weak)
    loss+=.23*(mask*occurrence).sum(1)/(occ+1.8)+.4*(observed*conditional).sum(1)/occ
    loss+=.12*contrast(context,mask&~pos)+.27*contrast(relative,weak)+.1*contrast(sign,weak)
    if progress>.18:
        loss-=1.45*smooth_ap(main,pos,mask,npos,.90-.51*progress)
    return torch.dot(loss,weight)/weight.sum().clamp_min(.1)
