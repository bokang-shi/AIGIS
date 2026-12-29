"""Learn a latent reporting programme from the eligible historical human panels.

Each training example is one primary fingerprint and all its assigned roles.
A teacher can see other receptors on this historical molecule only. Its targets
are masked before any profile encoding and withheld from the softmax reference.
The production-shaped student has one input, the five packed molecular views.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=2117
CHANNELS=6
ROLES=7
VIEW=160
LATENT=352
PROFILES=160
OUTPUT=('priority','active','reported','response','broad','CP_priority','W_priority')
METHODS=('molecule','masked','permuted','count','cp_only')
def bytebank(device):
    return ((torch.arange(256,dtype=torch.uint8,device=device)[:,None]>>torch.arange(8,device=device,dtype=torch.uint8))&1).float()
def decode(table,x):
    return table[x.long()].flatten(2)
@torch.no_grad()
def statistics(packed):
    # Training-only bit frequencies, size-independent of query batches.
    sub=packed[::max(1,len(packed)//75000)]
    tab=bytebank(packed.device)
    freq=sum(decode(tab,z).sum(0) for z in sub.split(2048))/len(sub)
    return freq
def signed_views(info):
    cpact=info&5!=0;cpneg=info&10!=0
    wideact=info&32!=0;wideneg=info&64!=0
    broad=info&16!=0
    c=cpact|cpneg
    w=wideact|wideneg
    cp=(cpact&~cpneg).float();cn=(cpneg&~cpact).float()
    wp=(wideact&~wideneg).float();wn=(wideneg&~wideact).float()
    # An already measured pair never gets a second vote from B.
    # A known weak cannot silently become a positive association.
    active=cp+.58*wp*(~c)+.34*(broad&~(w|c)).float()
    return active,c.float(),w.float(),broad.float(),cp,cn,wp,wn
def partition(y,z=None):
    # Every molecule with two distinct receptors has at least one hidden
    # and one visible target. A repeated source at one target cannot leak.
    known=y>0
    if z is None:z=torch.rand(y.shape,device=y.device)
    low=z.masked_fill(~known,2.).argmin(1,keepdim=True)
    high=z.masked_fill(~known,-2.).argmax(1,keepdim=True)
    visible=(z<.52)&known
    visible.scatter_(1,low,True)
    visible.scatter_(1,high,False)
    return visible&known
def signal(roles,visible,method,perm=None):
    # Only the expressly revealed subset can be forwarded to the teacher.
    x=roles*visible.to(roles.dtype)
    bits=(x[:,None]>>(torch.arange(ROLES,dtype=x.dtype,device=x.device)[None,:,None]))&1
    weights=bits.float()
    if method=='permuted':
        # Independently permute the target axis per batch. All context
        # counts, signs and relationships between sources stay identical.
        if perm is None:perm=torch.randperm(x.shape[1],device=x.device)
        weights=weights[:,:,perm]
    if method=='count':
        # Identity-free exposure control with the same role counts.
        weights=weights.mean(2,keepdim=True).expand(-1,-1,x.shape[1])
    return weights.flatten(1)*weights.sum((1,2))[:,None].clamp_min(1.).rsqrt()
def normalized_loss(z,out,mask):
    # Background enters reporting/retrieval softmax only.
    k=out if mask is None else out*mask
    u=z if mask is None else z.masked_fill(~mask,-1.e4)
    return -(k*F.log_softmax(u,dim=-1)).sum(1)/k.sum(1).clamp_min(.1)
def response_loss(logit,positive,negative,mask):
    a=positive if mask is None else positive*mask
    b=negative if mask is None else negative*mask
    z=(a+b)*F.softplus(logit)-a*logit
    bce=z.sum(1)/(a+b).sum(1).clamp_min(1.)
    # Direct within-molecule contrast, zero on unmeasured or single-sign sets.
    ca=a.sum(1);cb=b.sum(1)
    low=(-(a*logit).sum(1))/ca.clamp_min(1.)
    high=(b*logit).sum(1)/cb.clamp_min(1.)
    pair=F.softplus(low+high)*((ca>0)&(cb>0))
    return bce+.32*pair
def supervised(head,labels,mask=None):
    active,c,w,b,cp,cn,wp,wn=labels
    top,measured,wide,broad,signed,bias=head.unbind(1)
    direct=normalized_loss(top,active,mask)
    exposure=.48*normalized_loss(measured,c,mask)+.26*normalized_loss(wide,w,mask)+.18*normalized_loss(broad,b,mask)
    cp0=response_loss(signed+.30*bias,cp,cn,mask)
    w0=response_loss(signed-.45*bias,wp,wn,mask)
    return direct+exposure+1.25*cp0+.59*w0

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ff=nn.Sequential(nn.LayerNorm(LATENT),nn.Linear(LATENT,2*LATENT),nn.SiLU(),
                              nn.Dropout(.15),nn.Linear(2*LATENT,LATENT))
    def forward(self,z):return z+self.ff(z)
class Programme(nn.Module):
    def __init__(self,frequency,method):
        super().__init__()
        assert method in METHODS and frequency.shape==(5,2048)
        self.method=method
        self.register_buffer('unpack',bytebank('cpu'))
        self.register_buffer('centre',frequency.detach().float().cpu())
        self.register_buffer('gain',(self.centre*(1.-self.centre)).clamp_min(.015).rsqrt().sqrt())
        self.views=nn.Parameter(torch.randn(5,2048,VIEW)*.035)
        self.mix=nn.Sequential(nn.LayerNorm(VIEW),nn.SiLU(),nn.Dropout(.18),nn.Flatten(),
                     nn.Linear(5*VIEW,LATENT),Block(),Block(),nn.LayerNorm(LATENT))
        self.prior=nn.Linear(LATENT,PROFILES)
        self.posterior=nn.Parameter(torch.randn(ROLES*WIDTH,PROFILES)*.50)
        self.decoder=nn.Sequential(nn.Dropout(.12),nn.Linear(LATENT,CHANNELS*WIDTH))
        self.table=nn.Parameter(torch.randn(PROFILES,CHANNELS*WIDTH)*.18)
    def encode(self,bits):
        x=(decode(self.unpack,bits)-self.centre)*self.gain
        # Structured and independent feature dropout are training-only.
        x=F.dropout(x,.075,self.training)
        vec=torch.bmm(x.transpose(0,1),self.views).transpose(0,1)
        if self.training:
            mask=(torch.rand((len(x),5,1),device=bits.device)>=.075)
            mask[:,0]=True
            vec=vec*mask
        return self.mix(vec)
    def decoder_head(self,base,latent):
        m=F.softmax(latent,dim=1)
        expected=m@self.table
        return (base+2.*expected.float()).view(-1,CHANNELS,WIDTH)
    def forward(self,bits):
        state=self.encode(bits)
        return self.decoder_head(self.decoder(state).float(),self.prior(state).float())
    def objective(self,bits,roles):
        if self.method=='cp_only':roles=roles&15
        labels=signed_views(roles)
        s=self.encode(bits);base=self.decoder(s).float()
        prior=self.prior(s).float()
        student=self.decoder_head(base,prior)
        loss=supervised(student,labels)
        # Consume the same assignment draws for all full-history conditions.
        # The minibatches, dropout masks and omitted target opportunities align.
        visible=partition(roles)
        perm=torch.randperm(WIDTH,device=roles.device)
        if self.method in ('molecule','cp_only'):
            return loss.mean(),loss.new_zeros(())
        eligible=visible.any(1).float()
        context=signal(roles,visible,self.method,perm)
        posterior=prior+(context@self.posterior).float()
        history=self.decoder_head(base,posterior)
        outside=~visible
        held=supervised(history,labels,outside)
        # The teacher is trained on unrevealed receptors only. No teacher
        # measurement or outcome is present when student.forward is called.
        info=(F.softmax(posterior.detach(),1)*(F.log_softmax(posterior.detach(),1)-F.log_softmax(prior,1))).sum(1)
        extra=((held+.42*info)*eligible).mean()
        return loss.mean()+.76*extra,extra.detach()
def scores(head):
    a,m,w,b,s,t=head.unbind(1)
    cp=s+.30*t
    wide=s-.45*t
    lcp=F.log_softmax(m,1);lw=F.log_softmax(w,1)
    hcp=lcp+F.logsigmoid(cp)
    hw=lw+F.logsigmoid(wide)
    broad=F.log_softmax(b,1)
    act=F.log_softmax(a,1)
    observed=torch.logaddexp(lcp+math.log(.7),lw+math.log(.3))
    sign=.8*cp+.2*wide
    # Duty of this stage is a relative ranking of recorded actives only.
    # The exposure score is a relative likelihood, not calibrated incidence.
    rank=.52*act+.33*hcp+.12*hw+.03*broad
    return torch.stack((rank,act,observed,sign,broad,hcp,hw),-1)

