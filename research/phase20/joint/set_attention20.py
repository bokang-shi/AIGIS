"""Attention from target opportunities to peer lists, followed by target competition."""
import math
import torch
from torch import nn
from torch.nn import functional as F

PAD=11


class Peer(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__()
        self.width,self.heads=width,heads
        self.dim=width//heads
        self.spatial=nn.Sequential(nn.Linear(20,width),nn.SiLU(),nn.Linear(width,width*2))
        self.receptive=nn.Linear(width,width+heads)
        self.preference=nn.Parameter(torch.zeros(PAD+1,heads))
        with torch.no_grad():
            order=torch.arange(1,11,dtype=torch.float)[:,None]
            self.preference[1:11]=torch.linspace(-.5,2.1,heads)[None,:]/order.sqrt()
        self.out=nn.Sequential(nn.Linear(width+heads*4,width),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width,width))
        self.norm=nn.LayerNorm(width)
        self.register_buffer('merit',torch.tensor([0.]+[1./math.sqrt(rank) for rank in range(1,11)]+[0.]))

    def forward(self,h,geometry,ranks):
        n,count,dim=h.shape
        senders=geometry.shape[1]
        lookup=ranks.long()
        left,right=self.spatial(geometry).chunk(2,-1)
        a=self.receptive(self.norm(h))
        key=left.view(n,senders,self.heads,self.dim).transpose(1,2)
        value=right.view(n,senders,self.heads,self.dim).transpose(1,2)
        query=a[:,:,:dim].view(n,count,self.heads,self.dim).transpose(1,2)
        null=a[:,:,dim:].transpose(1,2).unsqueeze(-1)
        pair=query@key.transpose(2,3)/math.sqrt(self.dim)
        bias=F.embedding(lookup,self.preference).permute(0,3,1,2)
        pair=(pair+bias).masked_fill((ranks==PAD).unsqueeze(1),-1.e4)
        weights=torch.softmax(torch.cat((pair,null),dim=-1),dim=-1)
        take=weights[:,:,:,:senders]
        message=(take@value).transpose(1,2).reshape(n,count,dim)
        empty=weights[:,:,:,-1]
        merit=(take*self.merit[lookup].unsqueeze(1)).sum(-1)
        first=(take*(ranks==1).unsqueeze(1)).sum(-1)
        coverage=(take*((ranks>0)&(ranks<PAD)).unsqueeze(1)).sum(-1)
        strengths=torch.cat((empty,merit,first,coverage),dim=1).transpose(1,2)
        return h+self.out(torch.cat((message,strengths),dim=2))


class Set(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__()
        self.width=width
        self.heads=heads
        self.parts=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*width))
        self.add=nn.Linear(width,width)
        self.modify=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.SiLU(),
                                  nn.Dropout(dropout),nn.Linear(2*width,width))
        self.dropout=nn.Dropout(dropout)

    def forward(self,h,legal):
        n,length,d=h.shape
        q,k,v=self.parts(h).view(n,length,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        att=F.scaled_dot_product_attention(q,k,v,attn_mask=legal[:,None,None,:])
        out=h+self.dropout(self.add(att.transpose(1,2).reshape(n,length,d)))
        return out+self.dropout(self.modify(out))


class Net(nn.Module):
    """A field-shared ranker without molecule or receptor embeddings."""
    def __init__(self,width=32,heads=4,layers=1,peers=True,dropout=.075,columns=68):
        super().__init__()
        if width%heads or width<=0 or layers<0:
            raise ValueError('Attention dimensions')
        self.input=nn.Sequential(nn.Linear(columns,width*2),nn.SiLU(),nn.Linear(width*2,width))
        self.neighbours=Peer(width,heads,dropout) if peers else None
        self.layers=nn.ModuleList(Set(width,heads,dropout) for _ in range(layers))
        self.score=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
        self.short=nn.Linear(columns,3)
        with torch.no_grad():
            self.short.weight.zero_()
            self.short.weight[:,1]=torch.tensor((3.,3.,0.))
            self.short.bias[:]=torch.tensor((-4.,-3.,.5))

    def forward(self,x,geometry,rank,legal):
        h=self.input(x)
        if self.neighbours is not None:
            h=self.neighbours(h,geometry,rank)
        for block in self.layers:
            h=block(h,legal)
        return self.score(h)+self.short(x)


def blend(logits):
    p=F.logsigmoid(logits)
    return .60*p[:,:,0]+.40*(p[:,:,1]+p[:,:,2])


def bce(t,f,w):
    contribution=F.binary_cross_entropy_with_logits(t,f.float(),reduction='none')
    return (contribution*w).sum(1)


def soft_rank(logits,hits,legal):
    rank=-F.log_softmax(logits.masked_fill(~legal,-1.e4),dim=1)
    return (rank*hits).sum(1)/hits.sum(1).clamp(min=1)


def objective(raw,labels,legal,weight,mode='complete'):
    reported=labels>0
    nr=reported.sum(1).clamp(min=1)
    reactant=bce(raw[:,:,1],reported,legal)/nr.sqrt()
    if mode=='exposure':
        # No access to sign labels in this branch.
        losses=.60*reactant+soft_rank(raw[:,:,1],reported,legal)
    else:
        active=labels==1
        weak=labels==2
        measured=active|weak
        count=active.sum(1).clamp(min=1)
        rank=blend(raw)
        occurrence=bce(raw[:,:,0],active,legal)/count.sqrt()
        sign=bce(raw[:,:,2],active,measured)/measured.sum(1).clamp(min=1)
        loss=soft_rank(rank,active,legal)
        if mode=='unranked':
            losses=occurrence+.60*reactant+sign
        else:
            losses=.50*occurrence+.32*reactant+.87*sign+loss
            if mode=='preference':
                # Conditional pairwise margin over actual active and weak reports only.
                gap=rank[:,:,None]-rank[:,None,:]
                valid=active[:,:,None]&weak[:,None,:]
                contrast=(F.softplus(-gap)*valid).sum((1,2))/valid.sum((1,2)).clamp(min=1)
                losses=losses+1.75*contrast
            elif mode!='complete':
                raise ValueError(mode)
    return torch.sum(losses*weight)/weight.sum().clamp(min=1.e-7)
