"""Directed molecular messages, receptor-conditioned ranking and activity.

Graph orientation is defined by covalent bonds, with immediate backtracking
removed from the message update. The receptor bank maps static sequence,
domain, site and annotation evidence into four task-specific readouts. The
response and concentration losses are evaluated only on measured records.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
class Residual(nn.Module):
    def __init__(self,n,drop):
        super().__init__()
        self.f=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,n),nn.SiLU(),nn.Dropout(drop),nn.Linear(n,n))
    def forward(self,x):return x+self.f(x)
class MolecularEncoder(nn.Module):
    def __init__(self,width=128,steps=4,groups=8,drop=.16):
        super().__init__()
        self.h=width;self.groups=groups;self.drop=drop
        self.register_buffer('place',torch.tensor([0,56,64,72,78,87,89,97,109,115,149,151]))
        self.register_buffer('limit',torch.tensor([55,7,7,5,8,1,7,11,5,33,1,5]))
        self.register_buffer('field',torch.tensor([0,1,2,3,4,5,6,7,8,9,10,15]))
        self.register_buffer('bond_code',torch.tensor([16,8,4,1]))
        self.opening=nn.Sequential(nn.Linear(176,width),nn.LayerNorm(width),nn.SiLU())
        self.bonds=nn.Embedding(16*16,width)
        self.first=nn.Sequential(nn.Linear(width,width),nn.LayerNorm(width))
        self.units=nn.ModuleList([nn.Sequential(nn.Linear(width,width,bias=False),nn.LayerNorm(width))for _ in range(steps)])
        self.end=nn.Sequential(nn.Linear(width*2,width),nn.LayerNorm(width),nn.SiLU())
        self.queries=nn.Linear(width,groups)
        self.values=nn.Linear(width,width)
        self.read=nn.Sequential(nn.Linear(width*3,width*2),nn.LayerNorm(width*2),nn.SiLU())
    def encode(self,x):
        c=x.index_select(1,self.field).long()
        c[:,4]=(c[:,4]-6).clamp_min(0)
        c=self.place+torch.minimum(c,self.limit)
        features=torch.zeros((len(c),176),device=c.device)
        features.scatter_(1,c,1.)
        z=x[:,11:15].float()
        charge=(z[:,0]-128.)/45.
        charge=torch.where(z[:,0]>0,charge,0.)
        a=torch.stack([charge,(z[:,1]-128.)/40.,z[:,2]/64.,z[:,3]/90.],1)
        features[:,160:164]=a
        features[:,164:168]=a.square().clamp(max=4.)
        features[:,168]=(z[:,0]==0).float()
        features[:,169:175]=((x[:,9,None]>>torch.arange(6,device=c.device))&1).float()
        features[:,175]=(x[:,7].float()/7.).clip(max=2.)
        return self.opening(features)
    def forward(self,b):
        # Each edge holds both directed messages in adjacent rows.
        h=self.encode(b.nodes)
        source=b.edge.flatten()
        encoded=self.bonds((b.bonds.long()*self.bond_code).sum(1)).to(h.dtype)
        base=h.index_select(0,source).view(-1,2,self.h)+encoded[:,None,:]
        initial=self.first(base.flatten(0,1))
        message=F.silu(initial)
        def arrive(x):
            reverse=x.view(-1,2,self.h).flip(1).reshape(-1,self.h)
            total=torch.zeros_like(h).index_add_(0,source,reverse)
            return reverse,total
        for k,unit in enumerate(self.units):
            reverse,bucket=arrive(message)
            visible=bucket.index_select(0,source)-reverse
            write=unit(F.dropout(visible,self.drop*.35,self.training))
            message=.28*message+.72*F.silu(initial+write)
        _,incoming=arrive(message)
        state=self.end(torch.cat((h,incoming),1))
        alpha=torch.sigmoid(self.queries(state).float()).clamp_min(1.e-4)
        value=self.values(state).float()
        selected=(value.view(-1,self.groups,self.h//self.groups)*alpha[:,:,None]).flatten(1)
        pooled=torch.cat([alpha,selected,state.float(),state.float().square()],1)
        pool=pooled.new_zeros((b.count,pooled.shape[1])).index_add_(0,b.location,pooled)
        weight,avg,mean,second=pool.split((self.groups,self.h,self.h,self.h),dim=1)
        avg=(avg.view(-1,self.groups,self.h//self.groups)/weight[:,:,None]).flatten(1)
        n=b.sizes[:,None]
        mean=mean/n
        deviation=(second/n-mean.square()).clamp_min(1.e-5).sqrt()
        return self.read(torch.cat([avg,mean,deviation],-1))
class SemanticBank(nn.Module):
    def __init__(self,targets,m=256,size=160,drop=.16,learned=True):
        super().__init__()
        self.learned=learned;self.dimension=size
        self.projections=nn.ModuleList([nn.Sequential(nn.Linear(a,m,bias=False),nn.LayerNorm(m),
            nn.SiLU(),nn.Dropout(drop),nn.Linear(m,m,bias=False))for a in (720,1280,1280,1280)])
        self.amplitude=nn.Parameter(torch.tensor([.88,.8,.54,.54]))
        self.normalizer=nn.LayerNorm(m)
        self.encoder=nn.Sequential(Residual(m,drop),nn.LayerNorm(m),nn.Linear(m,4*size,bias=False))
        self.identity=nn.Parameter(torch.randn(targets,m)*.45)
    def forward(self,data):
        state=torch.zeros_like(self.identity)
        if self.learned:state=state+self.identity
        for k,(field,operator)in enumerate(zip(data,self.projections)):
            if field is not None:state=state+self.amplitude[k]*operator(field)
        return self.encoder(self.normalizer(state)).view(len(state),4,-1).permute(1,2,0)
class Directed(nn.Module):
    def __init__(self,prior,graph=True,use_fp=True,erg=True,steps=4,h=128,m=640,size=160,drop=.26,depth=2,learned=True):
        super().__init__()
        self.graph=graph;self.use_fp=use_fp;self.erg=erg;self.size=size;self.drop=drop
        assert graph or use_fp
        length=0
        if graph:
            self.fragments=MolecularEncoder(h,steps,drop=drop*.6)
            length+=2*h
        if use_fp:
            self.register_buffer('offset',torch.arange(8,dtype=torch.uint8))
            self.fingerprints=nn.Sequential(nn.Linear(10240,m,bias=False),nn.LayerNorm(m),nn.SiLU())
            length+=m
        if erg:
            self.pharmacophore=nn.Sequential(nn.Linear(329,192),nn.LayerNorm(192),nn.SiLU())
            length+=192
        self.fusion=nn.Sequential(nn.LayerNorm(length),nn.Dropout(drop*.48),nn.Linear(length,m),
            *(Residual(m,drop)for _ in range(depth)),nn.LayerNorm(m))
        self.protein=SemanticBank(len(prior),size=size,drop=drop*.7,learned=learned)
        self.molecule=nn.Sequential(nn.Dropout(drop*.42),nn.Linear(m,4*size))
        self.offsets=nn.Parameter(prior.clone())
        self.endpoint=nn.Parameter(torch.tensor(.2))
    def encode(self,b):
        code=[]
        if self.graph:code.append(self.fragments(b))
        if self.use_fp:
            fp=((b.fp[:,:,:,None]>>self.offset)&1).float().flatten(2)
            if self.training:
                fp=F.dropout(fp,.065)*F.dropout(torch.ones_like(fp[:,:,:1]),.07)
            code.append(self.fingerprints(fp.flatten(1)))
        if self.erg:
            aux=torch.cat([torch.log1p(b.erg.float()),b.metadata],1)
            code.append(self.pharmacophore(aux))
        if len(code)>1 and self.training:
            # Stochastic evidence dropout applies to whole chemical views.
            code=[x*F.dropout(torch.ones_like(x[:,:1]),.06)for x in code]
        return self.fusion(torch.cat(code,1))
    def project(self,hidden,table):
        q=self.molecule(hidden).reshape(-1,4,self.size).permute(1,0,2)
        z=torch.bmm(q,table).float()*(self.size**-.5)
        return z.permute(1,2,0)+self.offsets
    def forward(self,b,profile):
        return self.project(self.encode(b),self.protein(profile))
def objective(outputs,b,endpoint,power=.72,weights=(.38,.5,.55,.28,.3,.2)):
    report,positive,selective,concentration=outputs.unbind(2)
    group,obs=b.ask
    t=obs[:,0].long()
    y=(obs[:,1]>0).float()
    ep=obs[:,4]
    empirical=outputs[group,t]
    v,w,z,level=empirical.unbind(1)
    def rows(x):return x.new_zeros(len(report)).index_add_(0,group,x)
    num=rows(torch.ones_like(y)).clamp_min(1.)
    active=rows(y)
    measured=F.softplus(report).sum(1)-rows(v)
    detected=F.softplus(positive).sum(1)-rows(w*y)
    polarity=rows(F.softplus(z)-z*y)
    regression=rows(obs[:,3]*F.smooth_l1_loss(level+endpoint*(ep-.5),obs[:,2],reduction='none',beta=.6))
    # Listwise positive log-likelihood uses only measured actives as labels.
    # A missing assay is never assigned a weak label in the sign/dose heads.
    logsum=torch.logsumexp(positive,dim=1)
    listwise=rows(y*(logsum[group]-w))
    # Pair contrasts penalise incorrect ordering among the actually tested
    # targets, leaving omitted targets out of the denominator.
    confidence=(z+.5*level).clip(-10,10)
    above=rows(y*torch.exp(-confidence))
    below=rows((1.-y)*torch.exp(confidence))
    inversions=torch.log1p(above*below)
    losses=torch.stack([measured/num.pow(power),detected/active.clamp_min(1.).pow(power),
          polarity/num.pow(power),regression/num.pow(power),listwise/active.clamp_min(1.).pow(power),
          inversions],1).mean(0)
    return (losses*losses.new_tensor(weights)).sum(),losses.detach()
