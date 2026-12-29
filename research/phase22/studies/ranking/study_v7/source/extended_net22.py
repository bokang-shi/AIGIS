"""Learn directed chemistry and complementary source-specific assay readouts.

The low-rank interaction table contains latent directions common to measured
C/P and W assays, one contrast per task and separate potency and B heads.
An unsigned B report can teach the marginal exposure model. It cannot
supply an active or weak training label to either measured-assay source.
"""
from fragment_net22 import MolecularEncoder,Residual,torch,nn,F
from geo_net22 import Attend
from themes22 import unpack
from types import SimpleNamespace as NS
import math
class Receptors(nn.Module):
    def __init__(self,s,d,r,drop,structured):
        super().__init__()
        self.structured=structured;self.d=d;self.r=r
        self.targets=nn.Parameter(torch.randn(s,d)*.46)
        self.offset=nn.Parameter(torch.randn(1,5,d)*.22)
        self.inputs=nn.ModuleList([nn.Sequential(nn.Linear(k,d,bias=False),nn.LayerNorm(d),
            nn.SiLU(),nn.Dropout(drop),nn.Linear(d,d,bias=False))for k in (720,1280,1280,1280)])
        self.attend=Attend(d,n=4,p=drop)
        self.merge=nn.Sequential(nn.LayerNorm(d*2),nn.Linear(d*2,2*d,bias=False),nn.GLU(),
            Residual(d,drop),nn.LayerNorm(d),nn.Linear(d,8*r,bias=False))
        self.norm=nn.LayerNorm(r)
        self.drop=nn.Dropout(.095)
    def forward(self,features):
        tokens=[self.targets]
        for z,p in zip(features,self.inputs):tokens.append(p(z))
        state=torch.stack(tokens,1)
        if self.training:
            keep=torch.rand((len(state),4,1),device=state.device)>=.08
            state=torch.cat([state[:,:1],state[:,1:]*keep],1)
        if not self.structured:
            state=torch.cat([state[:,:1],state[:,1:]*0.],1)
        x=self.attend(state+self.offset)
        mixed=self.merge(torch.cat([x[:,0],x[:,1:].mean(1)],-1))
        return self.drop(self.norm(mixed.reshape(len(state),8,self.r))).permute(1,2,0)
class Chemistry(nn.Module):
    def __init__(self,h,d,depth,width,drop,bits,graph):
        super().__init__()
        assert graph or bits
        self.bits=bits;self.graph=graph
        tokens=1
        if graph:
            self.molecule=MolecularEncoder(h,depth,drop=drop*.55)
            self.read=nn.Sequential(nn.Linear(2*h,d),nn.LayerNorm(d))
            tokens+=1
        self.arch=nn.Sequential(nn.Linear(329,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        if bits:
            self.bases=nn.Parameter(torch.randn(5,2048,d)*.05)
            self.sep=nn.LayerNorm(d)
            tokens+=5
        self.types=nn.Parameter(torch.randn(1,tokens,d)*.31)
        self.process=Attend(d,n=4,p=.14)
        self.final=nn.Sequential(nn.LayerNorm(tokens*d),nn.Dropout(drop*.42),nn.Linear(tokens*d,width),
             Residual(width,drop),Residual(width,drop),nn.LayerNorm(width))
    def forward(self,b):
        values=[self.arch(torch.cat([torch.log1p(b.erg.float()),b.metadata],1))[:,None]]
        if self.graph:values.append(self.read(self.molecule(b))[:,None])
        if self.bits:
            fp=F.dropout(unpack(b.fp),.065,self.training)
            u=torch.bmm(fp.transpose(0,1),self.bases).transpose(0,1)
            values.append(self.sep(u))
        state=torch.cat(values,1)
        if self.training:state=state*F.dropout(torch.ones_like(state[:,:,:1]),.055)
        state=self.process(state+self.types)
        return self.final(state.flatten(1))
class Report(nn.Module):
    def __init__(self,prior,d=192,h=128,depth=4,width=576,r=144,drop=.25,graph=True,
                 bits=False,structured=True,decompose=True):
        super().__init__()
        self.r=r;self.decompose=decompose
        self.chemistry=Chemistry(h,d,depth,width,drop,bits,graph)
        self.receptors=Receptors(len(prior),d,r,drop*.64,structured)
        self.head=nn.Sequential(nn.Dropout(drop*.4),nn.Linear(width,8*r))
        self.gain=nn.Parameter(torch.tensor([.90,.88,.60,.70,.68,.49,.31,.82]))
        self.bias=nn.Parameter(prior.clone())
        self.shift=nn.Parameter(torch.tensor(.22))
    def project(self,chemical,table):
        query=self.head(chemical).view(-1,8,self.r).transpose(0,1)
        levels=torch.bmm(query,table).float()*(self.r**-.5)
        if self.decompose:
            center,offset=levels[:3],levels[3:6]
            levels=torch.cat([center+.45*offset,center-.55*offset,levels[6:]],0)
        return levels.permute(1,2,0)*self.gain+self.bias
    def forward(self,b,data):
        return self.project(self.chemistry(b),self.receptors(data))
def objective(v,b,shift,power=.72,weights=(.34,.51,.6,.26,.30,.21,.26),depth=0):
    # Each molecule belongs to one collection. Query rows have no domain
    # identifier and cannot enter the loss. Scores for the other source are
    # neither constrained nor implicitly treated as all-negative.
    pos,obs=b.ask
    r=torch.arange(len(v),device=v.device)
    selector=(b.domain!=0).long()*3
    score=v.transpose(1,2)
    report=score[r,selector];active=score[r,selector+1];sign=score[r,selector+2]
    px=score[:,6];broad=score[:,7]
    t=obs[:,0].long();y=(obs[:,1]>0).float();known=(obs[:,1]!=0).float()
    ungraded=1.-known
    def rows(x):return x.new_zeros(len(v)).index_add_(0,pos,x)
    listing=rows(known)
    yes=rows(y);count=listing.clamp_min(1.).pow(power)
    active_count=yes.clamp_min(1.).pow(power)
    usable=(listing>0).float()
    expected=report[pos,t];logit=active[pos,t];polarity=sign[pos,t]
    exposure=(F.softplus(report).sum(1)-rows(expected*known+F.softplus(expected)*ungraded))*usable
    entry=(F.softplus(active).sum(1)-rows(logit*y+F.softplus(logit)*ungraded))*usable
    measured=rows(known*(F.softplus(polarity)-y*polarity))
    quantitative=rows(obs[:,3]*F.smooth_l1_loss(px[pos,t]+shift*(obs[:,4]-.5),obs[:,2],reduction='none',beta=.60))
    # Exclude unsigned entries explicitly from the denominator in the
    # active likelihood. Unmeasured targets still compete for nomination.
    partition=torch.logsumexp(active,1)
    missing=rows(ungraded*torch.exp((logit-partition[pos]).clamp(max=0.))).clamp(max=.999999)
    relative=partition+torch.log1p(-missing)
    ranking=rows(y*(relative[pos]-logit))
    conditional=polarity+.45*px[pos,t]*(b.domain[pos]==0)
    protective=conditional.clamp(-9.,9.)
    pair=torch.log1p(rows(y*torch.exp(-protective))*rows((known-y)*torch.exp(protective)))
    bcount=rows(obs[:,5])
    report_B=(F.softplus(broad).sum(1)-rows(obs[:,5]*broad[pos,t]))*(b.domain==2)
    terms=torch.stack([exposure/count,entry/active_count,measured/count,quantitative/count,ranking/active_count,
             pair,report_B/bcount.clamp_min(1.).pow(power)],1)
    normal=torch.ones_like(listing)
    normal=torch.where(b.domain==0,1.34*normal,normal)
    if depth:
        # Extra emphasis on within-assay choices, without imposing a sign
        # on unobserved molecules.
        mixed=(yes>0)&(yes<listing)
        normal=normal*(1.+.53*mixed.float())
    means=(terms*normal[:,None]).mean(0)
    return (means*means.new_tensor(weights)).sum(),means.detach()
def virtual(v):
    r,a,s,h,b,w,px,exposure=v.unbind(-1)
    cp_direct,wb_direct=a.sigmoid(),b.sigmoid()
    cp_conditional=r.sigmoid()*s.sigmoid();wb_conditional=h.sigmoid()*w.sigmoid()
    cp=.56*cp_direct+.44*cp_conditional
    wb=.56*wb_direct+.44*wb_conditional
    return dict(cp=cp,wide=wb,combined=.52*cp+.48*wb,
        discovery=.44*cp+.46*wb+.10*exposure.sigmoid(),
        direct=.52*cp_direct+.48*wb_direct,report=.52*r.sigmoid()+.48*h.sigmoid(),
        response=.54*r.sigmoid()*(s*.72+px*.54).sigmoid()+.46*wb_conditional,
        consensus=(cp*wb).clip(min=1.e-16).sqrt())
