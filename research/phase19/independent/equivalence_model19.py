"""Paired reporting and signed contrast within the same anonymous molecular graph."""
import torch
from torch import nn
from torch.nn import functional as F
from profiles_model19 import bytebank,decode,WIDTH
D=144
H=320
ARMS=('paired','joined','permuted','anonymous','typed')
OUTPUT=('exposure_A','sign_A','exposure_B','sign_B')
# A is the anonymous branch. B carries atom and bond labels in all main arms.
INPUTS={'anonymous':(1,1),'typed':(0,0),'joined':(1,0),'paired':(1,0),'permuted':(1,0)}

def mean_hit(x,select):
    # Equal ligand mass. An empty (e.g. zero active) row is ignored.
    count=select.sum(1,dtype=torch.float32)
    v=(x*select).sum(1)/count.clamp_min(1)
    return v.sum()/(count>0).float().sum().clamp_min(1)

def relative(exposure,signed):
    # Unnormalised log of the product of report mass and conditional activity.
    return exposure+F.logsigmoid(signed)

def principal(exposure,signed,labels,rank=True):
    known=labels!=0
    measured=labels==1
    report=mean_hit(-F.log_softmax(exposure,dim=1),known)
    answer=mean_hit(F.softplus(torch.where(measured,-signed,signed)),known)
    active=mean_hit(-F.log_softmax(relative(exposure,signed),dim=1),measured)if rank else 0.
    return .5*report+.70*answer+.5*active

def integrated(outputs):
    a,b,c,d=outputs.unbind(-1)
    return .5*(a+c),.5*(b+d)

def aggregate(outputs,labels):
    a,b,c,d=outputs.unbind(-1)
    e,s=integrated(outputs)
    return principal(e,s,labels)+.18*(principal(a,b,labels,False)+principal(c,d,labels,False))

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.Sequential(nn.LayerNorm(H),nn.Linear(H,2*H),nn.GELU(),
                                nn.Dropout(.19),nn.Linear(2*H,H),nn.Dropout(.11))
    def forward(self,x):
        return x+self.cell(x)

class Encoder(nn.Module):
    def __init__(self,mu):
        super().__init__()
        self.register_buffer('mu',mu.detach().float().cpu())
        self.register_buffer('gain',(self.mu*(1.-self.mu)).clamp_min(.016).rsqrt().sqrt())
        self.register_buffer('unpack',bytebank('cpu'))
        self.projection=nn.Parameter(torch.randn(3,2048,D)*.034)
        self.expert=nn.Sequential(nn.LayerNorm(D),nn.GELU(),nn.Dropout(.20),nn.Flatten(),
             nn.Linear(3*D,H),Residual(),Residual(),nn.LayerNorm(H),nn.Dropout(.12))
        self.head=nn.Linear(H,2*WIDTH)

    def latent(self,x):
        x=(decode(self.unpack,x)-self.mu)*self.gain
        z=torch.bmm(F.dropout(x,.064,self.training).transpose(0,1),self.projection)
        return self.expert(z.transpose(0,1))

    def forward(self,x):
        return self.head(self.latent(x)).float().reshape(-1,2,WIDTH).transpose(1,2)

    def paired(self,x,targets):
        # Score only the two matched outputs per pair. The shared biases
        # cancel exactly, leaving the difference in log odds.
        z=self.latent(x).float()
        w=self.head.weight[targets].float()
        h=z.shape[0]//2
        return ((z[:h]-z[h:])*w).sum(1)

class Model(nn.Module):
    def __init__(self,frequency,mode):
        super().__init__()
        i,j=INPUTS[mode]
        self.a=Encoder(frequency[i])
        self.b=Encoder(frequency[j])
        self.mode=mode;self.first=i;self.second=j

    def forward(self,x):
        return torch.cat([self.a(x[:,self.first]),self.b(x[:,self.second])],-1)

    def rivals(self,molecules,edges):
        # Store and evaluate positive and placebo assignment under the
        # same orientation, stratum and minibatch sampling. Inputs are
        # historical compounds distinct from present query molecules.
        pairs,heads,weights=edges
        c=2 if self.mode=='permuted' else 0
        address=torch.cat([pairs[:,c],pairs[:,c+1]])
        margin=self.b.paired(molecules[address,self.second],heads)
        weighted=F.softplus(-margin)*weights
        return torch.stack([x.mean()for x in weighted.chunk(2)])

    def objective(self,inputs,labels,molecules,edges):
        fit=aggregate(self(inputs),labels)
        contrast=self.rivals(molecules,edges)
        treatment=.13*contrast[0]+.22*contrast[1]
        use=float(self.mode in ('paired','permuted'))
        return fit+use*treatment,torch.stack((fit.detach(),*contrast.detach().unbind()))

def confidence(z):
    a,b=integrated(z)
    return relative(a,b)

def loss_checks(device):
    trace=[]
    meta=[('none',0),('active',1),('weak',2),('diverse',-1)]
    for scale in (1.,1e4):
        for mode,r in meta:
            x=torch.linspace(-scale,scale,100,device=device).reshape(5,5,4).requires_grad_()
            y=torch.full((5,5),r,dtype=torch.int64,device=device)
            if r<0:y=torch.arange(25,device=device).reshape(5,5)%3
            value=aggregate(x,y)
            value.backward()
            g=x.grad
            assert torch.isfinite(g).all()and torch.isfinite(value)
            assert (g.abs().max()>0).item()==(r!=0)
            # No weak label is fabricated for an unrecorded receptor.
            # Check sign-only gradients. The active-rank denominator
            # deliberately still introduces competition across receptors.
            x.grad.zero_()
            e,s=integrated(x)
            s.retain_grad()
            principal(e,s,y,False).backward()
            assert not (s.grad[y==0]!=0).any()
            trace.append(dict(scale=scale,case=mode,loss=float(value.detach())))
    return trace
