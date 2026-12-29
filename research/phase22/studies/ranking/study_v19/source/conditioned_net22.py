"""Conditional receptor voting with within-ligand and within-target preference.

The eight ordinary outcomes remain available at their prior positions.
An additional conditional interaction chooses among receptors' latent
specialists using a particular ligand, independently for each receptor.
The normalized preference loss requires opposite measured classes.
Unknown and unsigned observations never enter either preference sum.
"""
import math
from extended_net22 import Report,objective,torch,nn,F
class Conditioned(Report):
    def __init__(self,prior,d=192,h=128,depth=4,width=576,r=144,drop=.25,graph=True,
                 bits=False,structured=True,decompose=True,experts=3,head=64):
        super().__init__(prior,d,h,depth,width,r,drop,graph,bits,structured,decompose)
        self.count=experts
        self.head_width=head
        channels=experts*head*2
        self.context=nn.Sequential(nn.LayerNorm(width),nn.Dropout(drop*.45),nn.Linear(width,channels,bias=False))
        self.tasks=nn.Sequential(nn.LayerNorm(4*r),nn.Linear(4*r,2*d),nn.GLU(),nn.LayerNorm(d),
                                 nn.Dropout(drop*.24),nn.Linear(d,channels,bias=False))
        self.standard=nn.LayerNorm(head,elementwise_affine=False)
        self.fraction=nn.Parameter(torch.tensor([.0,.13,.47,.0,.11,.37,.16,.0]))
    def project(self,chemical,table):
        initial=super().project(chemical,table)
        # No response, year or measured-address indicator is available to
        # the mixture. All receptors have exactly the same scoring function.
        features=torch.cat([table[k] for k in (1,2,5,6)],0).T
        K=2*self.count;H=self.head_width
        T=self.tasks(features).reshape(-1,K,H)
        Q=self.context(chemical).reshape(-1,K,H)
        affinity=torch.bmm(self.standard(Q).transpose(0,1),self.standard(T).permute(1,2,0))
        attention,sign=(affinity.float()*(H**-.5)).chunk(2,0)
        message=(torch.softmax(attention*.77,dim=0)*sign).sum(0)
        return initial+message[:,:,None]*self.fraction

def normalized_preference(logits,positive,negative,key,slots):
    # Equal per-comparison directional mass inside a usable group.
    # Clipping only bounds the exponential moment at extreme margins.
    C=(logits/1.3).clamp(-8.,8.)
    values=torch.stack((positive,negative,positive*(-C).exp(),negative*C.exp()),dim=1)
    index=values.new_zeros((slots,4)).index_add_(0,key,values)
    cp,cn,ax,bx=index.unbind(1)
    terms=torch.log1p(math.exp(.42)*ax*bx/(cp*cn).clamp_min(1.))
    usable=(cp*cn>0).float()
    return terms.sum()/usable.sum().clamp_min(1.)

def coupled(v,b,shift,power=.72,weights=(.34,.49,.60,.30,.31,.08,.25),depth=0):
    loss,ledger=objective(v,b,shift,power=power,weights=weights,depth=depth)
    row,observed=b.ask
    t=observed[:,0].long()
    positive=(observed[:,1]>0).float();negative=(observed[:,1]<0).float()
    domain=b.domain[row].long()
    cp=domain==0
    score=v[row,t,torch.where(cp,2,5)]+.4*v[row,t,6]*cp
    # A ligand occurs in only one source. Its measured target panel
    # differentiates signed responses without rewarding study breadth.
    contrast=normalized_preference(score,positive,negative,row,len(v))
    # Never compare signs across historical sources. The second term asks
    # how different ligands respond at a common target in the same source.
    key=domain*v.shape[1]+t
    sequence=normalized_preference(score,positive,negative,key,v.shape[1]*3)
    extra=.33*contrast+.22*sequence
    # The existing trainer preserves seven per-step diagnostics. Slot 5
    # reports weighted total preference loss in the extended program.
    metric=ledger.clone()
    metric[5]=weights[5]*metric[5]+extra.detach()
    return loss+extra,metric

def check():
    y=torch.tensor([1.,1.,0.,0.,0.,1.,0.])
    n=torch.tensor([0.,0.,1.,0.,1.,0.,0.])
    key=torch.tensor([0,0,0,0,1,1,2])
    z=torch.tensor([.2,.6,-.3,8.,.1,.2,-7.])
    p=normalized_preference(z,y,n,key,4)
    a=.5*(math.exp(-.5/1.3)+math.exp(-.9/1.3))
    reference=.5*(math.log1p(math.exp(.42)*a)+math.log1p(math.exp(.42-.1/1.3)))
    assert abs(p.item()-reference)<1e-6
    order=torch.tensor([1,5,6,3,0,2,4])
    torch.testing.assert_close(p,normalized_preference(z[order],y[order],n[order],key[order],4))
    torch.testing.assert_close(p,normalized_preference(-z,n,y,key,4))
    assert p<normalized_preference(-z,y,n,key,4)
    torch.manual_seed(1057)
    prior=torch.zeros((31,8))
    network=Conditioned(prior).eval()
    table=torch.randn(8,network.r,31)
    q=torch.randn(7,576)
    reference=network.project(q,table)
    assert reference.shape==(7,31,8)
    perm=torch.randperm(31)
    torch.testing.assert_close(reference[:,perm],network.project(q,table[:,:,perm]),rtol=1e-4,atol=1e-5)
    torch.testing.assert_close(reference[:1],network.project(q[:1],table),rtol=1e-4,atol=1e-5)
    # A completely unsigned molecule has no preference and no conditional
    # term. Its broad report head remains eligible for the ordinary loss.
    from types import SimpleNamespace as NS
    obs=torch.tensor([[0.,1.,.6,1.,0.,0.],[4.,-1.,-.7,1.,1.,0.],
                      [0.,-1.,-.4,1.,0.,0.],[0.,1.,0.,0.,0.,0.],
                      [0.,0.,0.,0.,0.,1.]])
    b=NS(ask=(torch.tensor([0,0,1,2,3]),obs),domain=torch.tensor([0,0,1,2,0,0,0]))
    gates=b.domain[b.ask[0]]*31+b.ask[1][:,0].long()
    assert gates.tolist()==[0,4,0,31,62]
    labels=b.ask[1][:,1]
    affected=normalized_preference(torch.zeros_like(labels),(labels>0).float(),(labels<0).float(),gates,93)
    assert abs(affected.item()-math.log1p(math.exp(.42)))<1.e-6
    a,terms=coupled(reference,b,network.shift)
    a.backward();assert torch.isfinite(terms).all()
    assert torch.isfinite(network.fraction.grad).all()
    assert network.fraction.grad.abs().sum()>0
    print('Verified normalized opposite-sign groups, source isolation, permutation and singleton inference')
if __name__=='__main__':check()
