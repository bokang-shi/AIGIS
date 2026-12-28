"""Independent Prediction over a complete eligible target slate.

No group identifiers, target IDs, original membership, archived order, query
lookup or batch statistics enter the scoring function. Receiver-excluded
feature statistics accompany every fitted state.
"""
import torch
from torch import nn
import torch.nn.functional as F
RANKS=(0,6,12,21,25,29,33,37,41,61,65)
CORE=(0,6,21,25,33,61,65)
# type -> use pooled slate, neighbour residuals, AP loss, signed challenge loss
PLANS={'local':(False,0,False,False),'slate':(True,0,False,False),
       'ap':(True,0,True,True),'mapped':(True,1,True,True),'sham':(True,2,True,True),
       'geometry':(True,1,False,False)}
WIDTH=96
class Matcher(nn.Module):
    def __init__(self,kind,mean,scale):
        super().__init__()
        self.register_buffer('centre',mean)
        self.register_buffer('scale',scale)
        self.register_buffer('ranks',torch.tensor(RANKS,dtype=torch.long))
        self.register_buffer('core',torch.tensor(CORE,dtype=torch.long))
        self.context,self.neighbours,_,_=PLANS[kind]
        # 69 source features, 11 reciprocal ranks, 11 head masses, 5 boundaries.
        self.project=nn.Sequential(nn.Linear(96,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH),nn.LayerNorm(WIDTH))
        self.anchor=nn.Linear(WIDTH,8)
        self.signal=nn.Linear(WIDTH,16,bias=False)
        self.relation=nn.Sequential(nn.Linear(16,WIDTH,bias=False),nn.SiLU(),nn.Linear(WIDTH,WIDTH,bias=False))
        self.gate=nn.Sequential(nn.Linear(8*WIDTH,128),nn.SiLU(),nn.Linear(128,WIDTH*2))
        self.calibrate=nn.Sequential(nn.Linear(WIDTH,128),nn.SiLU(),nn.Linear(128,WIDTH),nn.LayerNorm(WIDTH))
        self.read=nn.Sequential(nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,4))
        self.mix=nn.Parameter(torch.tensor([.4,.2,.45,.6,.25,.1,.0]))
    def forward(self,x,beta=None):
        r=x.float().index_select(-1,self.ranks)
        base=x.float().index_select(-1,self.core)
        init= -1.15*(base*self.mix.softmax(0)).sum(-1)
        margin=torch.stack([r.amin(-1),r.amax(-1),r.mean(-1),(r<.1).float().sum(-1),(r<2.31).float().sum(-1)],-1)
        norm=((x[:,:,:69].float()-self.centre)*self.scale).clamp(-10.,10.)
        d=torch.cat([norm,(-r).exp(),(2.3-r).sigmoid(),margin],dim=-1)
        h=self.project(d)
        a=self.anchor(h).float()
        if self.context:
            # Attention reads competing hypotheses for this query only.
            pooling=(a+init[:,:,None]).softmax(1)
            slate=torch.bmm(pooling.transpose(1,2),h).flatten(1)
            shade,boost=self.gate(slate).chunk(2,dim=1)
            h=h*(1+shade[:,None,:].tanh())+boost[:,None,:]
        if self.neighbours:
            # Fixed, signed partial-correlation coefficients, diagonal identically zero.
            z=self.signal(h)*(init[:,:,None]+2).sigmoid()
            delta=torch.matmul(z.transpose(0,1).flatten(1).T,beta.T).T
            z=delta.reshape(z.shape[1],z.shape[0],z.shape[2]).transpose(0,1)
            h=h+self.relation(z)
        pred=self.read(h+self.calibrate(h)).float()
        logit,reported,sign,mass=pred.unbind(-1)
        return torch.stack([init+logit,init+reported,sign,init+mass],-1)

def weighted_average(value,w):
    return (w*value).sum(1)/w.sum(1).clamp_min(1)

def aperture(s,y,max_active=16,hard=48):
    # Rank of each actual active against the best unreported or weak rivals.
    # A cap applies only to the supplementary exchange loss. The base term is exact.
    pos=(y>0);count=pos.sum(1)
    focus,ii=s.masked_fill(~pos,-1.e4).topk(max_active,1)
    rivals,jj=s.masked_fill(pos,-1.e4).topk(hard,1)
    valid=(focus>-9999.).float()
    z=(rivals[:,None,:]-focus[:,:,None])
    k=torch.arange(max_active,device=s.device)[None,:].float()+1
    reach=(z/.46).sigmoid().sum(2)
    rank=k+reach
    # Approximate AP and sharpen exchanges at the first and tenth slots.
    weight=(10.5-rank).sigmoid()
    ap=(k/rank*weight*valid).sum(1)/count.clamp(1,10)
    incoming=(y.gather(1,jj)<0).float()
    # Use the current places for the challenger weight, detach that weight.
    cutoff=(10.5-rank.detach()).clamp(-3.,2.)
    w=(1/(torch.arange(hard,device=s.device).float()+1.)).sqrt()
    boundary=w[None,None,:]*(1.+.45*incoming[:,None,:])
    e=F.softplus(z+.1)*boundary
    cost=(e.sum(2)/boundary.sum(2)*valid*(1.+.3*cutoff.sigmoid())).sum(1)/count.clamp(1,max_active)
    return (1-ap)+.62*cost

def objective(scores,y,plan,progress):
    _,_,priority,opposition=PLANS[plan]
    s,r,w,d=scores.unbind(-1)
    pos=(y>0).float()
    measured=(y!=0).float()
    weak=(y<0).float()
    a=-weighted_average(s.log_softmax(1),pos)
    b=-weighted_average(r.log_softmax(1),measured)
    c=weighted_average(F.binary_cross_entropy_with_logits(w,pos,reduction='none'),measured)
    # Calibrate an alternative endpoint-aware branch separately from the list logit.
    factor=-weighted_average((d+F.logsigmoid(w)).log_softmax(1),pos)
    base=a+.27*b+.29*c+.24*factor
    if opposition:
        # Both-sign queries only, unbiased by the number of unreported pairs.
        sign_ce=-weighted_average(s.masked_fill(measured==0,-1e4).log_softmax(1),pos)
        base=base+.23*sign_ce*(weak.sum(1)>0)
    if priority and progress>=.18:
        base=base+min(.95,(progress-.18)*1.9)*aperture(s,y)
    return base.mean()

def test():
    torch.set_num_threads(1)
    torch.manual_seed(367)
    n=149;b=5
    x=torch.randn(b,n,78);x[:,:,list(RANKS)]=torch.rand(b,n,len(RANKS))*6
    y=torch.randint(-1,2,(b,n));y[0].fill_(0);y[1].fill_(-1);y[2].fill_(1)
    beta=torch.randn(n,n)/n**.5;beta.fill_diagonal_(0.)
    p=torch.randperm(n)
    for key in PLANS:
        model=Matcher(key,torch.zeros(69),torch.ones(69))
        s=model(x,beta)
        assert s.shape==(b,n,4)and torch.isfinite(s).all()
        loss=objective(s,y,key,.9);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(q.grad).all()for q in model.parameters()if q.grad is not None)
        with torch.no_grad():
            torch.testing.assert_close(model(x[:1],beta),s[:1],atol=2e-5,rtol=2e-5)
            torch.testing.assert_close(model(x[:,p],beta[p][:,p]),s[:,p],atol=2e-5,rtol=2e-5)
    good=torch.arange(100.,0.,-1)[None,:];labels=torch.zeros_like(good);labels[:,0]=1.
    assert aperture(good,labels)<aperture(-good,labels)
    print('PASS six variants, gradients, isolation, equivariance, active reversal')
if __name__=='__main__':test()
