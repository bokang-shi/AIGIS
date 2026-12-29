"""Joint likelihood and signed differences within the approved historical training set."""
from response_design19 import *
import torch
from torch import nn
from torch.nn import functional as F
ARMS=['threshold','quantitative','crossed','biology','reassigned','decoy','sequence','strict']
STEPS=[6,12,18,24]
AVERAGE=[.10,.30,.35,.25]
BATCH=1536
PAIRS=144
def bit():
 return ((torch.arange(256,dtype=torch.int32)[:,None]>>torch.arange(8))&1).float()
def centres(x):
 t=bit();val=torch.zeros(5,2048)
 for piece in x.split(1024):val+=t[piece.long()].reshape(len(piece),5,-1).sum(0)
 return val/len(x)
def basis(z,arm):
 if arm in ('crossed','quantitative','threshold'):return np.zeros_like(z.bio['biology'])
 x=z.bio[arm if arm in z.bio else 'biology']
 if arm=='reassigned':return x[np.random.default_rng(814387).permutation(T)]
 return x
class Predictor(nn.Module):
 def __init__(self,mean,relation,support,arm,width=736,latent=384):
  super().__init__()
  self.arm=arm
  self.register_buffer('mean',mean)
  self.register_buffer('inverse',(mean*(1.-mean)+.018).pow(-.38))
  self.register_buffer('bit',bit())
  self.register_buffer('rel',torch.tensor(relation,dtype=torch.float32))
  c=torch.as_tensor(support,dtype=torch.float32)
  self.register_buffer('share',(torch.tensor([.25,.30,.95,.55,.55,.55,.55,.45])[None,:,None]*(.61+.49*torch.rsqrt(1.+c/40.))[None,None,:]))
  self.register_buffer('weight',torch.sqrt(c/(c+11.))[None,None,:])
  self.register_buffer('source',(.55*(c+1.).log())[None,None,:])
  self.stem=nn.Sequential(nn.Linear(10240,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.27))
  self.ff=nn.Sequential(nn.Linear(width,width*2),nn.GLU(),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.24))
  self.head=nn.Sequential(nn.Linear(width,latent),nn.LayerNorm(latent),nn.SiLU(),nn.Dropout(.17))
  self.individual=nn.Linear(latent,8*T)
  self.common=nn.Sequential(nn.Linear(latent,latent),nn.LayerNorm(latent),nn.SiLU(),nn.Linear(latent,8*relation.shape[1]))
  self.potency=nn.Linear(latent,5)
  self.width=nn.Parameter(torch.zeros(4))
 def forward(self,x):
  bits=self.bit[x.long()].flatten(2)
  r=(bits-self.mean)*self.inverse
  if self.training:
   mask=(torch.rand((len(x),4,1),device=x.device)>.11)/.89
   r=torch.cat([r[:,:1],r[:,1:]*mask],1)
  t=self.stem(r.flatten(1))
  h=self.head(t+self.ff(t))
  individual=self.individual(h).reshape(len(x),8,T)
  protein=self.common(h).reshape(len(x),8,-1)@self.rel.T
  # Frozen coverage shrinkage is identical across the endpoint studies.
  m=individual*self.weight.to(h.dtype)+protein*self.share.to(h.dtype)
  base=self.potency(h)
  return m.float(),base.float()
 def decode(self,x):
  logits,bias=x
  enrollment=logits[:,0:2]+self.source
  common=logits[:,2]+.36*bias[:,0,None]
  endpoints=common[:,None]+.72*logits[:,3:7]+.28*bias[:,1:,None]
  if self.arm=='threshold':spread=.65*torch.ones_like(endpoints)
  else:spread=.13+1.18*torch.sigmoid(logits[:,7:8]+self.width[None,:,None]-.61)
  return enrollment,common,endpoints,spread
 def issue(self,x):
  obs,shared,mu,sigma=self.decode(self(x))
  return torch.cat((obs,shared[:,None],mu,sigma),dim=1)
 def loss(self,pred,n,labels,comparisons):
  obs,shared,mu,sigma=self.decode(pred)
  i,(t,e,k,c,y),(truth,w,rate,reps)=labels
  def avg(a,v):return (a*v).sum()/v.sum().clamp_min(.01)
  def nll(lane):
   return torch.logsumexp(obs[:n,lane],1)[i]-obs[i,lane,t]
  measured=avg(nll(0),rate)
  active=avg(nll(1),rate*(y>0))
  loc=mu[i,e,t];s=sigma[i,e,t]
  # Condition the threshold objective on a reported extreme. Retain the unselected
  # likelihood for the graded objective. Censored values contribute in one direction.
  log_pos=F.logsigmoid((loc-.5)/s)
  log_neg=F.logsigmoid((-.5-loc)/s)
  sign=avg(F.softplus(-(log_pos-log_neg)*y),w*(y!=0))
  standardized=(loc-truth)/s
  exact=s.log()+F.softplus(standardized)+F.softplus(-standardized)
  censored=F.softplus(-c*standardized)
  quant=avg(torch.where(c==0,exact,censored),w)
  u,v=comparisons
  a,b,ep=u
  l,r,et=v
  m=len(a);j=torch.arange(n,n+m,device=t.device)
  ix=torch.arange(n+m,n+m+len(l),device=t.device)
  margin=mu[j,ep,a]-mu[j,ep,b]
  left=mu[ix,et,l]-mu[ix,et,r]
  jx=ix+len(l)
  right=mu[jx,et,r]-mu[jx,et,l]
  paired=F.softplus(-1.65*margin).mean()
  rect=F.softplus(-.96*(left+right)).mean()
  quad=.5*(F.softplus(-1.65*left).mean()+F.softplus(-1.65*right).mean())
  objective=.46*measured+.47*active+.88*sign
  if self.arm!='threshold':objective=objective+1.05*quant
  if self.arm not in ('threshold','quantitative'):objective=objective+.33*paired+.26*rect+.13*quad
  stats=(objective,measured,active,sign,quant,paired,rect,quad)
  return objective,torch.stack([u.detach() for u in stats])
def tests():
 torch.set_num_threads(2);torch.manual_seed(17324)
 m=Predictor(torch.zeros((5,2048)),np.ones((T,5),'f'),np.full(T,116.),'crossed',width=32,latent=24)
 i=torch.arange(6)
 labels=(i,(i+1,i%4,i%2,torch.tensor([0,0,1,1,-1,-1]),torch.tensor([1,-1,1,0,-1,0])),
    (torch.tensor([1.,-1.,.66,.1,-.9,-.2]),torch.ones(6),torch.ones(6),torch.ones(6)))
 p=torch.tensor([[5,10,2],[15,11,0]]).T
 out=m(torch.zeros((12,5,256),dtype=torch.uint8))
 cost,s=m.loss(out,6,labels,(p,p))
 assert torch.isfinite(s).all()
 for u in out:u.retain_grad()
 cost.backward()
 assert torch.isfinite(out[0].grad).all()
 # Equal locations and scales. Bound gradients must point toward the compatible interval.
 raw=torch.zeros((12,8,T),requires_grad=True)
 baseline=torch.zeros((12,5))
 cost,s=m.loss((raw,baseline),6,labels,(p,p))
 cost.backward()
 g=raw.grad
 assert g[3,2,4]<0 and g[5,2,6]>0
 # A reversed pair cancels receptor- and drug-only main effects exactly.
 u=torch.arange(T,dtype=torch.float32)[None,:]+torch.arange(12,dtype=torch.float32)[:,None]
 a=p[0];b=p[1]
 q=u[8:10].gather(1,a[:,None])-u[8:10].gather(1,b[:,None])
 r=u[10:].gather(1,b[:,None])-u[10:].gather(1,a[:,None])
 torch.testing.assert_close(q+r,torch.zeros_like(q))
 say('VALID',s.tolist())
if __name__=='__main__':tests()
