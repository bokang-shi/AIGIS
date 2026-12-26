"""Conditional first-assay retrieval without a fixed vocabulary of output heads.

Scores for every then-unobserved protein, learned on earlier snapshots.
The metadata term predicts ascertainment. Ligand evidence reaches receivers
via molecular offers propagated through dated protein relationships or
via a learned molecule-to-protein bilinear interaction.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
G=8
KINDS=('prior','graph','dual','joint','contrast','activity','biological','align')
def dense(i,h,o,drop):
 return nn.Sequential(nn.Linear(i,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(drop),nn.Linear(h,o))
class Horizon(nn.Module):
 def __init__(self,mode='joint',width=48,drop=.25):
  super().__init__()
  assert mode in KINDS
  self.mode=mode;self.d=width
  self.use_edge=mode not in ('dual','prior')
  self.use_pair=mode not in ('graph','prior','biological')
  # No embedding table keyed by accession or publication ID.
  self.history=nn.Sequential(nn.Dropout(drop*.65),nn.Linear(180+3*G,96),
                   nn.LayerNorm(96),nn.SiLU(),nn.Dropout(drop),nn.Linear(96,2+2*width))
  self.message=dense(25*2+1,96,G,.18)
  self.near=dense(25*2,72,G*2,.16)
  self.compound=nn.Sequential(nn.Dropout(drop*.60),dense(384,192,2*width,drop))
  self.strength=nn.Parameter(torch.tensor([-.9,-.30,-1.2,-1.9,-2.6,-.32,-.18,-1.43]))
  self.polar=nn.Parameter(torch.zeros(G))
  self.intensity=nn.Parameter(torch.tensor([1.3,1.1,1.0,1.15,.75,1.15,1.55,.95]))
  self.prior_scale=nn.Parameter(torch.tensor(1.))
  self.temperature=nn.Parameter(torch.tensor([1.95,1.30]))
  self.register_buffer('eps',torch.tensor([.038,.014,.023,.022,.055,.018,.003,.023])[:,None,None])
 def state(self,g):
  control=g.metadata
  if self.mode=='biological':
   # Use relationships without the separate annotation-density forecast.
   control=torch.zeros_like(control)
  x=self.history(torch.cat([control,g.static],1))
  return x
 def forward(self,g,x,ids,molecule,*,state=None):
  b,k,d=x.shape
  meta=self.state(g) if state is None else state
  offer=(meta[:,0]*self.prior_scale)[None].expand(b,-1)
  sign=meta[:,1][None].expand(b,-1)
  partial=offer
  if self.use_edge:
   # Data include the receptor-level molecular peak, fractional response,
   # active vote, evidence concentration, and many-view agreement.
   maxes=x.amax(1,True)
   index=torch.arange(k,device=x.device,dtype=torch.float32)
   loc=(index+1.).rsqrt()[None,:,None].expand(b,-1,-1)
   learned=self.message(torch.cat([x,x-maxes,loc],2))
   # Centring within one molecule protects every prediction against batch
   # composition. Initialise with both global and specialist sources.
   anchor=1.45*x[:,:,13].clamp_min(.0002).log()+13*x[:,:,8]-.31*x[:,:,0]+.36*x[:,:,14]
   attention=learned+anchor[:,:,None]*self.intensity[None,None,:].clamp(.15,3.)
   probs=attention.softmax(1).permute(2,0,1).contiguous()
   weight=probs.new_zeros(G,b,len(g.donor)).scatter_(2,ids[None].expand(G,-1,-1),probs)
   y=torch.bmm(weight.half(),g.edges).float()
   h=(y+self.eps).log()-(g.mean[:,None]+self.eps).log()
   support=self.near(torch.cat([maxes[:,0],x.mean(1)],1)).reshape(b,2,G)
   gains=F.softplus(self.strength+.6*support[:,0]).T
   response=.32*(self.polar+.35*support[:,1]).tanh().T
   offer=offer+(gains[:,:,None]*h).sum(0)
   sign=sign+(response[:,:,None]*h).sum(0)
  if self.use_pair:
   z=self.compound(molecule).reshape(b,2,self.d)
   t=meta[:,2:].reshape(-1,2,self.d)
   # A norm bound prevents the two towers from learning unbounded prior terms.
   z=F.normalize(z,dim=2);t=F.normalize(t,dim=2)
   value=torch.bmm(z.transpose(0,1),t.permute(1,2,0))
   value=value*self.temperature.clamp(.2,3.75).exp()[:,None,None]
   offer=offer+value[0];sign=sign+value[1]
  return offer,sign,partial

def objective(net,g,data):
 q,sign,prior=net(g,*[data[k]for k in ('x','ids','molecule')])
 which=data['rec'];valid=which>=0
 bb,j=torch.where(valid);tt=which[bb,j]
 y=data['sign'][bb,j];weighted=net.mode in ('contrast','activity','align')
 w=data['weight'][bb,j]if weighted else torch.ones_like(y)
 active=y==1;measured=y>=0
 def average(a,mask=1.):
  return (w*mask*a).sum()/(w*mask).sum().clamp_min(1.)
 retrieve=average(-q.log_softmax(1)[bb,tt])
 a=q+F.logsigmoid(sign)
 capture=average(-a.log_softmax(1)[bb,tt],active)
 response=average(F.binary_cross_entropy_with_logits(sign[bb,tt],y.clamp_min(0.),reduction='none'),measured)
 # Multiple queries with the same reported protein form a multi-positive
 # receiver loss. Its gradient cannot be reduced by a row-constant prior.
 reverse=average(-q.log_softmax(0)[bb,tt])
 if net.mode=='activity':wq,wa,wr,ws=.38,.72,.27,1.5
 elif net.mode=='align':wq,wa,wr,ws=.42,.38,1.2,.88
 elif net.mode=='contrast':wq,wa,wr,ws=.68,.42,.62,.9
 else:wq,wa,wr,ws=.7,.3,.0,.9
 loss=wq*retrieve+wa*capture+wr*reverse+ws*response
 return loss,torch.stack([loss.detach(),retrieve.detach(),capture.detach(),response.detach(),reverse.detach()])

