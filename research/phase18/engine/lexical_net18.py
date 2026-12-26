"""Two-head alignment with a learned transfer path from earlier ligands."""
import torch, math
from torch import nn
from torch.nn import functional as tf
from lexical_data18 import VOCAB,EMBED,NEAR
WIDTH=80
MODES=['cooperate','sequence','articles','wrong','direct','no_sign','balanced','ordinary']
def stack(width,inner,outputs,p=.26):
 return nn.Sequential(nn.Linear(width,inner),nn.LayerNorm(inner),nn.SiLU(),nn.Dropout(p),nn.Linear(inner,outputs))
def unit(x):
 return tf.normalize(x.reshape(-1,2,WIDTH),dim=2)
class Align(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;assert mode in MODES
  self.embed=nn.EmbeddingBag(VOCAB,96,mode='sum',include_last_offset=False)
  self.text=stack(96,144,WIDTH*2)
  self.seq=stack(EMBED,224,WIDTH*2,.35)
  self.common=stack(2*WIDTH,128,WIDTH*2+1)
  self.query=stack(384,224,2*WIDTH,.31)
  self.gate=stack(25*2+1,72,4,.20)
  self.relate=nn.Linear(WIDTH,WIDTH,bias=False)
  self.gain=nn.Parameter(torch.tensor([-.33,-1.05]))
  self.mix=nn.Parameter(torch.tensor([-.30,.05]))
  self.offset=nn.Linear(2*WIDTH,1)
  self.scales=nn.Parameter(torch.tensor([2.9,2.2]))
  self.drop=nn.Dropout(.16)
  self.register_buffer('order',(torch.arange(NEAR,dtype=torch.float32)+1.).rsqrt())
 def encode(self,d):
  i,w=d.wrong if self.mode=='wrong'else d.words
  h=torch.zeros((len(i),2*WIDTH),device=i.device)
  if self.mode!='sequence':
   # Sum of temporally local idf-weighted term vectors. Drop occurrences
   # without conditioning the mask on the outcome or receiver identity.
   b=self.embed(i,per_sample_weights=self.drop(w.float()))
   h=self.text(self.drop(b))
  if self.mode!='articles':
   h=h+self.seq(self.drop(d.sequence.float()))
  x=self.common(h)
  return (unit(x[:,:-1]+.55*h)*d.mask[:,None,None],x[:,-1]*d.mask)
 def molecule(self,d,s,q):
  x=self.query(self.drop(d.m[q].float()))
  bias=self.offset(x)[:,0];z=unit(x)
  if self.mode!='direct':
   t=d.ids[q];a=d.x[q].float();h=a.amax(1,keepdim=True)
   u=self.gate(torch.cat((a,a-h,self.order[None,:,None].expand(len(t),-1,-1)),2))
   att=u[:,:,:2]+(.80*a[:,:,13].clamp_min(.0001).log()+1.8*a[:,:,8])[:,:,None]
   p=att.softmax(1)
   v=(s[t]*p[:,:,:,None]).sum(1)
   alpha=(u[:,:,2:]*p).sum(1)
   v=self.relate(v)*self.mix.tanh()[None,:,None]+v
   z=tf.normalize(z+tf.softplus(self.gain+.5*alpha).clamp_max(2.5)[:,:,None]*v,dim=2)
  return z,bias
 def logits(self,query,protein):
  z,a=query;t,b=protein
  m=torch.bmm(z.transpose(0,1).contiguous(),t.permute(1,2,0).contiguous())
  k=m*self.scales.clamp(1.,3.85).exp()[:,None,None]
  return k[0],k[1]+a[:,None]+b[None]
 def forward(self,d,q,receivers):
  t,b=self.encode(d)
  return self.logits(self.molecule(d,t,q),(t[receivers],b[receivers]))
def objective(model,d,i):
 a=d.objective;q=a.q[i];t=a.i[i];y=a.y[i]
 event,sign=model(d,q,t)
 # Alternative reported receptors from the same molecule and repeated
 # reports on the same receptor are not treated as negatives.
 same=a.known[q[:,None],t[None]]
 pos=event.masked_fill(~same,-1.e5)
 row=event.logsumexp(1)-pos.logsumexp(1)
 col=event.logsumexp(0)-pos.logsumexp(0)
 known=(y>=0).float()
 w=a.w[i].clamp(.04,6.) if model.mode=='balanced'else torch.ones_like(known)
 loss=.62*row+.38*col
 main=(w*loss).sum()/w.sum().clamp_min(1.)
 val=tf.binary_cross_entropy_with_logits(sign.diagonal(),y.clamp_min(0.),reduction='none')
 effect=(known*w*val).sum()/(known*w).sum().clamp_min(1.)
 return main+(0. if model.mode=='no_sign'else .81)*effect,torch.stack((main,effect)).detach()
