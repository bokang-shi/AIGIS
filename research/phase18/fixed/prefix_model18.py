"""Learn expected AP gain directly for a nominated receptor after a prefix.

The exact gain numerator for receptor j is
  Y_j / N * (1 + sum of Y_i over earlier reported actives).
N includes positives missed by all candidates. Its conditional mean therefore
requires first and second normalized moments only. Training observes the
complete empirical gain on randomly sampled prefixes. At prediction both
moments are functions of input evidence, never of an outcome count.
"""
from prefix_data18 import *
from torch import nn
import torch,math,itertools
import torch.nn.functional as F
DIM=72;HEADS=4;PAIR=16;N_REL=8;WINDOW=9
VARIANTS=('prefix','point','native','scrambled')
def hidden(n,h,m,p=.13):
 return nn.Sequential(nn.Linear(n,h),nn.LayerNorm(h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,m))
class Layer(nn.Module):
 def __init__(self):
  super().__init__();self.pre=nn.LayerNorm(DIM);self.key=nn.Linear(DIM,DIM*3)
  self.combine=nn.Linear(DIM,DIM);self.project=hidden(DIM,DIM*2,DIM,.18)
 def forward(self,x,bias):
  n,l,d=x.shape
  a,b,v=self.key(self.pre(x)).reshape(n,l,HEADS,3,DIM//HEADS).permute(3,0,2,1,4)
  heat=(a@b.transpose(-1,-2)).float()/math.sqrt(DIM//HEADS)+bias
  value=(F.softmax(heat,3)@v.float()).transpose(1,2).reshape(n,l,d)
  z=x+self.combine(value)
  return z+self.project(z)
class Learner(nn.Module):
 def __init__(self,model,width):
  super().__init__();self.model=model
  self.embed=hidden(width,128,DIM,.17)
  self.struct=nn.Linear(N_REL,HEADS)
  self.layers=nn.ModuleList([Layer(),Layer()])
  self.fields=hidden(DIM,72,4)
  self.capture=hidden(DIM*2,64,1)
  self.end=nn.Linear(DIM,PAIR)
  self.bias=nn.Linear(DIM,2)
  self.match=nn.Linear(N_REL,1)
  self.joint_bias=nn.Parameter(torch.tensor(-2.55))
 def forward(self,x,features):
  h=self.embed(x);adj=self.struct(features).permute(0,3,1,2).float()
  for layer in self.layers:h=layer(h,adj)
  carrier=self.capture(torch.cat([h.mean(1),h.amax(1)],1)).float()
  active,observed,conditional,marginal=self.fields(h).float().unbind(2)
  score=marginal+.35*active+.30*(observed+F.logsigmoid(conditional))
  logits=torch.cat([score,carrier],1)
  mass=logits.softmax(1)[:,:-1]
  # Symmetric learned normalized co-occurrence is non-negative and cannot
  # exceed either of its two singleton contributions. The diagonal is zero.
  key=self.end(h)
  agreement=(key@key.transpose(1,2)).float()/PAIR**.5
  local,context=self.bias(h).float().unbind(2)
  pair=agreement+local[:,None,:]+local[:,:,None]+self.joint_bias
  pair=pair+.5*(context[:,None,:]*context[:,:,None])
  link=self.match(features).squeeze(3).float()
  pair=pair+.5*(link+link.transpose(1,2))
  upper=torch.minimum(mass[:,None,:],mass[:,:,None])
  joint=upper*torch.sigmoid(pair)
  if self.model=='point':joint=joint*0.
  joint=joint.masked_fill(torch.eye(joint.shape[-1],device=x.device,dtype=torch.bool)[None],0.)
  return dict(logits=logits,single=mass,joint=joint,active=active,report=observed,sign=conditional)
def empirical(y,n):
 active=(y>0).float()
 mass=active/n[:,None].clip(min=1)
 outside=(1.-mass.sum(1,keepdim=True)).clamp(0.,1.)
 joint=active[:,None,:]*mass[:,:,None]
 joint=joint.masked_fill(torch.eye(y.shape[1],device=y.device,dtype=torch.bool)[None],0.)
 return torch.cat([mass,outside],1),joint
def gain(a,b,mask):
 return a[:,None,:]+torch.bmm(mask,b)
def divergence(truth,prediction):
 return prediction-truth*torch.log(prediction.clamp(min=1.e-8))
def random_prefix(score):
 # Half uniform prefixes and half plausible, noisy lists ordered by the
 # learner's current singleton estimates. Apply every cutoff from 1 to 9.
 n,m=score.shape;device=score.device
 u=torch.rand_like(score).clamp_(1.e-6,1.-1.e-6)
 perturbed=-torch.log(-torch.log(u))
 z=score.detach()*(torch.arange(n,device=device)[:,None]%2).float()+perturbed*.60
 pos=(-z).argsort(1).argsort(1)
 return (pos[:,None]<torch.arange(1,WINDOW+1,device=device)[None,:,None]).float()
def criterion(out,y,n,variant):
 truth,pairs=empirical(y,n)
 active=(y>0).float();reported=(y!=0).float()
 singleton=-(truth*F.log_softmax(out['logits'],1)).sum(1)
 sign=(F.binary_cross_entropy_with_logits(out['sign'],active,reduction='none')*reported).sum(1)/reported.sum(1).clamp_min(1)
 measured=F.binary_cross_entropy_with_logits(out['report'],reported,reduction='none').sum(1)
 event=F.binary_cross_entropy_with_logits(out['active'],active,reduction='none').sum(1)
 base=singleton+.40*sign+.10*measured+.12*event
 # Generate identical random numbers for the point control and the learned
 # prefix model. No test-query ordering enters the training protocol.
 prior=random_prefix(out['logits'][:,:-1]);left=1.-prior
 predicted=gain(out['single'],out['joint'],prior)
 desired=gain(truth[:,:-1],pairs,prior)
 prefixes=(divergence(desired,predicted)*left).sum(2).mean(1)
 both=divergence(pairs,out['joint']).sum((1,2))
 loss=base if variant=='point'else base+.54*prefixes+.13*both
 return loss.mean(),torch.stack((loss.mean(),singleton.mean(),sign.mean(),measured.mean(),event.mean(),prefixes.mean(),both.mean())).detach()
def test():
 torch.manual_seed(219);torch.set_num_threads(MAXTH)
 y=torch.tensor([[1,-1,0,1],[0,1,1,1],[-1,0,0,-1]],dtype=torch.int8)
 n=torch.tensor([2,5,0]);a,b=empirical(y,n)
 for idx in itertools.permutations(range(4)):
  use=torch.tensor(idx)
  order=(y[:,use]>0).float()
  proper=((order.cumsum(1)*order)/torch.arange(1,5).float()).sum(1)/n.clamp_min(1)
  utility=a[:,use]+b[:,use][:,:,use].tril(-1).sum(2)
  torch.testing.assert_close((utility/torch.arange(1,5).float()).sum(1),proper)
 x=torch.randn(36,CUT,106)
 rel=torch.rand(36,CUT,CUT,N_REL)
 y=torch.randint(-1,2,(36,CUT));n=(y>0).sum(1)+torch.randint(0,4,(36,))
 for h in VARIANTS:
  learner=Learner(h,106)
  out=learner(x,rel);loss,pieces=criterion(out,y,n,h)
  assert torch.isfinite(loss)
  loss.backward()
  assert all(p.grad is None or torch.isfinite(p.grad).all()for p in learner.parameters())
  learner.eval()
  with torch.no_grad():
   got=learner(x,rel)
   assert torch.all(got['joint']<=got['single'][:,None])
   torch.testing.assert_close(got['joint'],got['joint'].transpose(1,2))
   order=torch.randperm(CUT)
   subset=torch.as_tensor([19,3,7,19])
   ex=learner(x[subset][:,order],rel[subset][:,order][:,:,order])
   torch.testing.assert_close(ex['single'],got['single'][subset][:,order],atol=1.e-6,rtol=2.e-5)
   torch.testing.assert_close(ex['joint'],got['joint'][subset][:,order][:,:,order],atol=1.e-6,rtol=2.e-5)
 log('all variants: empirical AP identity, posterior constraints and candidate equivariance passed')
if __name__=='__main__':test()
