"""Chemical ranking with a learned nuisance label process.

Every candidate receives four independent logits from a shared ligand tower.
z = Pr(strict active | x, receptor, measured). For a broad-only outcome b,
the gradient of minus log[p(b|1)z + p(b|0)(1-z)] with respect to logit(z)
is z - sigmoid(logit(z) + log[p(b|1)/p(b|0)]). The nuisance process is
estimated on matched historical measurements only. It is approximate since
the broad and strict historical measurement processes may be dependent.
"""
import math,numpy as np,torch
from torch import nn
import torch.nn.functional as F
ARMS=('measured','binary','reassigned','channel')
HEADS=('union','capture','strict','direct')
STATES=('broad_report','report','strict','direct','mixture')
class Layer(nn.Module):
 def __init__(self,n,drop):
  super().__init__()
  self.up=nn.Linear(n,2*n);self.down=nn.Linear(n,n)
  self.drop=nn.Dropout(drop);self.inorm=nn.LayerNorm(n)
 def forward(self,x):
  a,b=self.up(self.inorm(x)).chunk(2,-1)
  return x+self.drop(self.down(a*F.silu(b)))
class Tower(nn.Module):
 def __init__(self,n,hidden=1024,layers=3,drop=.19):
  super().__init__()
  self.n=n;self.dense=nn.Linear(10240,hidden,bias=False)
  self.first=nn.Sequential(nn.LayerNorm(hidden),nn.SiLU(),nn.Dropout(drop))
  self.body=nn.Sequential(*[Layer(hidden,drop)for _ in range(layers)])
  self.read=nn.Sequential(nn.LayerNorm(hidden),nn.Dropout(.12),nn.Linear(hidden,4*n))
  bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).astype('f')
  self.register_buffer('lookup',torch.from_numpy(bits),persistent=False)
 def forward(self,packed):
  # Interaction counts vary greatly over Morgan, feature, path, atom-pair
  # and torsion descriptors. Every nonempty view contributes unit norm.
  n=len(packed);x=self.lookup[packed.long()].view(n,5,2048)
  a=x.sum(2,keepdim=True).clamp_min(1.).rsqrt()
  if self.training:
   a=F.dropout(a,.048,True)
   x=F.dropout(x,.075,True)
  x=self.first(self.dense((x*a).view(n,10240)))
  return self.read(self.body(x)).view(n,4,self.n).float()
def channel_nll(logit,lr):
 # Drop the constant -log(max(p0,p1)) for optimization and diagnostics.
 return F.softplus(logit,threshold=32.)-F.softplus(logit+lr,threshold=32.)+lr.clamp_min(0.)
def map_data(m,arm):
 assert arm in ARMS
 c=m['observed'];b=m['broad'];t=m['target'].astype('i4');g=m['group'];n=len(m['alias'])
 assert g.max()+1==n and len(c)==m['offset'][-1]
 sign=(c==1)|(c==2);primary=c>0;active=c==2
 # The broad-only W pairs enter the learned and direct transfer variants.
 # B-only contributes via the calibrated nuisance term if available.
 use=(c==0)&(b>=1)&(b<=5)
 odds=m['control'if arm=='reassigned'else'odds'][t,b]
 if arm=='measured':odds=np.zeros_like(odds)
 if arm=='binary':odds=np.choose(b,[0.,0.,-15.,-15.,15.,15.,0.,0.])
 def mass(mask,power=1.):
  size=np.bincount(g[mask],minlength=n)
  w=mask/np.maximum(size[g],1.)**power
  return w*(n/max(w.sum(),1.e-8))
 roles=np.stack([primary,active,mass(np.ones(len(c),bool)),mass(primary),mass(active),
    mass(sign,.64),mass(use,.64),odds],axis=1).astype('f')
 assert np.isfinite(roles).all()
 assert not roles[~sign,5].any()and not roles[primary,6].any()
 return roles
class Batch:
 def __init__(self,pack,m,arm,device):
  self.device=device
  self.fp=torch.as_tensor(pack,device=device,dtype=torch.uint8)
  self.roles=torch.as_tensor(map_data(m,arm),device=device)
  self.t=torch.as_tensor(m['target'].astype('i8'),device=device)
  self.offset=m['offset'].astype('i8')
  assert len(pack)+1==len(self.offset)and self.offset[0]==0 and np.all(np.diff(self.offset)>0)
 def gather(self,index):
  # CSR to rectangular training addresses, on CPU to avoid data-dependent
  # device synchronization. No oversampling of an alias with many rows.
  a=self.offset[index];count=self.offset[index+1]-a
  row=np.repeat(np.arange(len(index)),count)
  cols=np.arange(len(row))+np.repeat(a-np.r_[0,np.cumsum(count)[:-1]],count)
  ix=torch.as_tensor(np.concatenate((index,row,cols)),device=self.device)
  pick,qr,j=ix.split([len(index),len(row),len(row)])
  return self.fp[pick],qr,self.t[j],self.roles[j]
def objective(out,i,t,roles):
 u,c,s,d=out.unbind(1)
 report=u+F.logsigmoid(c)
 active=report+F.logsigmoid(s)
 measured,y,union_w,meas_w,act_w,sign_w,more_w,lr=roles.unbind(1)
 def ce(x,weight):return -(F.log_softmax(x,1)[i,t]*weight).sum()
 def bce(logit,truth,weight):return (F.binary_cross_entropy_with_logits(logit[i,t],truth,reduction='none')*weight).sum()
 terms=torch.stack([ce(u,union_w),ce(report,meas_w),ce(active,act_w),ce(d,act_w),
     bce(c,measured,union_w),bce(s,y,sign_w),(channel_nll(s[i,t],lr)*more_w).sum()])/len(out)
 loss=(.44*terms[0]+.62*terms[1]+.74*terms[2]+.48*terms[3]+.62*terms[4]+1.43*terms[5]+.87*terms[6])
 return loss,terms
def diagnostics(out):
 u,c,s,d=out.unbind(1)
 report=u+F.logsigmoid(c);active=report+F.logsigmoid(s)
 return torch.stack((u,report,active,d,.54*active+.46*d),dim=1)
def learning(step,total,peak):
 warm=max(1,int(.055*total))
 if step<warm:return peak*(.08+.92*(step+1)/warm)
 return peak*(.087+.913*.5*(1.+math.cos(math.pi*(step+1-warm)/max(1,total-warm))))
def fixture(n=264,seed=3801):
 rng=np.random.default_rng(seed)
 x=rng.integers(0,256,size=(n,5,256),dtype='u1')
 g=np.repeat(np.arange(n),rng.integers(1,6,size=n));b=rng.integers(0,8,size=len(g))
 c=rng.integers(0,4,size=len(g));b[(b==0)&(c==0)]=2
 t=rng.integers(0,2117,size=len(g))
 m=dict(target=t,observed=c,broad=b,alias=np.arange(n),group=g,
    offset=np.r_[0,np.cumsum(np.bincount(g))],
    odds=rng.normal(0.,1.,size=(2117,8)),control=rng.normal(0.,1.,size=(2117,8)))
 return x,m
def check():
 torch.set_num_threads(1)
 torch.manual_seed(89034);x,m=fixture(70);a=Tower(2117,64,1)
 # Exact derivatives of the nuisance-channel likelihood.
 u=torch.linspace(-18,18,99,dtype=torch.float64,requires_grad=True);r=torch.cos(u.detach())*4.5
 grad,=torch.autograd.grad(channel_nll(u,r).sum(),u)
 torch.testing.assert_close(grad,torch.sigmoid(u)-torch.sigmoid(u+r),atol=1.e-12,rtol=0.)
 p=torch.sigmoid(u);value=-torch.log(p*torch.exp(r.clamp_max(0.))+(1.-p)*torch.exp((-r).clamp_max(0.)))
 torch.testing.assert_close(channel_nll(u,r),value,atol=1.e-12,rtol=0.)
 ranks=np.random.default_rng(725).permutation(len(x))
 for mode in ARMS:
  data=Batch(x,m,mode,'cpu');a.zero_grad()
  raw,row,target,roles=data.gather(ranks)
  assert np.array_equal(raw.numpy(),x[ranks])
  assert np.array_equal(ranks[row.numpy()],m['group'][np.argsort(np.argsort(ranks)[m['group']],kind='stable')])
  out=a(raw);loss,terms=objective(out,row,target,roles)
  loss.backward();assert np.isfinite(float(loss.detach()))and all(torch.isfinite(p.grad).all()for p in a.parameters())
  print(mode,'loss',round(float(loss.detach()),5),'transfer',round(float(terms[-1].detach()),5))
 a.eval()
 with torch.no_grad():
  torch.testing.assert_close(a(raw[[1]])[0],a(raw[:16])[1],rtol=1.e-5,atol=2.e-6)
if __name__=='__main__':check()
