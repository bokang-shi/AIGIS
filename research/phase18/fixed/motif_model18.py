"""Direct four-channel molecular target classifier on historical aliases.

Models estimate report propensity and propensity for an observed active.
Sign, numerical magnitude and panel selectivity have separate heads. The
other-ligand panel distribution is a training target, never an input.
"""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import math
TOKENS=('environment','function','torsion','pair')
CONFIGS=('folded','unfolded','context')
FOLDS=2048
HEADS=('measured','active','signed','grade','relative','peer')
W=80
WIDTH=320
BATCH=3072
SEED=274119
EPOCHS=20
SAVES=(12,16,20)
# All systems see the same ligand permutations and initialization of the
# dense paths. Channel ablation changes only the embedding hash addresses.
def pack_indices(ptr,ids,device):
 start=ptr[ids]
 length=np.subtract(ptr[ids+1],start,dtype='i4')
 prefix=np.empty(len(ids)+1,'i4');prefix[0]=0
 np.cumsum(length,out=prefix[1:])
 total=int(prefix[-1])
 address=torch.as_tensor(np.stack([start-prefix[:-1],length,prefix[:-1]]),device=device)
 move,size,offset=address.unbind(0)
 ix=torch.repeat_interleave(move,size,output_size=total)+torch.arange(total,dtype=move.dtype,device=device)
 return ix,offset,size
class SparseBags:
 def __init__(self,csr,device,fold=None):
  self.device=device
  self.ptr=np.ascontiguousarray(csr['ptr'],dtype='i4').copy()
  # An independent writable copy is needed when CPU storage is a read-only
  # memory map. Torch does no implicit mutation of the coefficient store.
  self.index=torch.tensor(np.asarray(csr['index']),dtype=torch.int32,device=device)
  self.weight=torch.tensor(np.asarray(csr['weight']),dtype=torch.float16,device=device)
  if fold is not None:
   lookup=torch.as_tensor(fold,device=device)
   for i in range(0,len(self.index),2000000):
    sl=slice(i,i+2000000)
    self.index[sl]=lookup.index_select(0,self.index[sl])
 def rows(self,ids):
  ix,offset,_=pack_indices(self.ptr,ids,self.device)
  return self.index.index_select(0,ix),offset,self.weight.index_select(0,ix).float()
class Labels:
 def __init__(self,data,device):
  self.ptr=data['ptr'];self.peer=data['peer_ptr']
  self.y=torch.from_numpy(data['value']).to(device)
  self.c=torch.from_numpy(data['index']).to(device)
  self.u=torch.from_numpy(data['peer_index']).to(device)
  self.v=torch.from_numpy(data['peer_weight']).to(device)
  self.device=device
 def addresses(self,ptr,ids):
  ix,_,size=pack_indices(ptr,ids,self.device)
  rows=torch.repeat_interleave(torch.arange(len(ids),device=self.device),size,output_size=len(ix))
  return ix,rows
 def rows(self,ids):
  a,j=self.addresses(self.ptr,ids)
  b,i=self.addresses(self.peer,ids)
  return (j,self.c.index_select(0,a),self.y.index_select(0,a)),(i,self.u.index_select(0,b),self.v.index_select(0,b))
def biases(archive):
 n=len(archive['receptor'])
 sizes=np.bincount(archive['index'],minlength=n)
 mass=np.bincount(archive['index'],weights=archive['value'][:,1],minlength=n)
 pos=np.bincount(archive['index'],weights=archive['value'][:,2],minlength=n)
 both=np.bincount(archive['index'],weights=(archive['value'][:,3]>0).astype('f'),minlength=n)
 peer=np.bincount(archive['peer_index'],weights=archive['peer_weight'],minlength=n)
 logweight=lambda x:np.log((x+1.)/(x.mean()+1.))
 sign=np.log((pos+5.)/(both-pos+5.))
 assert (pos<=both).all()
 r=np.stack([logweight(sizes),logweight(mass),sign,.2*sign,np.zeros(n),logweight(peer)])
 return (.55*r).astype('f')
class Refinement(nn.Module):
 def __init__(self,width):
  super().__init__()
  self.step=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.SiLU(),nn.Dropout(.14),nn.Linear(2*width,width),nn.Dropout(.1))
 def forward(self,x):return x+.7*self.step(x)
class Predictor(nn.Module):
 def __init__(self,sizes,prior,seed=SEED,cpu_sparse=False):
  super().__init__()
  self.bags=nn.ModuleList()
  for j,n in enumerate(sizes):
   torch.manual_seed(seed+101+j)
   bank=nn.EmbeddingBag(n,W,mode='sum',sparse=cpu_sparse)
   nn.init.normal_(bank.weight,0.,.045)
   self.bags.append(bank)
  self.mode='context'
  torch.manual_seed(seed)
  self.norm=nn.ModuleList([nn.LayerNorm(W)for _ in sizes])
  self.gate=nn.Sequential(nn.Linear(W,40),nn.SiLU(),nn.Linear(40,1))
  self.trunk=nn.Sequential(nn.Linear((len(sizes)+2)*W,WIDTH),nn.LayerNorm(WIDTH),nn.SiLU(),
    nn.Dropout(.15),Refinement(WIDTH),Refinement(WIDTH),nn.LayerNorm(WIDTH),nn.Dropout(.12))
  self.output=nn.Linear(WIDTH,prior.size)
  self.k=prior.shape[1]
  with torch.no_grad():self.output.bias.copy_(torch.from_numpy(prior).flatten())
 def forward(self,bags):
  x=[]
  for nf,bank,(ids,offset,mass)in zip(self.norm,self.bags,bags,strict=True):
   mass=F.dropout(mass,p=.05,training=self.training)
   x.append(nf(bank(ids,offset,per_sample_weights=mass)))
  z=torch.stack(x,1)
  # Commonality and deviations across molecular channels, query by query.
  weight=self.gate(z).softmax(1)
  centroid=(z*weight).sum(1)
  variance=((z-centroid[:,None]).square()*weight).sum(1)
  mixed=torch.cat([z.flatten(1),centroid,variance],1)
  x=self.trunk(mixed)
  return self.output(x).reshape(len(x),len(HEADS),self.k).float()
def objective(x,actual,context):
 (r,c,y),(i,t,v)=actual
 # Unknown targets enter only the normalizers of reporting distributions.
 # They have zero loss weight under sign, magnitude and relative heads.
 observed,positive,signed,sign_mass,graded,grade_mass,relative,relative_mass=y.unbind(1)
 seen,active,sign,mag,rel,peer=x.unbind(1)
 a=-(observed*seen.log_softmax(1)[r,c]).sum()
 b=-(positive*active.log_softmax(1)[r,c]).sum()
 d=(sign_mass*F.binary_cross_entropy_with_logits(sign[r,c],signed,reduction='none')).sum()
 e=(grade_mass*(mag[r,c].tanh()-graded).square()).sum()
 f=(relative_mass*(rel[r,c].tanh()-relative).square()).sum()
 g=-(v*peer.log_softmax(1)[i,t]).sum()
 items=torch.stack([a,b,d,e,f,g])/len(x)
 # Auxiliary labels occur for fewer molecules, hence per-query weighting.
 total=.78*items[0]+1.22*items[1]+.8*items[2]+.42*items[3]+1.25*items[4]
 if context:total=total+.92*items[5]
 return total,items.detach()
def optimizer(model,cpu_sparse):
 if cpu_sparse:
  b=list(model.bags.parameters());key={id(p)for p in b}
  dense=[p for p in model.parameters()if id(p)not in key]
  opt=[torch.optim.AdamW(dense,lr=.0018,weight_decay=.035,betas=(.9,.985)),torch.optim.SparseAdam(b,lr=.004,betas=(.9,.985))]
 else:
  b=list(model.bags.parameters());key={id(p)for p in b}
  dense=[p for p in model.parameters()if id(p)not in key]
  opt=[torch.optim.AdamW([dict(params=dense,lr=.0018,weight_decay=.035),dict(params=b,lr=.0032,weight_decay=.012)],
                         lr=.0018,betas=(.9,.985),fused=next(model.parameters()).is_cuda)]
 for p in opt:
  for group in p.param_groups:group['rate']=group['lr']
 return opt
def step(model,bags,labels,ids,optim,context,progress,amp):
 for op in optim:
  op.zero_grad(set_to_none=True)
  mult=min(.12+progress/.055,.10+.9*(1.+math.cos(math.pi*progress))*.5)
  for group in op.param_groups:group['lr']=group['rate']*mult
 data=[bank.rows(ids)for bank in bags]
 actual=labels.rows(ids)
 with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):x=model(data)
 loss,summary=objective(x,actual,context)
 loss.backward()
 for op in optim:op.step()
 return torch.cat((loss.detach().reshape(1),summary))
def fixture():
 # Deliberately include repeated molecules, zero-length channels and a
 # ligand with no report and no peer. All data here are synthetic.
 import io
 rng=np.random.default_rng(228319);dev=torch.device('cpu')
 n=31;k=27
 lengths=rng.integers(0,7,n,dtype='i4');lengths[[1,9]]=0
 ptr=np.r_[0,lengths.cumsum()].astype('i4')
 y=rng.uniform(0,1,(ptr[-1],8)).astype('f')
 y[:,2]=(y[:,2]>.6);y[:,4]=2*y[:,4]-1;y[:,6]=y[:,6]-.5
 data=dict(ptr=ptr,index=rng.integers(0,k,len(y),dtype='i4'),value=y,peer_ptr=ptr,peer_index=rng.integers(0,k,len(y),dtype='i4'),
     peer_weight=y[:,3].copy(),receptor=np.arange(k))
 target=Labels(data,dev);csr=dict(ptr=ptr,index=data['index'],weight=y[:,0].copy())
 ids=np.asarray([8,1,4,4,1,9,5,21,22],dtype='i4')
 fold=rng.integers(0,9,k,dtype='i4')
 for folded in (True,False):
  x=SparseBags(csr,dev,fold if folded else None)
  bags=[x]*4
  keys,off,weights=x.rows(ids)
  for j,q in enumerate(ids):
   i=off[j];t=off[j+1]if j+1<len(ids)else len(keys)
   section=slice(ptr[q],ptr[q+1]);original=csr['index'][section]
   np.testing.assert_array_equal(keys[i:t],fold[original]if folded else original)
   np.testing.assert_array_equal(weights[i:t],csr['weight'][section].astype('f2').astype('f'))
  for sparse in (True,False):
   net=Predictor([9 if folded else k]*4,biases(data),cpu_sparse=sparse)
   opts=optimizer(net,sparse)
   for j in range(3):
    loss=step(net,bags,target,ids,opts,j>0,.1*j,False)
    assert torch.isfinite(loss).all()
   net.eval()
   with torch.no_grad():
    predict=lambda q:net([bag.rows(q)for bag in bags])
    full=predict(ids)
    np.testing.assert_allclose(predict(ids[::-1].copy()).flip(0),full,atol=2.e-6)
    np.testing.assert_allclose(predict(ids[:1]),full[:1],atol=2.e-6)
    buf=io.BytesIO()
    torch.save(dict(net=net.state_dict(),opt=[v.state_dict()for v in opts],rng=torch.get_rng_state()),buf)
    buf.seek(0);snapshot=torch.load(buf,map_location='cpu',weights_only=True)
    net.load_state_dict(snapshot['net'])
    for op,state in zip(opts,snapshot['opt'],strict=True):op.load_state_dict(state)
    np.testing.assert_array_equal(predict(ids),full)
 print('passed dense and sparse bag training, teacher on/off, folded and unfolded, empty channels, repeat, singleton and checkpoint')
if __name__=='__main__':fixture()
