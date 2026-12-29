"""Document-peer contrastive training on historical molecular aliases.

The two molecules designated as positives are different identities from the
same publication, receptor, activity direction and endpoint. An exchange
keeps the exact same four structures and every matched attribute except for
shared document. The project label and all outcomes disappear at inference.
"""
import motif_model18 as m
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np,math
SIZE=192
BATCH=512
EPOCHS=16
SEED=407911
SAVE=(8,16)
TEMPERATURE=.082
def encoder(sizes,cpu=False):
 # Reuse only the raw embedding and readout structure. There is no
 # interaction classifier, historical supervised checkpoint or target ID.
 return m.Predictor(sizes,np.zeros((6,SIZE//6),'f'),seed=SEED,cpu_sparse=cpu)
def represent(net,bags,rows):
 features=[x.rows(rows)for x in bags]
 latent=net(features).flatten(1)
 assert latent.shape[1]==SIZE
 return F.normalize(latent,dim=1)
def objective(z,docs,swapped):
 # Flatten alternating papers in each block. The designated partner is the
 # diagonal for the observed assignment and the opposite paper under null.
 n=len(z);x=z.reshape(n//2,2,-1)
 left,right=x[:,0],x[:,1]
 h=len(left);ar=torch.arange(h,device=z.device);candidate=ar^1
 target=candidate if swapped else ar;negative=ar if swapped else candidate
 own=docs.reshape(h)
 sim=left@right.T
 # Exclude other samples from either of the training block's papers in
 # both directions. This also masks every duplicated alias in the batch.
 same=own[:,None]==own[None,:]
 invalid=same|same[candidate,:]|same[:,candidate]|same[candidate,:][:,candidate]
 invalid[ar,target]=False;invalid[ar,negative]=False
 logits=(sim/TEMPERATURE).masked_fill(invalid,-1.e4)
 recall=.5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
 pos=sim[ar,target];neg=sim[ar,negative]
 # Explicitly favour the assigned plus peer over the alternate ligand with
 # the same receptor, endpoint and sign. Both orientations see equal weight.
 hard=.5*(F.softplus((neg-pos+.035)/.125).mean()+F.softplus((sim.T[ar,negative]-sim.T[ar,target]+.035)/.125).mean())
 # A constant embedding must not minimize the reassigned control. Match
 # the same anti-collapse terms across treatments. They are training losses,
 # never batch-dependent transforms of held-out or inference structures.
 central=z.mean(0).square().sum()
 spread=torch.relu(.040-z.std(dim=0,unbiased=False)).mean()
 loss=recall+.18*hard+.42*central+6.*spread
 trace=torch.stack((loss,recall,hard,pos.mean(),neg.mean(),(pos>neg).float().mean(),(logits.argmax(1)==target).float().mean(),central,spread))
 return loss,trace.detach()
def step(net,bags,ids,docs,opt,progress,swapped,amp):
 for op in opt:
  op.zero_grad(set_to_none=True)
  mult=min(.1+progress/.06,.08+.92*(1.+math.cos(math.pi*progress))*.5)
  for group in op.param_groups:group['lr']=group['rate']*mult
 device=next(net.parameters()).device
 code=torch.as_tensor(docs,dtype=torch.int64,device=device)
 with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):v=represent(net,bags,ids.ravel())
 loss,trace=objective(v,code,swapped)
 loss.backward()
 for op in opt:op.step()
 return trace
def fixture():
 g=np.random.default_rng(1068)
 docs=torch.arange(24).reshape(12,2)
 # Exact copies here are synthetic unit tests, never training pairs.
 x=F.normalize(torch.randn(24,64),dim=1);z=torch.stack([x,x],dim=1).reshape(-1,64)
 a,v=objective(z,docs,False)
 b,w=objective(z,docs,True)
 assert a<b and v[5]==1. and w[5]==0.
 reverse=z.reshape(-1,2,2,64).clone()
 reverse[:,:,[1]]=reverse.flip(1)[:,:,[1]]
 c,u=objective(reverse.reshape(-1,64),docs,True)
 torch.testing.assert_close(a,c)
 assert torch.allclose(v,u,rtol=.00001,atol=.00001)
 dev=torch.device('cpu')
 n=64;ptr=np.arange(n+1,dtype='i4')*6
 x=dict(ptr=ptr,index=g.integers(0,200,len(ptr)*6-6,dtype='i4'),weight=np.full(6*n,6.**-.5,'f2'))
 banks=[m.SparseBags(x,dev)for _ in range(4)];ids=np.arange(48).reshape(-1,2,2)
 for sparse in (False,True):
  net=encoder([200]*4,sparse)
  opts=m.optimizer(net,sparse);net.train()
  for swap in (False,True):
   v=step(net,banks,ids,docs,opts,.2,swap,False)
   assert torch.isfinite(v).all()
  with torch.no_grad():
   net.eval();a=represent(net,banks,ids.ravel());b=represent(net,banks,ids.ravel()[:1])
   torch.testing.assert_close(b,a[:1],atol=2.e-6,rtol=1.e-5)
 print('verified paired exchange identity, hard contrasts, sparse and dense optimization, singleton coherence')
if __name__=='__main__':fixture()
