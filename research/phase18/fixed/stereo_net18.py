"""Historical graph attention with exact-path matched geometry controls.

The atom encoder sees no arbitrary atom ordinal. The relation tables provide
degree, graph separation and direct-bond descriptors, then optional ETKDG
distance and flexibility for that same pair. Every arm has identical atom
features, layer stack, molecular readouts, task weights and mini-batches.
"""
import math,numpy as np,torch
from torch import nn
import torch.nn.functional as F
import motif_model18 as target
SEED=327093
EPOCHS=18
SAVE=(10,14,18)
WIDTH=128
LAYERS=5
HEADS=4
READOUT=4
FEATURES=10
BUCKETS=(16,24,32,40,48,56,68)
SIZES=(512,512,384,320,256,192,128)
TASKS=target.HEADS
class Frame:
 def __init__(self,z,arm,device):
  self.n=z['atoms'].astype('i4')
  self.device=device
  self.nodes=torch.as_tensor(z['node'],device=device)
  self.bond=torch.as_tensor(z['bond'],device=device)
  if arm=='graph':self.geometry=None
  else:self.geometry=torch.as_tensor(z[{'geometry':'distance','permuted':'permuted'}[arm]],device=device)
  self.alias=z['aliases'].astype('i4')
  self.history=z['order'].astype('i4')
  assert self.nodes.dtype==self.bond.dtype==torch.uint8
  assert self.nodes.shape==(len(self.n),68,FEATURES)
  self.expand={}
  for n in BUCKETS:
   i,j=np.tril_indices(n,-1)
   a=np.full((n,n),-1,'i8');a[i,j]=np.arange(len(i));a[j,i]=np.arange(len(i))
   self.expand[n]=(torch.as_tensor(a.clip(min=0).ravel(),device=device),
       torch.eye(n,dtype=torch.bool,device=device))
 def rows(self,ids,size):
  ix=torch.as_tensor(ids,device=self.device,dtype=torch.long)
  raw=self.nodes[:,:size].index_select(0,ix).long()
  index,diagonal=self.expand[size]
  n=size*(size-1)//2
  def dense(x):
   m=x[:,:n].index_select(0,ix)
   return m.index_select(1,index).view(len(ids),size,size).long()
  bond=dense(self.bond).masked_fill(diagonal,1)
  distance=None if self.geometry is None else dense(self.geometry).masked_fill(diagonal,0)
  return raw,bond,distance
 def schedule(self,epoch):
  rng=np.random.default_rng(SEED+epoch*2477)
  loc=self.alias[:-1]+rng.integers(np.diff(self.alias))
  rows=self.history[loc].astype('i4')
  bucket=np.searchsorted(BUCKETS,self.n[rows])
  parts=[]
  for b,(size,width)in enumerate(zip(BUCKETS,SIZES,strict=True)):
   order=rng.permutation(np.flatnonzero(bucket==b)).astype('i4')
   for i in range(0,len(order),width):
    ligand=order[i:i+width]
    parts.append((ligand,rows[ligand],size))
  rng.shuffle(parts)
  seq=np.concatenate([p[0]for p in parts])
  assert np.array_equal(np.sort(seq),np.arange(len(rows)))
  return parts
class Exchange(nn.Module):
 def __init__(self):
  super().__init__()
  self.normal=nn.LayerNorm(WIDTH)
  self.lenses=nn.Linear(WIDTH,3*WIDTH,bias=False)
  self.mix=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.Dropout(.09))
  self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.SiLU(),
    nn.Dropout(.1),nn.Linear(2*WIDTH,WIDTH),nn.Dropout(.08))
 def forward(self,x,bias,ignore):
  n,k,_=x.shape
  cols=self.lenses(self.normal(x)).reshape(n,k,3,HEADS,WIDTH//HEADS)
  q,key,v=cols.permute(2,0,3,1,4).unbind(0)
  z=(q@key.transpose(2,3))*(WIDTH//HEADS)**-.5+bias.to(q.dtype)
  att=z.masked_fill(ignore,-1.e4).softmax(-1)
  local=(att@v).transpose(1,2).reshape(n,k,WIDTH)
  x=x+.72*self.mix(local)
  return x+.6*self.ff(x)
class Field(nn.Module):
 def __init__(self,biases):
  super().__init__();torch.manual_seed(SEED)
  self.k=biases.shape[1];count=HEADS*LAYERS
  self.nodes=nn.EmbeddingBag(256*FEATURES,WIDTH,mode='sum')
  self.register_buffer('shift',torch.arange(FEATURES)*256,persistent=False)
  self.path=nn.Embedding(256,count,padding_idx=0)
  self.range=nn.Embedding(51,count,padding_idx=0)
  self.flex=nn.Embedding(6,count,padding_idx=0)
  self.blocks=nn.ModuleList(Exchange()for _ in range(LAYERS))
  self.input=nn.LayerNorm(WIDTH);self.norm=nn.LayerNorm(WIDTH)
  self.attend=nn.Linear(WIDTH,READOUT)
  self.trunk=nn.Sequential(nn.Linear(WIDTH*(READOUT+2),256),nn.LayerNorm(256),nn.SiLU(),
          nn.Dropout(.13),target.Refinement(256),nn.LayerNorm(256),nn.Dropout(.12))
  self.readout=nn.Linear(256,biases.size)
  with torch.no_grad():
   nn.init.normal_(self.nodes.weight,std=.19)
   nn.init.normal_(self.path.weight,std=.12)
   nn.init.normal_(self.range.weight,std=.08)
   nn.init.normal_(self.flex.weight,std=.07)
   # A subset of heads starts local, with others free to integrate
   # non-contiguous motifs irrespective of bond distance. Every arm sees
   # exactly this initialization, including the geometric control.
   path=self.path.weight.reshape(256,LAYERS,HEADS)
   path[1,:,0]+=1.4;path[68:,:,0]+=3.6;path[2,:,0]+=1.3
   path[1,:,1]+=.6;path[68:,:,1]+=1.8;path[2:4,:,1]+=.85
   path[2:6,:,2]+=.7;path[68:,:,2]+=.6
   self.path.weight[0].zero_();self.range.weight[0].zero_();self.flex.weight[0].zero_()
   self.readout.bias.copy_(torch.from_numpy(biases).reshape(-1))
 def encode(self,atoms,bond,distance):
  n,k,_=atoms.shape
  real=atoms[:,:,0]>0
  x=self.input(self.nodes((atoms+self.shift).view(n*k,FEATURES)).view(n,k,WIDTH))
  bias=self.path(bond)
  if distance is not None:
   valid=distance>0
   mean=torch.where(valid,(distance-1)%50+1,0)
   flex=torch.where(valid,(distance-1)//50+1,0)
   bias=bias+self.range(mean)+self.flex(flex)
  layers=bias.view(n,k,k,LAYERS,HEADS).permute(3,0,4,1,2)
  mask=~real[:,None,None,:]
  for block,layer in zip(self.blocks,layers.unbind(0),strict=True):
   x=block(x,layer,mask)
  x=self.norm(x)
  weight=self.attend(x).masked_fill(~real[:,:,None],-1.e4).softmax(1)
  mean=(x*real[:,:,None]).sum(1)/real.sum(1,keepdims=True)
  maximum=x.masked_fill(~real[:,:,None],-1.e4).amax(1)
  heads=(weight.transpose(1,2)@x).flatten(1)
  return self.trunk(torch.cat((mean,maximum,heads),dim=1))
 def forward(self,atoms,bond,distance):
  x=self.encode(atoms,bond,distance)
  return self.readout(x).reshape(len(x),len(TASKS),self.k).float()
def optimizer(net):
 return torch.optim.AdamW(net.parameters(),lr=.00165,betas=(.9,.985),weight_decay=.032,
                          fused=next(net.parameters()).is_cuda)
def step(net,bank,labels,part,opt,progress,amp):
 ids,rows,size=part
 opt.zero_grad(set_to_none=True)
 mult=min(.09+progress/.066,.055+.945*(1.+math.cos(math.pi*progress))*.5)
 for group in opt.param_groups:group['lr']=.00165*mult
 z=bank.rows(rows,size);truth=labels.rows(ids)
 with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):x=net(*z)
 loss,summary=target.objective(x,truth,True)
 loss.backward()
 gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3.5)
 opt.step()
 return torch.cat([loss.detach().view(1),summary,gn.detach().view(1)])
def check_node_order(net,frame,ids,size):
 net.eval()
 raw,table,geom=frame.rows(ids,size)
 rng=np.random.default_rng(361)
 perm=torch.as_tensor(rng.permutation(size),device=frame.device)
 with torch.no_grad():
  score=net(raw,table,geom)
  fixed=net(raw[:,perm],table[:,perm][:,:,perm],None if geom is None else geom[:,perm][:,:,perm])
  signal=(score-fixed).abs().max()
  assert torch.isfinite(signal)and signal<.0001,signal
  return float(signal)
def synthetic(n,k,device):
 rng=np.random.default_rng(44733)
 width=32
 sizes=rng.integers(14,width+1,n,dtype='i4')
 nodes=rng.integers(1,34,(n,68,FEATURES),dtype='u1');nodes[np.arange(68)[None,:]>=sizes[:,None]]=0
 raw=dict(node=nodes,bond=rng.integers(1,132,(n,2278),dtype='u1'),distance=rng.integers(1,251,(n,2278),dtype='u1'),
          permuted=rng.integers(1,251,(n,2278),dtype='u1'),atoms=sizes,aliases=np.arange(n+1),order=np.arange(n))
 lengths=rng.integers(1,6,n,dtype='i4')
 ptr=np.r_[0,lengths.cumsum()].astype('i4')
 y=rng.uniform(0,1,(ptr[-1],8)).astype('f');y[:,2]=y[:,2]>.65
 data=dict(ptr=ptr,index=rng.integers(0,k,len(y),dtype='i4'),value=y,peer_ptr=ptr,peer_index=rng.integers(0,k,len(y),dtype='i4'),
    peer_weight=y[:,3].copy(),receptor=np.arange(k))
 return raw,target.Labels(data,device),target.biases(data)
def smoke(cuda=False):
 import time
 device=torch.device('cuda'if cuda else'cpu')
 n,k=(750,2117)if cuda else(12,31)
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 raw,labels,prior=synthetic(n,k,device)
 for mode in ('graph','geometry','permuted'):
  model=Field(prior).to(device);table=Frame(raw,mode,device)
  opt=optimizer(model);candidates=table.schedule(0)
  part=max(candidates,key=lambda z:len(z[0]))
  print(mode,len(part[0]),part[2])
  for reps in ([1,7]if cuda else[1]):
   t=time.time()
   for j in range(reps):
    trace=step(model,table,labels,part,opt,.13,cuda)
   assert torch.isfinite(trace).all()
   print(reps,round(time.time()-t,2),trace.tolist(),torch.cuda.max_memory_allocated()/1.e9 if cuda else 0.)
  sel=part[1][:6]
  delta=check_node_order(model,table,sel,part[2])
  with torch.inference_mode():
   a=model(*table.rows(sel[:1],part[2]));b=model(*table.rows(sel,part[2]))
   assert (a-b[:1]).abs().max()<.0001
   print('permutation delta',delta,'batch delta',float((a-b[:1]).abs().max()))
  del model,opt,table
if __name__=='__main__':smoke(False)
