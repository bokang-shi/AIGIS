"""One-query compatible computation, with sparse host and scheduled CUDA paths."""
from surfaces import *
BATCH_LOCAL=128
ARMS_LOCAL=METHODS_LOCAL+('nuisance_fixed',)
def signed_map(model):
 l=vstack((model.l,negative(model)),format='csr')
 return l,model.w
def scaled_results(a,b,n):
 dual,nul=np.split(a,2,axis=0)
 out=scaler(b,dual,n)
 out['linear_null']=np.ascontiguousarray((nul/np.sqrt(n[:,None].astype('f'))).T)
 return out
def cpu(model,l,w,batch):
 q=np.ascontiguousarray(batch.T,'f')
 dot=np.empty((len(model.x),len(batch)),'f')
 for i in range(0,len(dot),8192):dot[i:i+8192]=model.x[i:i+8192].astype('f')@q
 dot*=np.float32(1/LATTICE**2)
 u=l@dot
 dot.clip(0,1,out=dot);dot*=dot;dot*=dot
 return scaled_results(u,w@dot,model.count)
class GPU:
 def __init__(self,model,l,w):
  import torch
  self.t=torch;torch.set_num_threads(2)
  check(torch.cuda.is_available(),'CUDA unavailable')
  prop=torch.cuda.get_device_properties(0)
  torch.cuda.set_per_process_memory_fraction(min(1.,1.92*2**30/prop.total_memory))
  torch.backends.cuda.matmul.allow_tf32=False
  torch.set_float32_matmul_precision('highest')
  self.x=torch.tensor(model.x,dtype=torch.float32,device='cuda')
  self.count=model.count
  def sparse(z):
   p,i,v=(torch.as_tensor(x,device='cuda')for x in (z.indptr,z.indices,z.data))
   return torch.sparse_csr_tensor(p,i,v,z.shape,device='cuda',dtype=torch.float32)
  self.l=sparse(l);self.w=sparse(w)
  log('device',prop.name,'batch',BATCH_LOCAL,'memory',self.peak())
 def __call__(self,a):
  t=self.t
  check(len(a)<=BATCH_LOCAL)
  indices=np.zeros(BATCH_LOCAL,'i4');indices[:len(a)]=np.arange(len(a))
  x=t.tensor(a[indices],dtype=t.float32,device='cuda')
  z=self.x@x.T
  z.mul_(float(np.float32(1/LATTICE**2)))
  c=t.sparse.mm(self.l,z)
  z.clamp_(0.,1.);z.square_();z.square_()
  b=t.sparse.mm(self.w,z)
  return scaled_results(c[:,:len(a)].contiguous().cpu().numpy(),b[:,:len(a)].contiguous().cpu().numpy(),self.count)
 def peak(self):
  return int(self.t.cuda.max_memory_reserved()/2**20)
class Model:
 def __init__(self,c,device='cpu'):
  self.date=c.date;self.risk=c.history.risk
  self.fit=training(c);self.recipe=registered()
  self.rev=ownership(self.fit);self.terms=prepare(c,self.fit)
  self.l,self.w=signed_map(self.fit)
  self.gpu=GPU(self.fit,self.l,self.w)if device=='cuda'else None
  self.signature=dict(date=c.date,model=sha(WORK/(c.date+'_weights.json')),maps=sha(WORK/(c.date+'_links.json')),
      scale=sha(WORK/'joint_recipe.json'),surface=c.manifest)
 def predict(self,x):
  check(x.shape[1]==DIMS and x.dtype==np.float16)
  return self.gpu(x)if self.gpu else cpu(self.fit,self.l,self.w,x)
 def pairs(self,raw,q,t):
  # q is local row number in the input matrix. No study, query ID or outcome enters.
  check(t.ndim==q.ndim==1 and t.shape==q.shape and t.min()>=0 and t.max()<N)
  x=projection(raw,self.terms,self.rev,q,t)
  return assign(x,self.risk[t],self.recipe)
 def test(self,x):
  ids=[2,12,4,9,46,31]
  p=x[ids]
  z=self.predict(p)
  ref=cpu(self.fit,self.l,self.w,p)
  drift={k:float(np.max(np.abs(ref[k]-z[k])))for k in ref}
  check(max(drift.values())<5.e-5,drift)
  for row in (1,5):
   v=self.predict(p[row:row+1])
   for key in z:check(np.allclose(z[key][row],v[key][0],atol=5.e-7,rtol=1.e-6),'individual score drift')
  return drift
def adjusted(scores,wide):
 # The rank prior of each potential entrant starts at 11 within its route.
 n,width=scores.shape
 adj=advantage(scores)
 if wide:
  check(width==184)
  v=-np.log(np.arange(1.,width+1))[None,:]+adj
  order=np.argsort(-v,axis=1,kind='stable')
  return {'pool':order[:,:10].astype('u1')}
 check(width==18)
 base=-np.log(np.arange(1.,11.))[None,:]+adj[:,:10]
 outside=-np.log(np.tile(np.arange(11.,15.),2))[None,:]+adj[:,10:]
 ix=outside.argmax(1)
 challenger=outside[np.arange(n),ix]
 joined=np.column_stack((base,challenger))
 ref=np.argsort(-joined,axis=1,kind='stable')
 changed=np.where(ref[:,:10]==10,10+ix[:,None],ref[:,:10])
 original=np.argsort(-base,axis=1,kind='stable')
 return dict(order=original.astype('u1'),admit=changed.astype('u1'))
def one(model,x,slates):
 raw=model.predict(x)
 out={}
 for name,z in slates.items():
  n,width=z.shape;wide=width==184
  q=np.repeat(np.arange(n),width)
  score=model.pairs(raw,q,z.ravel())
  for key in ARMS_LOCAL:
   s=score[key].reshape(n,width)
   for policy,v in adjusted(s,wide).items():out[name+'__'+policy+'__'+key]=v
 return out
def mapping(surface,model,smoke=False):
 n=min(140,len(surface.x))if smoke else len(surface.x)
 drift=model.test(surface.x)
 columns={};now=time.time()
 for i in range(0,n,BATCH_LOCAL):
  sl=slice(i,min(i+BATCH_LOCAL,n))
  local=one(model,surface.x[sl],{k:v[sl]for k,v in surface.p.items()})
  if not columns:columns={k:np.empty((n,10),'u1')for k in local}
  check(local.keys()==columns.keys())
  for k,a in local.items():columns[k][sl]=a
  if i%(20*BATCH_LOCAL)==0:log('orders',surface.name,i,n,round(time.time()-now,1),'s','MiB',status(),'VRAM',model.gpu.peak()if model.gpu else 0)
 for key,v in columns.items():
  name,policy,method=key.split('__')
  check(v.max()<surface.p[name].shape[1]and np.all(np.diff(np.sort(v,axis=1).astype('i2'),axis=1)>0))
  if policy=='order':check(v.max()<10)
  if policy=='admit':check((v>=10).sum(1).max()<=1)
 probes=np.random.default_rng(71297).choice(n,6,replace=False)
 verified=0
 for i in probes:
  sl=slice(i,i+1)
  test=one(model,surface.x[sl],{k:v[sl]for k,v in surface.p.items()})
  for k,v in test.items():
   check(np.array_equal(columns[k][sl],v),('individual forecast',k,i))
   verified+=v.size
 replay=dict(positions=verified,probes=probes.tolist(),cpu_error=drift)
 log('matched',verified,surface.name,'duration',round(time.time()-now,2),'peak',status())
 return columns,replay
if __name__=='__main__':
 tag=sys.argv[1]if len(sys.argv)>1 else EARLY
 s=surface(tag);m=Model(s.c)
 y,v=mapping(s,m,True)
 log(v)

