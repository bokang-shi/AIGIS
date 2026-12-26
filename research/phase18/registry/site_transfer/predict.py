"""Chemistry-by-pocket transfer on signed human structural development banks."""
from transport import *
import argparse,ctypes as C
import torch
sys.path.insert(0,str(W/'geometry/align'))
from gpu import _libs,check as ok
LATE=('offaxis','supported_late')
EXTRA=('ligand_rotation','receptor_prior')
POWER=6
def kernel(num,focus):
 nv,lib=_libs();major,minor=torch.cuda.get_device_capability();arch=major*10+minor
 code=(HERE/'project.cu').read_bytes();prog=C.c_void_p()
 ok(nv.nvrtcCreateProgram(C.byref(prog),code,b'project.cu',0,None,None),'create')
 flags=[f'--gpu-architecture=compute_{arch}'.encode(),b'--std=c++14',f'-DARMS={num}'.encode(),f'-DFOCUS={focus}'.encode()]
 settings=(C.c_char_p*len(flags))(*flags)
 result=nv.nvrtcCompileProgram(prog,len(flags),settings);n=C.c_size_t()
 ok(nv.nvrtcGetProgramLogSize(prog,C.byref(n)),'log size')
 if n.value>1:
  log=C.create_string_buffer(n.value);ok(nv.nvrtcGetProgramLog(prog,log),'log');print(log.value.decode(),flush=True)
 ok(result,'compile');ok(nv.nvrtcGetPTXSize(prog,C.byref(n)),'PTX length')
 ptx=C.create_string_buffer(n.value)
 ok(nv.nvrtcGetPTX(prog,ptx),'PTX');ok(nv.nvrtcDestroyProgram(C.byref(prog)),'destroy')
 module=C.c_void_p();function=C.c_void_p()
 ok(lib.cuModuleLoadData(C.byref(module),ptx),'load')
 ok(lib.cuModuleGetFunction(C.byref(function),module,b'envelope'),'function')
 return lib,module,function
def ct(v):return torch.from_numpy(np.ascontiguousarray(v)).cuda()
def dense(fp):
 assert fp.shape[1:]==(5,256)and fp.dtype==np.uint8
 return [ct(np.unpackbits(fp[:,j],axis=-1)).half()for j in range(5)]
def flat(fp,ref):
 v=None
 for j,(a,b)in enumerate(zip(dense(fp),ref)):
  inter=(a@b.T).float()
  u=inter/torch.clamp(a.sum(1,dtype=torch.float32)[:,None]+b.sum(1,dtype=torch.float32)[None,:]-inter,min=1.)
  if j==0:top=u;first=u;v=u
  else:v=v+u;top=torch.maximum(top,u)
 x=.125*v+.225*first+.15*top
 return x*x*x*x*x*x
def independent(query,reference):
 v=None
 for j in range(5):
  a=np.unpackbits(query[:,j],axis=1).astype('f')
  b=np.unpackbits(reference[:,j],axis=1).astype('f')
  c=a@b.T;s=c/np.maximum(a.sum(1)[:,None]+b.sum(1)[None,:]-c,1.)
  if j==0:top=s;first=s;v=s
  else:v=v+s;top=np.maximum(top,s)
 z=.125*v+.225*first+.15*top
 return z*z*z*z*z*z
def prep(z,f,t,ev,w):
 assert np.all(np.diff(t)>=0)and z.train[f,ev].all()and w.dtype==np.float32
 m=np.unique(z.entity[z.train[f]]);right=np.full(m.max()+1,-1,'i4');right[m]=np.arange(len(m))
 p=permute(z,f)
 ix=right[z.entity[ev]];alt=right[z.entity[p[ev]]]
 assert not((ix<0)|(alt<0)).any()
 boundaries=np.r_[0,np.bincount(t,minlength=N).cumsum()].astype('i4')
 assert len(boundaries)==N+1 and int(boundaries[-1])==len(w)
 return m,[boundaries,ix,alt,w]
class Scorer:
 def __init__(self,arrays,fp):
  self.arrays=[ct(v)for v in arrays]
  self.na=int(arrays[-1].shape[1]);self.primary=0 if self.na==1 else 2
  self.lib,self.module,self.fun=kernel(self.na,self.primary)
  self.ref=dense(fp)
 def apply(self,batch):
  b=len(batch)
  x=flat(batch,self.ref).T.contiguous()
  out=torch.empty((self.na+2,b,N),dtype=torch.float32,device='cuda')
  stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
  v=[C.c_void_p(z.data_ptr())for z in [*self.arrays,x,out]]+[C.c_int(N),C.c_int(b)]
  ptr=(C.c_void_p*len(v))(*[C.addressof(z)for z in v])
  ok(self.lib.cuLaunchKernel(self.fun,(N*((b+31)//32)+3)//4,1,1,128,1,1,0,stream,ptr,None),'envelope')
  return out
 def verify(self,arrays,sample,reference):
  launch=self.apply(sample).cpu().numpy()
  pos,ix,alt,w=arrays
  am=np.flatnonzero(np.diff(pos)>0);keys=pos[am]
  diff=0.
  raw=independent(sample,reference)
  for i,x in enumerate(raw):
   h=np.zeros((len(w[0])+2,N),'f')
   for k in range(len(w[0])):
    h[k,am]=np.maximum.reduceat(x[ix]*w[:,k],keys)
   h[-2,am]=np.maximum.reduceat(x[alt]*w[:,self.primary],keys)
   h[-1,am]=np.maximum.reduceat(w[:,self.primary],keys)
   err=float(np.abs(h-launch[:,i,:]).max())
   assert np.allclose(h,launch[:,i,:],rtol=2.e-6,atol=1.e-9),err
   diff=max(diff,err)
  return dict(cpu_rows=len(sample),max_error=diff)
 def close(self):
  torch.cuda.synchronize();ok(self.lib.cuModuleUnload(self.module),'unload')
def outcomes(z,f,fp,name,src):
 if name in LATE:
  q=OUT/f'queries_{name}.npz';r=OUT/f'report_{name}.npz'
  check(q);check(r);src.extend([q,r,q.with_suffix('.json'),r.with_suffix('.json')])
  b=read(q,'fp','origin');v=read(r,'origin','query_sha','q','t')
  assert str(v['query_sha'])==sha(q)and np.array_equal(b['origin'],v['origin'])
  return b['origin'],b['fp'],v['q'],v['t']
 events=np.flatnonzero(z.test[f])
 origin,query=np.unique(z.entity[events],return_inverse=True);query=query.ravel()
 assert name==BANKS[f]and not np.isin(origin,z.entity[z.train[f]]).any()
 return origin,fp[origin],query,z.recipient[events]
def compare(sc,query,q,t,focus,keep,step=128):
 # Full-axis rank. Missing links have rank N+1. Exact ties in score are
 # broken by the frozen reviewed axis. Predictions never consume q or t.
 arms=sc.na+2;rank=np.full((arms,len(q)),N+1,'i2')
 score=np.zeros((arms,len(q)),'f');hi=np.empty((len(query),arms),'f')
 ties=np.zeros_like(rank);top=np.full((len(query),24 if keep else 0),-1,'i2');contrib=np.zeros(top.shape,'f')
 axis0=torch.arange(N,device='cuda')
 for i in range(0,len(query),step):
  out=sc.apply(query[i:i+step]);h=out.max(-1).values
  hi[i:i+out.shape[1]]=h.T.cpu().numpy()
  rows=np.flatnonzero((q>=i)&(q<i+step))
  if keep:
   v=out[focus];p=torch.argsort(v,dim=-1,descending=True,stable=True)[:,:24]
   x=torch.gather(v,1,p);p[x<=0]=-1
   top[i:i+len(p)]=p.cpu().numpy();contrib[i:i+len(p)]=x.cpu().numpy()
  for j in range(0,len(rows),64):
   r=rows[j:j+64];g=ct((q[r]-i).astype('i8'));b=ct(t[r].astype('i8'))
   stack=out[:,g];v0=out[:,g,b]
   tie=stack==v0[...,None]
   score[:,r]=v0.cpu().numpy()
   ties[:,r]=(tie.sum(-1)*(v0>0)).cpu().numpy()
   rr=1+(stack>v0[...,None]).sum(-1)+(tie&(axis0[None,:]<b[:,None])).sum(-1)
   rr[v0<=0]=N+1;rank[:,r]=rr.cpu().numpy()
   del stack,tie,rr
  del out
 assert np.array_equal(score==0.,rank==N+1)and np.isfinite(hi).all()and rank.min()>0
 if keep:
  for k in range(24):
   r=rank[focus]==k+1;assert np.array_equal(t[r],top[q[r],k])
  pos=top[q];got=(pos==t[:,None]).any(1);assert np.array_equal(got,rank[focus]<=24)
 return dict(rank=rank,score=score,ceiling=hi,ties=ties,top=top,values=contrib)
def run(route,names):
 z=bank();fp=read(BANK,'fp')['fp']
 src0=[HERE/'predict.py',HERE/'project.cu',HERE/'transport.py',HERE/'source.py',HERE/'masks.py',W/'geometry/align/gpu.py',
  OUT/'transport.tsv',OUT/'transport.json',OUT/'masks.npz',OUT/'masks.json',BANK]
 assert check(OUT/'transport.tsv')['arms']==list(ARMS)
 if route=='broad':data=spanning();keys=('any_pfam',)
 else:data=loadsrc(route);keys=ARMS
 assert POWER==6
 for name in names:
  tic=time.time();fit='dated'if name in LATE else name;f=BANKS.index(fit)
  path=OUT/f'rank_{name}_{route}.npz';src=src0.copy()
  if path.with_suffix('.json').is_file():
   a=check(path);assert all(a['sources'][label(p)]['sha256']==sha(p)for p in src)
   print(name,route,'exists',flush=True);continue
  origin,query,q,t=outcomes(z,f,fp,name,src)
  if route=='broad':v=broad(f,z,data)
  else:v=make(data,z,f)
  m,arrays=prep(z,f,*v);del v;gc.collect()
  if name.startswith('pfam')and route!='disconnected':assert not np.diff(arrays[0])[t].any()
  sc=Scorer(arrays,fp[m]);id0=np.linspace(0,len(query)-1,3,dtype='i4')
  receipt=sc.verify(arrays,query[id0],fp[m]);del arrays;gc.collect()
  b=compare(sc,query,q,t,sc.primary,name in LATE)
  sc.close();del sc;gc.collect();torch.cuda.empty_cache()
  save(path,axis=AX,fit=fit,panel=name,route=route,origin=origin,q=q,t=t,arms=(*keys,*EXTRA),**b)
  receipt.update(seconds=time.time()-tic,gpu_peak_mib=int(torch.cuda.max_memory_reserved()/2**20),torch=torch.__version__)
  dump(path.with_suffix('.json'),dict(axis=AX,digest=sha(path),sources=files(src),audit=receipt,
   design='Query-only power-six five-view chemistry times aligned evidence. Max per reviewed recipient. Ties resolve on full ordered axis, unavailable rank N+1. Receptor-only prior and within-training receptor rotation are controls.'))
  print(name,route,len(query),int(receipt['seconds']*100)/100,receipt['gpu_peak_mib'],receipt['max_error'],(b['rank']<=10).sum(1).tolist()if name not in LATE else 'separate reporting',flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('route',choices=(*ROUTES,'broad'))
 parser.add_argument('names',nargs='+',choices=(*BANKS[:10],*LATE));options=parser.parse_args()
 torch.set_num_threads(1);torch.cuda.init();torch.cuda.set_per_process_memory_fraction(1.35*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.empty(1,device='cuda')
 run(options.route,options.names)

