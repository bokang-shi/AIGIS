"""Query-local synthetic study inference, compatible with the ActiveMode interface.

No cohort rank orders, training query IDs or development labels are used here.
The application supplies the historical 72-candidate upstream state and policy.
"""
import ctypes,subprocess,os,shutil,sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'independent'))
from active_mode19 import ActiveMode
from solo_ten19 import require,pin,item
from compact_service19 import arrays,centre
from series_evidence19 import historical,local,summarize
import nearest19 as engine
import torch
def shared_library(cache,source,threads):
 cc=shutil.which('g++')
 if not cc and os.name=='nt':cc=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 require(cc and Path(cc).is_file(),'C++17 compiler with OpenMP required')
 require(1<=threads<=64,'Invalid number of threads')
 cache.mkdir(parents=True,exist_ok=True)
 temp=cache/('objective_'+str(os.getpid())+('.dll'if os.name=='nt'else '.so'))
 env=dict(os.environ,PATH=str(Path(cc).parent)+os.pathsep+os.environ['PATH'],TMPDIR=str(cache),TMP=str(cache),TEMP=str(cache))
 cmd=[cc,'-O3','-fopenmp','-std=c++17','-shared','-ffp-contract=off','-march=native','-static'if os.name=='nt'else'-fPIC']
 subprocess.run(cmd+[str(source),'-o',str(temp)],env=env,check=True)
 mod=ctypes.CDLL(str(temp));fn=mod.full_study
 fn.restype=ctypes.c_int;fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*5
 if os.name!='nt':temp.unlink()
 return fn
def arrange(values,names,direct):
 d={key:np.asarray(v,dtype='f2').astype('f')for key,v in values.items()}
 require(list(d)==names,'Expected feature sequence')
 base=np.stack(list(d.values()),axis=2)
 if direct:
  gap=base[:,:,4]-base[:,:,5]
  return np.concatenate([base,base[:,:,:7]**2,np.stack((gap.clip(0.),(-gap).clip(0.),base[:,:,11]*gap),axis=2)],axis=2)
 take=[i for i,k in enumerate(names)if i>=19 and k.endswith(('_offered','_tested','_positive','_max'))]
 return np.concatenate([base,np.log1p(400.*base[:,:,take].clip(0.))],axis=2)
def data(p):
 with np.load(p,allow_pickle=False)as r:return {k:r[k]for k in r.files}
class SyntheticStudy(ActiveMode):
 def __init__(self,root,manifest_sha,device='cpu',graph_source=None,*,threads=3,temporary=None,reference=None):
  base=Path(root).resolve()
  card=json.loads(item(base,'study_series/serviceA/assets.json',manifest_sha).read_text())
  require(not card['held_keys_present']and not card['query_labels_present'],'Invalid serve inputs')
  for name,h in card['code'].items():item(HERE,name,h)
  super().__init__(base,card['prefix'],device,graph_source)
  self.methods=card['authorizations'];self.threads=threads
  g,fit=(data(item(base,'study_series/serviceA/'+k,card['files'][k]))for k in ('reference.npz','fit.npz'))
  require(not {'query','group','fold'}.intersection(g),'No query addresses permitted')
  self.raw=fit['raw'].astype('f');self.nuisance=fit['known'].astype('f')
  require(self.raw.shape==(4,9,92)and self.nuisance.shape==(4,9,164),'Wrong coefficients')
  require(np.isfinite(self.raw).all()and np.isfinite(self.nuisance).all(),'Non-finite coefficients')
  draws=g.pop('repeated');require(draws.shape==(8,len(g['doc'])),'Incomplete group assignments')
  require(np.array_equal(self.model.codes[g['eligible']],np.arange(engine.S)),'Receptor catalogue mismatch')
  self.index=np.ascontiguousarray(g['ix'],dtype='i8')
  ref=item(base.parent,card['data'],card['reference'])if reference is None else pin(Path(reference),card['reference'])
  self.fp=np.load(ref,mmap_mode='r',allow_pickle=False)
  require(self.fp.shape==(658360,5,256) and self.fp.dtype==np.uint8 and self.fp.flags.c_contiguous,'Reference fingerprint shape')
  if temporary is None:temporary=base/'study_series/serviceA/native'
  self.calc=shared_library(Path(temporary).resolve(),HERE/'study_sim19.cpp',threads)
  self.weights=np.array(engine.WEIGHTS,'f')
  self.addr=engine.column(g['local'],'cpu')
  self.direct=engine.column(g['tag'].astype('i8')*4+g['endpoint']*2+(1-g['sign']),'cpu')
  self.columns2=card['labels'];self.views=[]
  self.history=historical(dict(g,exchange=draws[0]))
  for draw in draws:
   v=engine.mode(dict(g,exchange=draw),'exchange','cpu')
   require(np.array_equal(v.elements,self.history.study*engine.S+self.history.owner),'Reference owner mismatch')
   self.views.append(v)
 def similarity(self,query):
  require(query.ndim==3 and query.shape[1:]==(5,256)and query.dtype==np.uint8,'Packed 5 x 2048 query expected')
  x=np.require(query,requirements=['C','A']);out=np.empty((len(x),len(self.index)),'f')
  for a in (x,self.index,self.fp):require(a.ctypes.data%8==0,'Unaligned matrix')
  rc=self.calc(len(x),len(self.index),len(self.fp),self.threads,x.ctypes.data,self.fp.ctypes.data,
      self.index.ctypes.data,self.weights.ctypes.data,out.ctypes.data)
  require(rc==0 and np.isfinite(out).all() and out.min()>=0. and out.max()<=1.00001,'Bad reference search')
  return torch.from_numpy(out)
 def basis(self,packed,native,features,names):
  primary=self.model.molecular(packed,native);addition=self.activations(packed,native)
  a,h,ix=arrays(native,features,list(names),primary,self.columns,self.votes)
  _,extra,order=arrays(native,features,list(names),addition,self.columns,self.votes)
  require(np.array_equal(ix,order),'Molecular vote mismatch')
  matrix=np.concatenate((a,h,extra),axis=2)
  require(matrix.shape==(*native.shape,140),'Wrong nuisance width')
  return np.take_along_axis(matrix,np.argsort(ix,axis=1)[:,:,None],axis=1)
 def chemistry(self,packed,native):
  ids=np.where(native<0,-1,self.model.codes[native])
  require((ids[native>=0]>=0).all(),'Target outside the historical catalogue')
  slots=np.where(ids>=0,ids,engine.S)
  event=self.similarity(packed)[:,self.addr]
  z=engine.peak(event,self.direct,4*engine.S).reshape(len(event),engine.S,4).half().numpy()
  h=self.history
  direct=arrange(local(h,dict(direct=z),ids.clip(0)),self.columns2['direct'],True)
  matrices=[]
  for v in self.views:
   v0=engine.selected(event,v)
   lookup={'exchange_'+k:value for k,value in v0.items()}
   # Make the grouping local to the call. No alteration of another query's state.
   meta=engine.NS(**vars(h));meta.groups={'exchange':v.count.numpy()}
   pooled=summarize(meta,lookup,'exchange',slots)
   matrices.append(arrange(pooled,self.columns2['exchange'],False))
  raw=np.stack(matrices)
  require(raw.shape==(8,*native.shape,92)and direct.shape==(*native.shape,24),'Wrong study width')
  return direct,raw
 @torch.inference_mode()
 def projections(self,packed,native,features,names,held_fold=None):
  require(held_fold is None or held_fold in range(4),'Unknown calibration role')
  base=self.basis(packed,native,features,names)
  direct,raw=self.chemistry(packed,native)
  known=np.concatenate((base,direct),axis=2)
  expected=raw.mean(0,dtype='f')
  values=[]
  for k in (range(4)if held_fold is None else [held_fold]):
   forecasts=[]
   for j in range(9):
    x=raw[j]if j<8 else expected
    v=x.reshape(-1,92)@self.raw[k,j]-known.reshape(-1,164)@self.nuisance[k,j]
    forecasts.append(v.reshape(native.shape))
   values.append(np.stack(forecasts))
  y=np.mean(values,0)
  require(np.isfinite(y).all(),'Non-finite study effects')
  return np.where(native[None]>=0,y,0.)
 @torch.inference_mode()
 def propose(self,packed,native,features,names,initial,active_logits,weak_logits,entry,utility,
             distances,clear,*,held_fold=None,protected=True,method='average_full'):
  require(method in self.methods,'Select a registered study operating mode')
  e,u,details=super().propose(packed,native,features,names,initial,active_logits,weak_logits,entry,
             utility,distances,clear,held_fold=held_fold,protected=protected)
  center=entry+details['graph']+(details['delta']-details['additional'])
  signal=np.zeros_like(entry,dtype='f')
  for low in range(0,len(native),8):
   sl=slice(low,low+8)
   p=self.projections(packed[sl],native[sl],features[:,sl],names,held_fold)
   centered=np.stack([centre(native[sl],center[sl],v)for v in p])
   term=centered[-1]if method=='expected'else centered[:8].mean(0,dtype='d').astype('f')
   signal[sl]=term if method=='average_full'else .4*term
  signal[~clear]=0.
  final=details['delta']+signal
  return entry+details['graph']+final,utility+final,dict(details,study=signal,total=final,method=method)
