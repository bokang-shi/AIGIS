"""Candidate-wise historical alignment interface, including direct series.

This wrapper has no access to benchmark labels, fitted admission predictions,
study identifiers of test compounds, or a supplied library. A single instance
is bound to one historical deployment and one approved evaluation context.
"""
from alignment_runtime18 import (Alignment,Geometry,PARAMETERS,FIXED,SCORES,NAMES,Series,
    read,verified,project,geometry,residue,digest,check,meta,N,AXIS,GUARD)
from pathlib import Path
import gc
import numpy as np

COMMON='4a5c810745e0ef2813a961b155a896859c5c09c1ad4cabdc9e15b41c87b24e3f'
CONTEXT={'prot0':('prot0',),'family1':('family1',),'common':('offaxis','supported_late')}
DIRECT=('affinity','reported_z','active_z','paired_contrast','measured_both')
PRIOR=('exposure','frequency')
QUALITY=('available','linked','supported','own_evidence','projected')
FIELDS=(*SCORES,*DIRECT,*PRIOR,*QUALITY)
def common(path,receipt):
 check(len(receipt)==64 and digest(path/'packet.json')==receipt,'Common receipt')
 d=meta(path/'packet.json')
 check(d['axis']==AXIS and d['guard']==GUARD and d['fit']==COMMON and d['name']=='common','Common series')
 check(d['scope']==list(CONTEXT['common'])and d['secondary']=='conservative_veto_chem17'and d['records']==328495,'Common veto')
 check(d['files']['model.json']==d['model'],'Common model')
 for k in ('model.json','historical.npz',*(kind+'.txt'for kind in PARAMETERS)):
  check(digest(path/k)==d['files'][k],k)
 f=meta(path/'model.json');p=f['inputs']
 check(p['name']=='common'and p['bank']==COMMON and p['guard']==GUARD and p['axis']==AXIS,'Common historical fit')
 check(p['secondary']==d['secondary']and p['labels']==list(PARAMETERS)and p['columns']==list(NAMES),'Historical responses')
 check(p['relation']==d['geometry']and all(f['files'][k+'.txt']==d['files'][k+'.txt']for k in PARAMETERS),'History checksum')
 return d,f
def deployment(path,receipt,name):
 check(name in CONTEXT,'Unknown history')
 d,m=common(path,receipt)if name=='common'else verified(path,receipt)
 check(d['name']==name,'Unexpected historical bank')
 return d,m

def split_masks(size):
 # Immutable donor blocks of roughly equal size and support. These remove
 # a direct candidate from its own biological transfer predictors. Direct
 # evidence itself remains separately available when present.
 order=np.argsort(size,kind='stable')
 group=np.empty(len(size),'i1')
 group[order]=np.arange(len(size))%10
 return group

class CandidateAlignment(Alignment):
 """Cache one dated protein bank. Choose receivers once for this instance."""
 def __init__(self,root,receipt,registry,transfer,projection,history,context,
      threads=1,unsupported=True,direct_projection=False):
  import lightgbm as lgb
  check(history in CONTEXT and context in CONTEXT[history],'Mismatched development context')
  check(isinstance(threads,int)and 1<=threads<=8,'Thread count')
  path=Path(root)
  self.card,model=deployment(path,receipt,history)
  self.context=context
  self.history=history
  self.threads=threads
  check(lgb.__version__==model['inputs']['library'],'LightGBM version')
  data=read(path/'historical.npz')
  check(str(data['axis'])==AXIS and str(data['guard'])==GUARD and str(data['fit'])==self.card['fit'],'Historical identities')
  check(all(self.card['history']['data'][k]==residue(data[k])for k in self.card['history']['data']),'Series custody')
  self.series=Series(data)
  self.group=data['group']
  mapped=data['mapping'];selected=self.series.donors
  check(self.group.shape==(N,)and np.array_equal(np.flatnonzero(self.group==2),np.sort(mapped)),'Support mask')
  check(np.array_equal(selected,np.flatnonzero(data['degree']>0)),'Positive historical count')
  self.donors=mapped[selected]
  self.direct=np.full(N,-1,'i4');self.direct[self.donors]=np.arange(len(self.donors))
  self.p=data['permutation']
  check(residue(self.p)==self.card['controls'] and np.array_equal(np.sort(self.p),np.arange(len(selected)))
        and not (self.p==np.arange(len(selected))).any(),'Historical donor control')
  self.expected=data['exposure'];self.frequency=data['frequency']
  self.models={k:lgb.Booster(model_file=str(path/(k+'.txt')))for k in PARAMETERS}
  for model in self.models.values():check(model.feature_name()==list(NAMES),'Feature columns')
  self.both=np.maximum.reduceat(self.series.paired,self.series.start)
  self.blocks=[];self.cache=None;self.direct_basis=None
  self.mask=split_masks(data['degree'][selected])
  if direct_projection:
   ref,self.direct_basis=geometry(registry,transfer,projection,self.donors,self.donors,self.card['geometry'])
   # All direct receptors in this measurement bank have distinct historical
   # sequence groups, as asserted before the pseudo-recipient fits.
   link=ref.links
   del ref;gc.collect()
   for i in range(10):
    dest=np.flatnonzero(self.mask==i);src=np.flatnonzero(self.mask!=i)
    check(len(dest)>0 and not np.intersect1d(src,dest).size,'Direct donor block')
    target=np.full(len(selected),-1,'i4');target[dest]=np.arange(len(dest))
    k=Geometry(link[:,src[:,None],src],link[:,src[:,None],dest])
    perm=deranged(data['degree'][selected[src]],i)
    self.blocks.append((src,target,k,perm))
   del link;gc.collect()
  self.recipients=np.flatnonzero(self.group!=2)
  self.index=np.full(N,-1,'i4');self.index[self.recipients]=np.arange(len(self.recipients))
  self.signature=None;self.geo=None
  if unsupported:
   self.geo,self.signature=geometry(registry,transfer,projection,self.donors,self.recipients,self.card['geometry'])
   if self.direct_basis is not None:check(self.direct_basis==self.signature,'Bank geometry mismatch')
  self.fields=FIELDS

 def _project(self,kernel,raw,rows,t,perm):
  z=kernel.project(raw,rows,t)
  fitted=self.estimate(z)
  fixed=z[:,[NAMES.index(k)for k in FIXED]]
  y=kernel.project(tuple(v[:,perm]for v in raw),rows,t)
  null=self.estimate(y)
  control=.54*null[:,0]+.46*null[:,1]+.55*null[:,2]
  return np.column_stack([fitted,fixed,control,y[:,NAMES.index(FIXED[0])]])

 def _score(self,x,ids):
  # A padded slot always emits zeros with availability=0. Repeated
  # candidates are legal and have the same evidence in every position.
  n,k=ids.shape
  values=np.zeros((n,k,len(FIELDS)),'f')
  row,col=np.nonzero(ids>=0)
  if not len(row):return values
  raw=self.series.score(x)
  actual=ids[row,col]
  role=self.group[actual]
  donor=self.direct[actual]
  off=role!=2
  check(not off.any()or self.geo is not None,'Unsupported kernel was omitted from cache')
  out=np.zeros((len(row),len(FIELDS)),'f')
  out[:,-len(QUALITY):]=np.column_stack((np.ones(len(row),'f'),role==1,role==2,donor>=0,off))
  start=len(SCORES)
  own=donor>=0
  for j,score in enumerate(raw):out[own,start+j]=score[row[own],donor[own]]
  out[own,start+4]=self.both[donor[own]]
  out[:,start+5]=self.expected[actual];out[:,start+6]=self.frequency[actual]
  if off.any():
   out[off,:start]=self._project(self.geo,raw,row[off],self.index[actual[off]],self.p)
  if self.blocks and own.any():
   for j,(src,position,kernel,perm)in enumerate(self.blocks):
    use=own&(self.mask[donor]==j)
    if not use.any():continue
    targets=position[donor[use]]
    check((targets>=0).all(),'Unregistered direct candidate')
    source=tuple(v[:,src]for v in raw)
    out[use,:start]=self._project(kernel,source,row[use],targets,perm)
    out[use,-1]=1.
  check(np.isfinite(out).all(),'Invalid alignment features')
  values[row,col]=out
  return values
 def score(self,five,graph,candidates,batch=192):
  """Return float32[n, k, len(FIELDS)] with flags in the last five columns."""
  p=np.asarray(candidates)
  check(p.ndim==2 and p.dtype.kind in 'iu' and len(p)>0 and p.shape[1]>0 and p.min()>=-1 and p.max()<N,'Candidate indices')
  check(len(p)==len(five)==len(graph)and isinstance(batch,int)and 1<=batch<=192,'Candidate batch')
  values=np.empty((*p.shape,len(FIELDS)),'f')
  for start in range(0,len(p),batch):
   sl=slice(start,start+batch)
   values[sl]=self._score(project(five[sl],graph[sl]),p[sl].astype('i4',copy=False))
  return values

def deranged(size,block):
 order=np.arange(len(size))
 rng=np.random.default_rng(71129+block)
 for h in np.array_split(np.argsort(size,kind='stable'),12):
  perm=rng.permutation(h);order[perm]=np.roll(perm,1)
 check((order!=np.arange(len(order))).all()and np.array_equal(np.sort(order),np.arange(len(order))),'Deranged direct block')
 return order.astype('i4')

def pure(features):
 """Transparent, non-probabilistic compatibility scores without exposure priors."""
 a=np.asarray(features)
 check(a.ndim==3 and a.shape[2]==len(FIELDS)and np.isfinite(a).all(),'Feature layout')
 r,z,b,f,s,k,u,v=np.moveaxis(a[:,:,:8],-1,0)
 association=.54*r+.46*z
 function=np.arcsinh(f)
 structure=np.arcsinh(s)
 ridge=np.arcsinh(k)
 hybrid=.72*function+.22*structure+.32*ridge
 joint=hybrid+.60*association
 return dict(reported=r,active=z,sign=b,function=function,structure=structure,ridge=ridge,
   no_sign=joint,combined=joint+.33*b,oriented=.60*(association+.55*b)+.72*function,
   scrambled=.60*u+.72*np.arcsinh(v))
