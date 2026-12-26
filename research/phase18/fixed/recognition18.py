"""Query-local chemistry correction for a fitted Phase XVII Independent Prediction slate.

Supply the original 72 positions and three 128-neighbour searches against
the registered donor roster. No query outcomes or other queries are read.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import log_expit,softmax
from scipy.sparse import csr_matrix

HISTORY=481044
TARGETS=2637
VIEWS=('isotropic','graph_iso','language_iso')
FIELDS=('sharp_active','sharp_weak','broad_active','broad_weak','local_active','local_weak','local_exact',
 'paper','direct','votes','relative','response','sharpness','relative_peak','weak_peak')
CONTEXT=('top','lead','tail','concentration','coverage','margin')
RIVALS=('votes_at_anchor','gap_from_anchor','gap_from_peak','discordance')
TASKS=('active','observed','conditional','rank')
METHODS=('incumbent','whitened')
def take(x,ix):return np.take_along_axis(x,ix,axis=1)
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(condition,name):
 if not condition:raise ValueError(name)
def finite(x,shape,name):
 require(x.shape==shape and np.isfinite(x).all(),name)
def distinct(ids,limit,padding=False):
 require(ids.dtype.kind in 'iu'and ids.min()>=(-1 if padding else 0)and ids.max()<limit,'identifier range')
 m=np.sort(ids,axis=1)
 require(not np.any((m[:,1:]>=0)&(m[:,1:]==m[:,:-1])),'duplicate identifier')
def matrix(r,c,v,shape):
 m=csr_matrix((np.asarray(v,'f'),(r,c)),shape=shape)
 m.sum_duplicates();m.eliminate_zeros();m.sort_indices()
 return m
def normalize(x):
 y=x.multiply((1./x.sum(1).A1.clip(1.e-12))[:,None]).tocsr();y.eliminate_zeros()
 return y
def binary(x):
 y=x.copy();y.data.fill(1.);return y
def tables(i,t,y,paper,numeric):
 shape=(HISTORY,TARGETS)
 y=y.astype('f')
 counts=matrix(i,t,np.ones(i.shape,'f'),shape)
 rep=np.asarray(counts[i,t]).ravel().astype('f')
 def rate(w):return matrix(i,t,w/rep,shape)
 d=np.unique(paper,return_inverse=True)[1].ravel()
 raw=matrix(d,t,(.3+.7*y)/rep,(int(d.max()+1),TARGETS))
 raw.data=raw.data**.71
 studies=normalize(binary(matrix(i,d,np.ones(len(i),'f'),(HISTORY,raw.shape[0]))))@normalize(raw)
 return dict(active=rate(y),weak=rate(1-y),exact=rate(numeric.astype('f')),paper=studies.tocsr(),
   support=binary(counts).sum(0).A1)
@dataclass(frozen=True)
class Neighbours:
 ids:np.ndarray
 similarity:np.ndarray
 present:np.ndarray
 def check(self,n):
  finite(self.ids,(n,128),'donor shape');distinct(self.ids,HISTORY)
  s=self.similarity
  finite(s,(n,128),'donor similarity')
  require(np.all(np.diff(s,axis=1)<=0)and np.max(np.abs(s))<1.001,'donor bounds or ordering')
  require(self.present.shape==(n,)and self.present.dtype==bool,'missing donor flag')
 def part(self,q):return Neighbours(self.ids[q],self.similarity[q],self.present[q])
@dataclass(frozen=True)
class Search:
 roster:str
 banks:dict
 def check(self,n,roster):
  require(self.roster==roster and set(self.banks)==set(VIEWS),'incompatible chemistry donor roster')
  for k,x in self.banks.items():
   x.check(n)
   if k!='language_iso':require(x.present.all(),'missing graph or combined chemistry')
 def part(self,q):return Search(self.roster,{k:v.part(q)for k,v in self.banks.items()})
 def lookup(self,key):
  b=self.banks[key]
  if b.present.all():return b.ids,b.similarity
  other=self.banks['graph_iso'];keep=b.present[:,None]
  return np.where(keep,b.ids,other.ids),np.where(keep,b.similarity,other.similarity)
@dataclass(frozen=True)
class Decision:
 ids:np.ndarray
 entry:np.ndarray
 priority:np.ndarray
 challenge:np.ndarray
 agreement:np.ndarray
 heads:dict
 def finish(self,*,select,pairwise,solve,exchange,evidence):
  """Recompute dose on the newly selected ten and run the original review."""
  ids,loc,score=select(self.ids,self.entry,self.priority)
  effects=pairwise(ids)
  finite(effects,(len(ids),45),'pair response')
  slots=solve(score,effects,loc,1.)
  out=exchange(slots,self.challenge,protect=4,limit=3,cost=.46)
  original=take(self.ids,out)
  reviewed=evidence.independent(original).astype('i2')
  for x in (ids,original,reviewed):
   distinct(x,TARGETS)
   require(evidence.eligible[x].all(),'ineligible assignment')
  return dict(admitted=ids,before_review=original,reviewed=reviewed)

def chemistry(ids,sim,db,slots):
 n,k=ids.shape
 def kernel(rate):
  rows=np.repeat(np.arange(n),k)
  spread=(sim[:,:1]-sim[:,63:64]).clip(.018,.9)
  weights=softmax((sim-sim[:,:1])*rate/spread,axis=1)
  return matrix(rows,ids.ravel(),weights.ravel(),(n,HISTORY))
 direct=kernel(5.2);broad=kernel(2.4)
 f={}
 for name in ('active','weak'):
  f['sharp_'+name]=(direct@db[name]).toarray()
  f['broad_'+name]=(broad@db[name]).toarray()
  ix,t=db[name][ids.ravel()].tocsr().nonzero();q,j=np.divmod(ix,k)
  v=np.zeros_like(f['sharp_'+name]);np.maximum.at(v,(q,t),sim[q,j])
  f['local_'+name]=v
 f['local_exact']=(direct@db['exact']).toarray()
 f['paper']=(broad@db['paper']).toarray()
 f['direct']=f['sharp_active']+.21*f['sharp_weak']
 f['votes']=.71*f['direct']+.19*(f['broad_active']+.21*f['broad_weak'])+.10*f['paper']
 f['relative']=f['votes']/np.max(f['votes'],axis=1,keepdims=True).clip(1.e-8)
 peak=sim[:,0]
 cue=np.column_stack((peak,peak-sim[:,1],peak-sim[:,63],direct.multiply(direct).sum(1).A1,
     (f['direct']>0).sum(1),np.max(f['votes'],axis=1)))
 f['response']=np.log((f['sharp_active']+.006)/(f['sharp_weak']+.006))
 f['sharpness']=np.log((f['direct']+.002)/(f['broad_active']+.21*f['broad_weak']+.002))
 for field,name in [('local_active','relative_peak'),('local_weak','weak_peak')]:
  f[name]=np.where(f[field]>0,f[field]-cue[:,:1],-1.)
 raw=np.zeros((*slots.shape,len(FIELDS)),'f2')
 for i,name in enumerate(FIELDS):
  x=take(f[name],slots)
  if i<11 and name not in ('local_active','local_weak'):x=np.arcsinh(100.*x)
  raw[:,:,i]=x
 raw[slots<0]=0.
 return raw,cue.astype('f2')

def confidence(ids,current,old):
 """Reconcile exposure and ranking changes against an exactly matched ablation."""
 def centred(score):
  active=np.where(ids>=0,score,-1.e4)
  return np.where(ids>=0,score-np.partition(active,-10,axis=1)[:,-10:-9],0.)
 def source(h):
  a=log_expit(h['active']);obs=h['observed']
  factored=log_expit(obs)+log_expit(h['conditional'])
  return tuple(centred(x)for x in (a,obs,.62*a+.38*factored,h['rank']))
 marginal,exposure,mixed,rank=(x-y for x,y in zip(source(current),source(old)))
 entry=.55*marginal+.45*exposure
 ordering=.72*mixed+.28*rank
 aligned=(entry*ordering>0.)&(ordering*exposure>0.)
 value=np.where(aligned,np.sign(ordering)*np.minimum(abs(entry),abs(ordering)),0.)
 return np.where(ids>=0,value.clip(-2.8,2.8),0.)

class Chemistry:
 """Model serving without the archived query panels or their response labels."""
 def __init__(self,path,*,digest,fold,threads=1):
  from lightgbm import Booster
  require(sha(path)==digest,'recognition model checksum')
  require(fold in range(4)and 0<threads<=128,'registration')
  self.fold=fold;self.threads=threads;self.models={}
  with np.load(path,allow_pickle=False)as f:
   require(f['scope'].item()=='original_cp_only','unexpected model scope')
   self.roster=str(f['roster'].item())
   self.names=f['names'].tolist()
   self.eligible=f['eligible']
   require(self.eligible.shape==(TARGETS,)and self.eligible.sum()==2117,'eligibility')
   self.db=tables(*(f[k]for k in ('lig','t','y','doc','numeric')))
   require(np.array_equal(f['support'],self.db['support']),'incompatible support')
   expected=self.columns()
   for method in METHODS:
    cols=f[method+'_columns'].tolist()
    require(cols==expected[method],'fit feature identity')
    for role in TASKS:
     src=f[f'f{fold}_{method}_{role}'].tobytes().decode('utf8')
     model=Booster(model_str=src)
     require(model.num_feature()==len(cols),'role feature width')
     self.models[(method,role)]=model
 def columns(self):
  starter=self.names+['original_slot','historical_support']
  full=starter+[k+'_'+field for k in VIEWS for field in FIELDS]
  full+=[k+'_query_'+field for k in VIEWS for field in CONTEXT]
  full+=[k+'_candidate_'+field for k in VIEWS for field in RIVALS]
  return dict(incumbent=starter,whitened=full)
 def fields(self,ids,native,search):
  n=len(ids);distinct(ids,TARGETS,True)
  require(n and ids.shape==(n,72)and np.all((ids>=0).sum(1)>=10),'candidate dimensions')
  require(self.eligible[ids[ids>=0]].all(),'ineligible candidate')
  search.check(n,self.roster)
  finite(native,(n,72,len(self.names)),'original features')
  h=native.astype('f2')
  peak=np.where(ids>=0,h[:,:,self.names.index('order')],-np.inf).argmax(1)
  q,j=np.where(ids>=0)
  x=np.column_stack((h[q,j].astype('f'),np.ones(len(q),'f'),np.log1p(self.db['support'][ids[q,j]])))
  cues=[];raw=[]
  for view in VIEWS:
   a,b=chemistry(*search.lookup(view),self.db,ids)
   raw.append(a);cues.append(b)
  cue=np.column_stack(cues).astype('f')[q]
  key=FIELDS.index('votes')
  prior=np.column_stack([a[np.arange(n),peak,key]for a in raw]).astype('f')[q]
  votes=np.column_stack([a[q,j,key]for a in raw]).astype('f')
  margin=np.arcsinh(100.*cue[:,CONTEXT.index('margin')::len(CONTEXT)])
  rivals=np.stack((prior,votes-prior,votes-margin,votes-votes.mean(1,keepdims=True)),axis=2).reshape(len(q),-1)
  u=np.column_stack([x]+[a[q,j].astype('f')for a in raw]+[cue,rivals])
  require(np.isfinite(u).all(),'non-finite chemistry')
  return q,j,dict(incumbent=x,whitened=u)
 def score(self,ids,native,search,*,entry,priority,challenge):
  for x in (entry,priority,challenge):finite(x,ids.shape,'score shape')
  i,j,mats=self.fields(ids,native,search)
  output={method:{}for method in METHODS}
  for (method,role),fit in self.models.items():
   z=np.zeros(ids.shape,'f2')
   z[i,j]=fit.predict(mats[method],raw_score=True,num_threads=self.threads)
   require(np.isfinite(z).all(),'invalid fitted head')
   output[method][role]=z.astype('f')
  agreement=confidence(ids,output['whitened'],output['incumbent'])
  return Decision(ids,entry+.31*agreement,priority+.16*agreement,challenge+.12*agreement,agreement,output)
 def slate(self,slate,search,*,entry,priority,challenge):
  return self.score(slate.ids,np.stack([slate.field(key)for key in self.names],axis=-1),search,
    entry=entry,priority=priority,challenge=challenge)

