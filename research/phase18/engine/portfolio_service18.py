"""Query-local placement of first-study predictions under preserved support masks."""
from copy import copy
import numpy as np
from rank_value_policy18 import stable_unique,role
import portfolio18 as portfolio
def require(ok,why):
 if not ok:raise ValueError(why)
def clock_forecasts(site,coverage,prior):
 u,v=prior['site_mean'],prior['cover_standard_mean']
 a,b=prior['site_sd'],prior['cover_standard_sd']
 ids=np.flatnonzero(~prior['known'])
 if site.ndim!=2 or site.shape!=coverage.shape or site.shape[1]!=20429:raise ValueError('Invalid molecular surfaces')
 n=len(site)
 def rank(x):
  y=np.broadcast_to(x,(n,20429))[:,ids]
  require(np.isfinite(y).all(),'Nonfinite evidence')
  return ids[np.argsort(-y,axis=1,kind='stable')[:,:12]].astype('i4')
 st=u[None]+.28*(site-u)
 pr=v[None]+.28*(coverage-v)
 base=u+.85*v;mix=st+.85*pr
 delta=.49*((site-u)/a)+.51*((coverage-v)/b)
 fixed=prior['closed'];balanced=mix+.37*fixed
 return dict(standard=rank(site),projection=rank(pr),shared_static=rank(base),
    shared=rank(mix),closed_shared=rank(balanced),closed_reverse=rank(2*(base+.37*fixed)-balanced),
    time_interaction=rank(delta+.75*fixed),time_conditional=rank(.50*((site-u)/a)+.50*coverage+.72*fixed),
    biology=rank(mix+.37*prior['biology']),change=rank(mix+.37*prior['change']),recent=rank(mix+.37*prior['recent']))
def first_order(base,shared,risk):
 # Match the 'early' route of rank_value_policy18.first_lists exactly.
 a=role(base,risk,5)
 x=np.column_stack((a,shared[:,:12]))
 w=np.r_[1./(1.+.9*np.arange(5,dtype='f'))**1.12,.046/(1.+.9*np.arange(12,dtype='f'))**.92]
 y=stable_unique(x,np.broadcast_to(w,x.shape).copy(),10)[0]
 require(y.min()>=0 and risk[y].all(),'Unknown nomination role')
 return y
def select(anchors,views,history,known):
 risk=~known
 early=first_order(anchors['minimal_first'],views['shared'],risk)
 forecasts=dict(views,early=early)
 require(all(x.min()>=0 and x.max()<20429 and risk[x].all()for x in forecasts.values()),'Invalid unsupported target')
 queues=portfolio.predict(forecasts,history)
 lead,alt=queues['combination'],queues['with_report']
 dup=(lead[:,:3,None]==forecasts['solo'][:,None,:2]).any((1,2))
 new=~(alt[:,0,None]==lead[:,:3]).any(1)
 queue=np.where((dup|new)[:,None],alt,lead)
 out={}
 for label,key in [('protected','sure'),('explore','minimal_first')]:
  base=anchors[key];mask=risk[base]
  pred=base.copy();q,j=np.where(mask)
  pred[q,j]=queue[q,mask.cumsum(1)[q,j]-1]
  require(np.all(np.diff(np.sort(pred,axis=1),axis=1)>0),'Duplicate prediction')
  require(np.array_equal(risk[pred],mask)and np.array_equal(pred[~mask],base[~mask]),'Supported slot changed')
  out[label]=pred
 return out,dict(early=early,queue=queue,alt=(dup|new))
class Clock:
 def __init__(self,base,prior):
  self.base=base;self.prior=prior;self.gather=[]
  np.testing.assert_array_equal(self.base.closed,prior['closed'])
 def predict(self,site,coverage):
  x=self.base.predict(site,coverage)
  y=clock_forecasts(site,coverage,self.prior)
  for name in x:np.testing.assert_array_equal(x[name][:,:12],y[name])
  self.gather.append(y);return x
class Independent:
 def __init__(self,service,prior):
  self.service=service;self.prior=prior;self.known=prior['known']
  require(np.array_equal(self.known,service.known)and len(self.known)==20429,'Wrong protein catalogue')
  self.profile=(prior['site_counts'],prior['cover_standard_counts'])
  self.acc=service.acc;self.rows={k:j for j,k in enumerate(self.acc)}
 def prepare(self,items):
  from joint_broad_service18 import records
  # Capture the two surfaces through a private copy without ever scoring
  # a peer or passing a second molecule to the independent predictor.
  app=copy(self.service);app.direct=copy(app.direct);app.direct.library=copy(app.direct.library)
  m=copy(app.direct.library.model);app.direct.library.model=m
  trace=Clock(m.clock,self.prior);m.clock=trace
  batch=app.prepare(items)
  require(len(trace.gather)==len(batch['position']),'Wrong number of eligible molecules')
  if not trace.gather:return batch,None,None
  prior={k:np.concatenate([d[k]for d in trace.gather])for k in trace.gather[0]}
  prior.update(original=batch['ballot'],solo=batch['solo'])
  z=records(batch['entries'][0],self.acc,self.known)
  anchors=dict(sure=z['broad_sure'],minimal_first=z['aligned_minimal_first'])
  out,signal=select(anchors,prior,self.profile,self.known)
  return batch,out,(signal,anchors)
 def predict(self,items,policy='protected'):
  require(policy in ('protected','explore'),'Unsupported policy')
  batch,out,detail=self.prepare(items)
  results=[None]*len(batch['query_id'])
  for i,row in batch['fallback'].items():results[i]=dict(row,eligibility=False,requested=policy)
  for j,i in enumerate(batch['position']):
   signal,anchors=detail
   key='sure' if policy=='protected' else 'minimal_first'
   rank=out[policy][j];base=anchors[key][j]
   annotate=lambda v:self.acc[v].tolist()
   results[i]=dict(query_id=batch['query_id'][i],mode='Independent Prediction',eligibility=True,policy=policy,order=annotate(rank),
      anchor=key,previous=annotate(base),changed_positions=int((rank!=base).sum()),
      history='through 2023',source='with_report' if signal['alt'][j]else 'combination',
      alternatives={k:annotate(x[j])for k,x in out.items()},first_study=annotate(signal['queue'][j]),
      ranked=[dict(rank=r+1,uniprot=str(self.acc[h]),reviewed_index=int(h),
         support='historical assay'if self.known[h]else 'transfer')for r,h in enumerate(rank)])
  for label,z in zip(batch['query_id'],results):
   require(z['query_id']==label and len(z['order'])==len(set(z['order']))==10,'Wrong prediction count')
  return results
