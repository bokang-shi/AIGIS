"""Streaming evaluation over the fixed reviewed-human axis. Only observable pairs receive measurement labels."""
from panel18 import *
import torch
from scipy.stats import rankdata
def metrics(p,top,entire=False):
 n=len(p['ix']);u=p['q'];y=p['y'];d=p['n']
 actual=np.bincount(u[y==1],minlength=n);positive=actual>0
 flat=u.astype('i8')*d+p['t']
 assert len(np.unique(flat))==len(flat)
 # Gather only assayed outcomes.
 pred=top[u]==p['t'][:,None];seen=pred.any(1);pos=pred.argmax(1);ncol=top.shape[1]
 hit=np.zeros((n,ncol),bool);weak=np.zeros((n,ncol),bool)
 hit[u[seen&(y==1)],pos[seen&(y==1)]]=True
 weak[u[seen&(y==0)],pos[seen&(y==0)]]=True
 r=hit[:,:10];count=r.sum(1);frac=count/actual.clip(1)
 ap=(r*r.cumsum(1)/np.arange(1,r.shape[1]+1)).sum(1)/actual.clip(1)
 if entire:return dict(ap=ap,hits=count,recall=frac,hit1=r[:,0],weak=weak[:,:10].sum(1),positive=positive)
 tp=p['t'][(y==1)&seen&(pos<10)]
 ac=np.bincount(p['t'][y==1],minlength=d);bt=np.bincount(tp,minlength=d)
 out=dict(map10=float(ap[positive].mean()),hit1=float(r[positive,0].mean()),recall10=float(frac[positive].mean()),hits10=int(count.sum()),weak10=int(weak[:,:10].sum()),macro_target=float((bt[ac>0]/ac[ac>0]).mean()),proteins10=int((bt>0).sum()))
 for k in [1,3,5,10,25,50,72,100,200]:
  if k<=ncol:
   out[f'hits{k}']=int(hit[:,:k].sum());out[f'recall{k}']=float((hit[:,:k].sum(1)[positive]/actual[positive]).mean())
 return out
def measured(p,v):
 y=p['y'];t=p['t'];q=p['q']
 def auc(y,x):
  a=(y==1);n1=a.sum();n0=len(a)-n1
  if n1*n0==0:return np.nan
  return (rankdata(x)[a].sum()-n1*(n1+1)*.5)/(n1*n0)
 def by(group):
  ix=np.argsort(group,kind='stable');groups=np.split(ix,np.flatnonzero(np.diff(group[ix]))+1)
  mixed=[g for g in groups if y[g].min()!=y[g].max()]
  res=[auc(y[g],v[g])for g in mixed]
  return float(np.mean(res))if res else None,len(res)
 b,nb=by(t);c,nc=by(q)
 return dict(auc_pair=auc(y,v),auc_by_protein=b,mixed_t=nb,auc_by_query=c,mixed_q=nc)
class Collector:
 def __init__(self,p,method,k=100):
  self.p=p;self.method=method;self.k=k
  n=len(p['ix']);self.top=np.empty((n,k),'i4');self.raw=np.empty((n,k),'f')
  self.held=np.empty((n,min(k,len(p['hold']))),'i4');self.test_scores=np.full(len(p['q']),np.nan,'f')
  self.written=np.zeros(n,bool)
 def add(self,start,x):
  p=self.p
  assert x.ndim==2 and x.shape[1]==p['n']
  end=start+len(x);sl=slice(start,end);assert not self.written[sl].any()
  # topk on equality has device-dependent tie order. Rerun against a deterministic rank key where needed.
  sc,top=torch.topk(x,self.k,dim=1,sorted=True)
  self.top[sl]=top.cpu().numpy();self.raw[sl]=sc.float().cpu().numpy()
  h=torch.as_tensor(p['hold'],device=x.device,dtype=torch.long)
  idx=torch.topk(x[:,h],self.held.shape[1],dim=1,sorted=True).indices
  self.held[sl]=h[idx].cpu().numpy()
  a,b=np.searchsorted(p['q'],[start,end])
  self.test_scores[a:b]=x[p['q'][a:b]-start,p['t'][a:b]].float().cpu().numpy()
  self.written[sl]=True
 def finish(self,where,details=True,**kw):
  assert self.written.all()and np.isfinite(self.raw).all()and np.isfinite(self.test_scores).all()
  assert (np.diff(self.raw,axis=1)<=0).all()and (np.diff(np.sort(self.top,axis=1),axis=1)>0).all()
  p=self.p
  path=where/(self.method+'.npz')
  save(path,method=self.method,top=self.top,order=self.top[:,:10],top_scores=self.raw,test_scores=self.test_scores,held=self.held,source_sha=groupcheck(p),axis_sha256=axis()['axis_sha256'],**kw)
  met=dict(panel=p['name'],method=self.method,**metrics(p,self.top))
  m=metrics(p,self.held)
  met.update(held_map10=m['map10'],held_hits10=m['hits10'],held_recall10=m['recall10'])
  if details:met.update(measured(p,self.test_scores))
  stamp('metrics',p['name'],self.method,met['hits10'],round(met['map10'],6),met['held_hits10'])
  return path,met
