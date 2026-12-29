"""Choose when transfer evidence deserves an early slot.

For fixed within-source orders, exact dynamic programming visits at most
66 states at K=10. A state is the number of direct and transferred targets
already delivered. Their predicted mass is independent of how those prefixes
were interleaved. The AP utility approximation assumes independent relevance.
The procedure optimizes that approximation, not true AP or affinity.
"""
from collections import OrderedDict
import numpy as np
import itertools
def setting(head=1,cap=4,scale=1.,weak=.16,recall=.18,max_lost=1.,rerank=0.):
 return dict(head=head,cap=cap,scale=scale,weak=weak,recall=recall,max_lost=max_lost,rerank=rerank)
POLICY=OrderedDict([
 ('chosen',setting(head=2,cap=3,scale=1.,weak=.18,recall=.21,max_lost=.12)),
 ('protected',setting(head=3,cap=2,scale=.8,weak=.24,recall=.12,max_lost=.055)),
 ('open_gate',setting(head=0,cap=10,scale=1.,weak=0.,recall=.25)),
 ('weak_guard',setting(head=1,cap=4,scale=1.2,weak=.46,recall=.25,max_lost=.14)),
 ('priority',setting(head=1,cap=4,scale=1.8,weak=.16,recall=.2,max_lost=.22)),
 ('reach',setting(head=1,cap=6,scale=3.,weak=.11,recall=.25,max_lost=.28)),
 ('discovery',setting(head=0,cap=7,scale=4.,weak=.08,recall=.16,max_lost=.32)),
 ('reorder',setting(head=1,cap=4,scale=1.5,weak=.22,recall=.22,max_lost=.15,rerank=.65)),
])
def order_candidates(prob,weak,ids,setting):
 prob=np.asarray(prob,dtype='f');weak=np.asarray(weak,dtype='f');ids=np.asarray(ids)
 if prob.shape!=weak.shape or prob.shape!=ids.shape or prob.ndim!=3 or prob.shape[1]!=2 or prob.shape[2]<10:
  raise ValueError('Two equal, complete nomination lists required')
 if not(np.isfinite(prob).all()and np.isfinite(weak).all()and prob.min()>=0 and weak.min()>=0):
  raise ValueError('Invalid admissions input')
 if not setting['rerank']:return prob,weak,ids
 a=setting['rerank']
 score=prob-setting['weak']*weak
 scale=np.maximum(.001,score.max(2,keepdims=True)-score.min(2,keepdims=True))
 combined=a*score/scale+(1-a)/np.sqrt(np.arange(score.shape[2])[None,None,:]+1.)
 order=np.argsort(-combined,axis=2,kind='stable')
 return tuple(np.take_along_axis(x,order,axis=2) for x in (prob,weak,ids))
def dp(prob,weak,ids,*,head=1,cap=4,scale=1.,recall=.22,weak_cost=.18,max_lost=1.,length=10,diagnostic=False):
 k=length
 if head<0 or cap<0 or max_lost<0 or not 0<k<=ids.shape[2]:raise ValueError('Invalid admission bounds')
 h=min(head,k);limit=min(k-h,cap)
 n=len(ids)
 p=prob[:,:,:k].astype('f',copy=True);p[:,1,:]=np.clip(p[:,1,:]*scale,0,1)
 w=weak[:,:,:k].astype('f',copy=False)
 cumulative=np.zeros((n,2,k+1),'f');cumulative[:,:,1:]=np.cumsum(p,axis=2)
 # max_lost applies to the unscaled direct mass. Keep the direct order intact
 # when interpreting this quantity as expected displaced known returns.
 previous=np.zeros((n,limit+1),'f')
 source=np.zeros((k+1,limit+1,n),bool)
 floor=-1.e20
 for depth in range(1,k+1):
  now=np.full_like(previous,floor)
  for j in range(min(depth,limit)+1):
   i=depth-j
   if i<h and j>0:continue
   if i:
    prev=cumulative[:,0,i-1]+cumulative[:,1,j]
    now[:,j]=previous[:,j]+p[:,0,i-1]*((1.+prev)/depth+recall)-weak_cost*w[:,0,i-1]*(1./depth+recall)
   if j:
    prev=cumulative[:,0,i]+cumulative[:,1,j-1]
    score=previous[:,j-1]+p[:,1,j-1]*((1.+prev)/depth+recall)-weak_cost*w[:,1,j-1]*(1./depth+recall)
    better=score>now[:,j];source[depth,j]=better
    now[:,j]=np.maximum(score,now[:,j])
  previous=now
 lost=cumulative[:,0,k,None]-cumulative[:,0,k-np.arange(limit+1)]
 if max_lost<1.:previous[lost>max_lost+1.e-6]=floor
 left=previous.argmax(1);cost=lost[np.arange(n),left]
 rows=np.arange(n);remaining=left.copy()
 order=np.empty((n,k),ids.dtype);assignment=np.empty((n,k),bool)
 for depth in range(k,0,-1):
  b=source[depth,remaining,rows];assignment[:,depth-1]=b
  i=np.where(b,remaining,depth-remaining)-1
  assert (i>=0).all()
  order[:,depth-1]=ids[rows,b.astype(int),i]
  remaining-=b
 assert (remaining==0).all()and not assignment[:,:h].any()
 if diagnostic:return order,previous.max(1),cost,left,assignment
 return order
def decide(prob,weak,ids,settings=None,diagnostic=False):
 z=settings or POLICY['chosen']
 p,w,i=order_candidates(prob,weak,ids,z)
 return dp(p,w,i,head=z['head'],cap=z['cap'],scale=z['scale'],recall=z['recall'],
           weak_cost=z['weak'],max_lost=z['max_lost'],diagnostic=diagnostic)
def oracle_test():
 rng=np.random.default_rng(92191);n=37;k=10
 p=rng.uniform(.001,.5,size=(n,2,k)).astype('f');w=rng.uniform(0,.30,size=p.shape).astype('f')
 ids=np.broadcast_to(np.arange(k*2).reshape(1,2,k),p.shape)
 for h,cap,maxlost in [(0,10,1.),(2,3,.55),(3,4,.13),(1,2,.33),(0,0,1.)]:
  kw=dict(head=h,cap=cap,max_lost=maxlost,scale=1.3,recall=.18,weak_cost=.16)
  out,val,cost,left,used=dp(p,w,ids,diagnostic=True,**kw)
  best=np.full(n,-np.inf)
  ref=p.copy();ref[:,1]=np.minimum(ref[:,1]*1.3,1.)
  for assignment in itertools.product((0,1),repeat=k):
   if sum(assignment)>cap or sum(assignment[:h]):continue
   pre=np.zeros(n);v=np.zeros(n);pos=[0,0]
   for j,g in enumerate(assignment,1):
    hit=ref[:,g,pos[g]];risk=w[:,g,pos[g]]
    v+=hit*((1+pre)/j+.18)-.16*risk*(1./j+.18)
    pre+=hit;pos[g]+=1
   if maxlost<1:v[p[:,0,pos[0]:].sum(1)>maxlost+1.e-6]=-np.inf
   best=np.maximum(best,v)
  np.testing.assert_allclose(val,best,rtol=2.e-6,atol=2.e-6)
  assert (np.diff(np.sort(out,1),axis=1)>0).all()
  assert np.array_equal(out,dp(p[::-1],w[::-1],ids[::-1],**kw)[::-1])
  assert np.array_equal(out[:1],dp(p[:1],w[:1],ids[:1],**kw))
  print('verified',h,cap,maxlost,np.max(np.abs(val-best)))
if __name__=='__main__':oracle_test()
