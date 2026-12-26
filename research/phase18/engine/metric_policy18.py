"""One rank budget for the full biological slate and new chemical specialist.

Every intervention runs without label, panel identity, or another query's
state. We compare predeclared risk tolerances and an unconditional control.
"""
import numpy as np
def top(x,k=10):
 z=np.empty((len(x),k),dtype='i4')
 for i in range(0,len(z),1024):
  v=x[i:i+1024];ok=(v>=0)&~np.tril(v[:,:,None]==v[:,None,:],k=-1).any(2)
  if not np.all(ok.sum(1)>=k):raise ValueError('Not enough distinct candidates')
  z[i:i+len(v)]=v[ok&(ok.cumsum(1)<=k)].reshape(len(v),k)
 return z
def sort_candidates(ids,valid,score):
 ix=np.argsort(-np.where(valid,score,-1.e6),axis=1,kind='stable')[:,:10]
 return np.take_along_axis(ids,ix,1)
def direct(ids,valid,pred,prior,mode):
 # All scores are calibrated for retrieval, with a separate conditional
 # signal supervised only on measured active and measured weak outcomes.
 h=pred.astype('f')
 act=h[:,:,3];sign=h[:,:,2];row=h[:,:,1]
 if mode=='active':metric=act
 elif mode=='stable':metric=.40*row+.35*act+.25*h[:,:,0]-.55*np.logaddexp(0.,-sign)
 elif mode=='discriminate':metric=act-.66*np.logaddexp(0.,-sign)-.28*np.logaddexp(0.,h[:,:,4])
 else:raise ValueError(mode)
 sort=sort_candidates(ids,valid,metric)
 body=top(np.column_stack([sort,prior]))
 i=np.arange(len(body));hit=(body[:,:,None]==ids[:,None,:])&valid[:,None,:]
 ix=hit.argmax(2)
 value=np.where(hit.any(2),np.take_along_axis(sign,ix,1),0.)
 return body,value,np.where(valid,act,-1.e5).max(1)
def exchange(base,known,body):
 # The unfamiliar identities and their ranks stay exactly the same.
 sel=known[base]
 rows,cols=np.where(sel);idx=sel.cumsum(1)[rows,cols]-1
 out=base.copy();out[rows,cols]=body[rows,idx]
 assert np.array_equal(known[out],sel)and np.array_equal(out[~sel],base[~sel])
 return out
def policy(orders,known,ids,valid,pred,query,prior,*,mode='active'):
 body,sign,active=direct(ids,valid,pred,prior,mode)
 assert known[body].all()and np.all((ids<0)|known[ids])
 # The capture task is trained on historical leave-study and leave-scaffold
 # episodes, never on whether a query came from a given development panel.
 q=query.astype('f')
 support=.55*q[:,0]+.25*active+.20*(q[:,1]-1.)
 a=exchange(orders['weighted_all'],known,body)
 fast=exchange(orders['weighted_rapid'],known,body)
 safe=exchange(orders['weighted_sign'],known,body)
 yield 'all',a
 yield 'rapid',fast
 yield 'sign',safe
 yield 'confident',np.where((support>.90)[:,None],body,a)
 # Protect the leading supported identity where there is strong positive
 # recovery evidence, keep all other recognised nominations in the queue.
 guard=(support>.52)&(sign[:,0]>-.35)
 def head(z,at):
  q=np.where(guard[:,None],body[:,:at],-1)
  return top(np.column_stack([q,z,body]))
 yield 'lead',head(a,1)
 yield 'early',head(fast,2)
 yield 'focus',np.where((support<-.12)[:,None],fast,head(safe,1))
 # Use sign evidence to prioritise the unsupported discoveries above weak
 # supported choices without creating an unsupported slot from nowhere.
 for label,t in [('measured',a),('risk',safe)]:
  mask=known[t];pick=(mask.cumsum(1)-1).clip(min=0)
  risky=mask&(np.take_along_axis(sign,pick,1)<-.45)&(pick>0)
  tail=body[:,4:]
  # Offer further supported candidates only if their sign is competitive.
  alternative=np.where(sign[:,4:]>.25,tail,-1)
  yield label,top(np.column_stack([np.where(risky,-1,t),alternative,t]))
 # Shared ordering across discovery and familiar actors, using the same
 # cut-off for every query regardless of evaluation source.
 confident=np.where((support>1.05)[:,None],body,head(a,1))
 yield 'shield',confident
def run(orders,known,ids,valid,pred,query,prior,mode='active'):
 out={k:v for k,v in policy(orders,known,ids,valid,pred,query,prior,mode=mode)}
 for v in out.values():
  if np.min(v)<0 or np.max(v)>=len(known)or not np.all(np.diff(np.sort(v,axis=1),axis=1)>0):
   raise ValueError('Invalid combined ranking')
 return out
