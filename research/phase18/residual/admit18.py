"""Admission among supported candidates when unfamiliar placements are fixed."""
import numpy as np
PENALTY=dict(active=0.,moderate=.40,equal=1.,double=2.)
def choices(current,known,t,veto,record,response,active,weak):
 n=len(t);rank=np.arange(t.shape[1])+1
 pri=np.where(rank<=10,rank,14.)**(-.31)
 a=.5*(active+record*response)
 w=.5*(weak+record*(1.-response))
 legal=known[t];seats=known[current];positions=np.arange(10)[None,:]
 included=(t[:,:,None]==current[:,None,:]).any(2)
 assert np.array_equal(included.sum(1),np.full(n,10))
 order={}
 def fill(score,mode,freeze):
  masked=seats&(positions>=freeze)&~veto[:,None]
  frozen=~masked
  blocked=((current[:,None,:]==t[:,:,None])&frozen[:,None,:]).any(2)
  permitted=legal&~blocked
  if mode=='order':permitted&=included
  assert (permitted.sum(1)>=masked.sum(1)).all()
  chosen=np.argsort(-np.where(permitted,score,-np.inf),axis=1,kind='stable')[:,:10]
  result=current.copy()
  result[masked]=np.take_along_axis(t,chosen,axis=1)[positions<masked.sum(1)[:,None]]
  assert np.array_equal(known[result],seats)
  assert np.array_equal(result[frozen],current[frozen])
  assert (np.diff(np.sort(result,1),axis=1)>0).all()
  if mode=='order':assert np.array_equal(np.sort(result,1),np.sort(current,1))
  return result
 for k,c in PENALTY.items():
  score=a*pri-c*w
  order['rank_'+k]=fill(score,'order',0)
  order['admit_'+k]=fill(score,'free',0)
  order['keep1_'+k]=fill(score,'free',1)
  order['tail_'+k]=fill(score,'free',5)
 # A risk-sensitive entity can benefit from retaining recovery at one
 # while moving lower-confidence entries only when their costs disagree.
 order['conditional']=fill(a*pri*(response+.05),'free',0)
 order['conditional_tail']=fill(a*pri*(response+.05),'free',5)
 return order
