"""Group-preserving Independent Prediction adapter for proteome partners.

No query-side labels, context or library. Role eligibility is fixed by
the historical bank and the registered domains of the entire proteome.
"""
import numpy as np
from pathlib import Path
from partner_policy18 import Routing,_validate,_top,N,AXIS,KEYS
from partner_service18 import check,digest,donor_credit,take
from partner_rules18 import existing,masked
from rank_depth_probe18 import keep_positions
def _filtered(base,pool,match):
 valid=match&(~(pool[:,:,None]==base[:,None,:]).any(2))
 args=np.argsort(~valid,axis=1,kind='stable')[:,:10]
 return np.where(take(valid,args),take(pool,args),-1)
class PartnerRoles:
 """One frozen receiver and two compact routing tables. No scores are fitted."""
 def __init__(self,linked,unlinked,linked_sha,unlinked_sha,fit_sha,group):
  self.g=np.asarray(group).copy()
  check(self.g.shape==(N,)and self.g.dtype.kind in 'iu'and set(np.unique(self.g))=={0,1,2},'Unrecognized role')
  self.known=self.g==2
  self.main=Routing(linked,linked_sha,fit_sha,self.known)
  check(digest(unlinked)==unlinked_sha and len(unlinked_sha)==64,'Unlinked digest')
  with np.load(unlinked,allow_pickle=False)as z:
   reserved={'group','axis_sha256','fit_sha256','donors'}
   check(str(z['axis_sha256'])==AXIS and str(z['fit_sha256'])==fit_sha,'Universe or receiver')
   check(np.array_equal(z['group'],self.g),'Role disagreement')
   check(np.array_equal(z['donors'],np.argsort(self.main.driver)[-len(z['donors']):])and len(z['donors'])==self.known.sum(),'Donor order')
   self.unlinked={}
   for k in sorted(set(z.files)-reserved):
    u=z[k]
    check(u.shape==(len(z['donors']),48)and u.dtype.kind in 'iu'and u.min()>=0 and u.max()<N,'Bounds')
    check((self.g[u]==0).all()and(np.diff(np.sort(u.astype('i4'),axis=1),axis=1)>0).all(),'Unlinked membership')
    self.unlinked[k]=u
 def inputs(self,base,ids,v,union_ids=None,c=None):
  if c is None:check(union_ids is None,'Missing scores')
  else:check(union_ids is not None,'Missing union')
  _validate(base,self.known,ids,v,union_ids,c)
  weak=v[:,:,0]<=0
  check((v[:,:,1:3][weak]==0).all()and v[:,:,16].min()>=0,'Padded evidence')
  credit=donor_credit(v)['positive']
  best=credit.argmax(1)
  anchor=take(ids,best[:,None])[:,0]
  check(self.known[anchor].all()and credit.max(1).min()>0,'Anchor support')
  ix=self.main.driver[anchor]
  chem=take(v[:,:,0],best[:,None])[:,0].astype('f')**2
  sign=.48*v[:,:,4]+.31*v[:,:,5]+.21*v[:,:,6]
  positive=take(sign,best[:,None])[:,0].astype('f')
  if c is None:return (ix,chem,positive,None,None)
  _,hit,_,best_out,_,_=existing(base,self.known,union_ids,c)
  return (ix,chem,positive,hit,best_out[:,1])
 def place(self,base,x,role,rule,mode):
  check(role in (0,1),'Transfer role')
  registered=self.main.tables if role else self.unlinked
  check(rule in registered,'Unrecognized routing table')
  ix,chem,sign,hit,confidence=x
  members=self.g[base]==role
  count=members.cumsum(1)
  hold=np.full(len(base),1,'i4')
  accept=np.ones(len(base),bool)
  cap=3
  if mode=='second':hold+=1
  elif mode=='one':cap=1
  elif mode=='free':hold*=0
  elif mode=='prior':pass
  elif mode=='sharp':
   accept=(chem>.15)&(sign>.50)
  else:
   check(confidence is not None and hit is not None,'Scores needed')
   hold=np.maximum(1,np.where(members&(hit>.016),count,0).max(1))
   accept=confidence<=.16
   if mode=='eligible':accept=(confidence<.075)&(chem>.15)&(sign>.50)
   elif mode=='tail':
    accept=(confidence<.075)&(chem>.15)&(sign>.50)
    hold=np.maximum(hold,members.sum(1)-2)
    cap=2
   elif mode=='scored':pass
   else:raise ValueError('Unrecognized seat policy')
  final=np.empty(base.shape,'i4')
  for j in range(0,len(base),1024):
   batch=slice(j,j+1024)
   ids=registered[rule][ix[batch]]
   pool=_filtered(base[batch],ids,(self.g[ids]==role)&accept[batch,None])
   final[batch]=keep_positions(base[batch],self.g!=role,pool,hold[batch],cap)
  check(np.array_equal(final[~members],base[~members]),'Altered a different role')
  check(np.array_equal(self.g[base],self.g[final]),'Changed domain assignments')
  _top(final,self.known)
  return final
 def rank(self,base,chemical_ids,features,union_ids=None,c=None,*,linked=('coactive','sharp'),unlinked=None):
  supplied=(base,chemical_ids,features,union_ids,c)
  p,i,v,u,w=[np.asarray(t)if t is not None else None for t in supplied]
  x=self.inputs(p,i,v,u,w)
  out=p.astype('i4')
  for role,choice in ((1,linked),(0,unlinked)):
   if choice is None:continue
   result=self.place(p,x,role,*choice)
   out=np.where(self.g[p]==role,result,out)
  _top(out,self.known)
  check(np.array_equal(self.g[p],self.g[out])and np.array_equal(out[self.known[p]],p[self.known[p]]),'Forced occupation')
  return out
