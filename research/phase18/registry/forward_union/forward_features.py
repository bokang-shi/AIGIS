"""Query and supported-candidate predictors for the earlier-window calibration."""
from types import SimpleNamespace as NS
import numpy as np
import union_delivery18 as hist
def gather(x,i):return np.take_along_axis(x,i,axis=1)
def slot(values,k):return gather(values,(k-1).clip(min=0))
def r(x):return hist._w(x)
def design(known,compatible,x,prior,count):
 hist._check(known,compatible,x,prior)
 hist._require(count.shape==known.shape and np.array_equal(count>0,known),'invalid historical support')
 ref,strict,supp,sp,queue=[x[k]for k in ('refine','strict','supplement','specific','queue')]
 ui,uj,uk=(x[k]for k in hist.BOARD)
 ids=np.column_stack((ref,strict,supp)).astype('i4')
 unique=hist._distinct(ids);covered=(ids>=0)&compatible[ids.clip(min=0)]
 original=hist._union(ids,unique,compatible,ref,strict,supp,covered)
 rr,rs,rt,rx,ro=[hist._positions(ids,pool)for pool in (ref,strict,supp,sp,original)]
 nr,ns,nt,nx=[r(k)for k in (rr,rs,rt,rx)]
 eligible=covered[:,0]
 p=x['priority'].astype('f8');y=x['response'].astype('f8')
 p1=p[:,0];y1=y[:,0]
 # Exposure of an untranslated legacy head is separate from a verified vote.
 align=(rt>0)&covered
 value=np.where(align,slot(p,rt),-18.)
 effect=np.where(align,slot(y,rt),0.)
 margin=np.where(align,value-p1[:,None],-18.)
 reliable=hist._expit(effect)
 support=np.log1p(count[ids.clip(min=0)])
 pair=(rs[:,0]==1)&(rx[:,0]==1)
 # Summary of the ordered bodies, without recipient, sample or cohort IDs.
 f={'chemical':x['confidence'],'second':x['specific_confidence'],'gap':x['confidence']-x['specific_confidence'],
    'temporal':p1,'response':y1,'margin':p1-p[:,1],'margin3':p1-p[:,2],'margin10':p1-p[:,9],
    'second_response':y[:,1],'top_unprojected':supp[:,0]<0,
    'leader_support':support[:,0],'leader_in_scope':eligible,'leader_position':nt[:,0],
    'leader_signed':effect[:,0],'leader_priority':value[:,0],
    'leader_strict':ns[:,0],'leader_sp':nx[:,0],'leader_pair':pair,
    'strict_match':(rs[:,:10]>0).sum(1),'temporal_match':(rt[:,:10]>0).sum(1),
    'eligible':covered[:,:10].sum(1),'alternative_support':support[:,1:10].mean(1),
    'overlap':(ns[:,:10]*nt[:,:10]*nr[:,:10]).sum(1),
    'high_response':np.sum((supp>=0)&(y>0)&(p>p1[:,None]-3.),axis=1),
    'density':(np.exp(p-p[:,:1])*hist._expit(y-.69)*(supp>=0)).sum(1),
    'votes':unique.sum(1)}
 # Only the role-placement models use the extra transfer context.
 projected=np.column_stack([f[key]for key in ('chemical','second','temporal','response','margin','leader_in_scope','leader_support',
      'leader_position','leader_signed','leader_strict','strict_match','temporal_match','density')]).astype('f')
 combined={**f,'prior_first':~known[uj[:,0]],'base_first':~known[ui[:,0]],
       'protected_first':~known[uk[:,0]],'base_direct':known[ui].sum(1),'prior_direct':known[uj].sum(1),
       'sure_direct':known[uk].sum(1),'legacy_joint':(ui[:,0]==uj[:,0])&~known[ui[:,0]],
       'infrequency':prior[queue[:,0]],'infrequent1':prior[queue[:,1]],'rare_count':(prior[queue]>0).sum(1)}
 for key in (*hist.BOARD,*hist.HISTORY):
  z=r(hist._positions(queue,x[key]))
  combined[key+'_agreement']=z[:,0];combined[key+'_breadth']=z[:,:3].sum(1)
 forecast=np.column_stack(list(combined.values())).astype('f')
 q,j=np.where(unique)
 hidden=~covered
 source=(((rr>0).astype('i4')+(rs>0)+(rt>0)+(rx>0)))
 candidate={'historical':r(ro),'base':nr,'strict':ns,'specific':nx,'history':nt,
   'temporal_eligible':covered,'votes':source,'chem_history':nr*nt,'strict_history':ns*nt,
   'paired':nr*ns,'single':(rr==0)&(rs==0),'known':support,'history_priority':value,'history_response':effect,
   'history_margin':margin,'history_activation':np.where(align,reliable,0.),
   'rescue':(ro==0)&(rt>0),'chem_eligible':nr*hidden}
 array=np.column_stack([v[q,j]for v in candidate.values()]).astype('f')
 data=np.column_stack((array,projected[q]))
 hist._require(np.isfinite(data).all()and np.isfinite(forecast).all(),'invalid features')
 return NS(ids=ids,unique=unique,q=q,j=j,original=original,exposed=covered,query=forecast,direct_features=len(f),candidate=data,
    rank=ro,tier=(rr,rs,rt),query_keys=list(combined),candidate_keys=[*candidate,*['context%d'%z for z in range(projected.shape[1])]])

