"""Independent postprocessor for measured weak-risk screening.

It consumes a per-molecule top ten, a 24-slot direct ligand-history panel
and two ordered lists of twelve nominations with frozen response estimates.
No fit, external file access or query metadata is used.
"""
import numpy as np

def check(ok,what):
 if not ok:raise ValueError(what)
def gather(x,index,values,default):
 mask=(x[:,:,None]==index[:,None,:])
 return np.where(mask.any(2),np.take_along_axis(values,mask.argmax(2),axis=1),default)
def _block(primary,combined,sharp,chem_ids,chem_features,union_ids,c,known):
 n=len(primary)
 features=chem_features.astype('f')
 r=c.astype('f')
 # Credible weak signals require a local chemical analogue or the measured
 # sign head. Missing information is initialized to the midpoint.
 x=np.column_stack([primary,combined,sharp,union_ids[:,0]])
 u=union_ids.reshape(n,-1)
 a,b,d=np.moveaxis(r.reshape(n,24,3),-1,0)
 retrieval=.8*a*b+.2*d
 report=gather(x,u,retrieval,.0)
 sign=gather(x,u,b,.5)
 h=np.where(features[:,:,0]>0,chem_ids,-1)
 avg=.36*features[:,:,4]+.42*features[:,:,5]+.22*features[:,:,6]
 local=gather(x,h,avg,.5)
 activity=.52*sign+.48*local
 evidence=np.sqrt(np.maximum(.0,features[:,:,2]*features[:,:,0]))*avg
 comparison=gather(x,h,evidence,0.)
 original=known[primary];direct=known[x]
 primary_count=original.cumsum(1)
 y=np.arange(x.shape[1])
 early=np.zeros_like(x,bool);early[:,:10]=original&(primary_count==1)
 same=(x[:,:,None]==x[:,None,:])
 unique=~np.tril(same,k=-1).any(2)
 check((unique&direct).sum(1).min()>=10,'Insufficient direct candidates')
 weight=.25*report+.25*activity+.45*comparison
 score=np.where(y<10,4.-.1*y,weight+.1/(1.+(y-10)%10))
 def penalize(bad):
  raw=np.where(unique&direct,score-5.*bad,-np.inf)
  out=np.take_along_axis(x,np.argsort(-raw,axis=1,kind='stable')[:,:10],1)
  return np.where(original,np.take_along_axis(out,np.maximum(0,primary_count-1),axis=1),primary)
 # Opposing decisions between the chemical consensus and the transfer side.
 support,transfer=retrieval.reshape(n,2,12).max(2).T
 nominal=original[:,0]
 selected=report[:,0]
 lead=sharp[:,0]
 agree=combined[:,0]==lead
 reliable=(report[:,20]>.04)&(report[:,20]>2.*selected)
 analogue=(comparison[:,20]>comparison[:,0])&(activity[:,20]>activity[:,0])
 approve=nominal&(support<.09)&(transfer<.025)&(agree|analogue|reliable)
 boundary=~nominal&(support>4.*transfer)&(transfer<.012)&(agree|reliable)
 def promote(accepted):
  # A first-place swap only reorders existing nominees.
  hit=accepted==lead[:,None]
  gate=(approve|boundary)&(primary==lead[:,None]).any(1)&hit.any(1)
  cols=np.arange(10)[None,:]
  j=np.where(gate,hit.argmax(1),0)[:,None]
  index=np.where(cols==0,j,np.where(cols<=j,cols-1,cols))
  return np.take_along_axis(accepted,index,axis=1)
 strict=penalize((local<.28)&(sign<.52)&~early&(report<.18))
 active=penalize((activity<.31)&~early&(report<.08))
 out=dict(guard_fixed=strict,guard_balanced=promote(strict),
          guard_fixed_active=active,guard_active=promote(active))
 for key,v in out.items():
  check(np.all(np.diff(np.sort(v,axis=1),axis=1)>0),'Duplicate '+key)
  check(np.array_equal(known[v].sum(1),original.sum(1)),'Support count')
  check(np.array_equal(v[~known[v]],primary[~original]),'Transfer order')
  if key.startswith('guard_fixed'):
   check(np.array_equal(v[:,0],primary[:,0]),'First place')
   check(np.array_equal(known[v],original),'Role order')
 return out

def guard(rank_priority,active_known,chemical_combined,chemical_sharp,
          chem_ids,chem_features,union_ids,c):
 """Return four independent top tens with identical transfer membership.

 The first four arguments match the history-weighted stage. c is the
 reported, conditional, recovered score tensor aligned with union_ids.
 Every forecast must come from the same query, model and protein order.
 This function receives no outcomes, study indicators or library peers.
 """
 p,known,a,b,i,v,u,s=map(np.asarray,(rank_priority,active_known,chemical_combined,
       chemical_sharp,chem_ids,chem_features,union_ids,c))
 check(p.ndim==2 and len(p)>0,'Empty batch')
 n=len(p)
 check(known.shape==(20429,)and known.dtype==bool,'Support mask')
 check(p.shape==a.shape==b.shape==(n,10)and i.shape==(n,24)and v.shape==(n,24,18)
       and u.shape==(n,2,12)and s.shape==(n,2,12,3),'Score layout')
 check(np.isfinite(v).all() and np.isfinite(s).all()and (s>=0).all()and (s<=1).all(),'Invalid score')
 check((v[:,:,0]>=0).all()and (v[:,:,2]>=0).all()and (v[:,:,0]>0).any(1).all(),'Chemical coverage')
 for z in (p,a,b,u,i[v[:,:,0]>0]):
  check(z.dtype.kind in 'iu'and z.size and z.min()>=0 and z.max()<len(known),'Protein index')
 for z in (p,a,b,u.reshape(n,24)):
  check((np.diff(np.sort(z.astype('i4'),axis=1),axis=1)>0).all(),'Duplicate nominees')
 check(known[a].all()and known[b].all()and known[u[:,0]].all()and not known[u[:,1]].any(),'Mismatched roles')
 out={}
 for k in range(0,n,768):
  sl=slice(k,k+768)
  rankings=_block(*(z[sl]for z in (p,a,b,i,v,u,s)),known)
  if not out:out={key:np.empty((n,10),'i4')for key in rankings}
  for key,z in rankings.items():out[key][sl]=z
 return out
