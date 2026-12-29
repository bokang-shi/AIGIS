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
def exchange(anchor,lead,known):
 direct=known[anchor]
 found=anchor==lead[:,None]
 final=direct&(direct.cumsum(1)==direct.sum(1,keepdims=True))
 remove=np.where(found.any(1,keepdims=True),found,final)
 out=anchor.copy()
 take=direct.any(1)
 out[take,0]=lead[take]
 out[take,1:]=anchor[take][~remove[take]].reshape(-1,9)
 return out

def evaluate(primary,combined,sharp,chem_ids,chem_features,union_ids,c,known):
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
 later=np.zeros_like(x,bool);later[:,:10]=original&(primary_count>2)
 same=(x[:,:,None]==x[:,None,:])
 unique=~np.tril(same,k=-1).any(2)
 check((unique&direct).sum(1).min()>=10,'Insufficient direct candidates')
 weight=.25*report+.25*activity+.45*comparison
 score=np.where(y<10,4.-.1*y,weight+.1/(1.+(y-10)%10))
 def penalize(bad):
  raw=np.where(unique&direct,score-5.*bad,-np.inf)
  out=np.take_along_axis(x,np.argsort(-raw,axis=1,kind='stable')[:,:10],1)
  return np.where(original,np.take_along_axis(out,np.maximum(0,primary_count-1),axis=1),primary)
 def update(ordered,condition,head):
  return np.where(condition[:,None],exchange(ordered,head,known),ordered)
 def table(sel,bad,head):
  return update(penalize(bad),sel,head)
 # Opposing decisions between the chemical consensus and the transfer side.
 support,transfer=retrieval.reshape(n,2,12).max(2).T
 nominal=original[:,0]
 selected=report[:,0]
 better=report[:,20]>1.1*selected
 certain=activity[:,20]>.48
 agree=combined[:,0]==sharp[:,0]
 competitive=comparison[:,20]>=comparison[:,0]
 lead=sharp[:,0]
 preserve=(selected<.075)&(support<.11)&(transfer<.025)
 endorsed=agree&preserve
 shift=(nominal&(support<.12)&(selected<.05)&(competitive|better))|(~nominal&(transfer<.018)&(selected<.015)&(support>=transfer)&agree)
 confident=certain&shift
 fallback=certain&(endorsed|((report[:,20]>.08)&better&(support>.10)&(transfer<.04)))
 prefer=certain&((nominal&(support<.12)&competitive)|(~nominal&(transfer<.024)&(support>1.8*transfer)&(selected<.02)))
 # A protected first direct nominee cannot be removed by the weak veto.
 # Very confident active reports also override the veto in selected controls.
 low=(activity<.36)&~early
 moderate=(activity<.40)&~early&(report<.12)
 strong=(activity<.31)&~early&(report<.08)
 concordant=(local<.43)&(sign<.45)&~early&(report<.10)
 outside=(local<.28)&(sign<.52)&~early&(report<.18)
 lone=(sign<.30)&~early&(report<.15)
 another=(activity<.34)&later
 out={'veto':penalize(low),'veto2':penalize(another),'assay':penalize(lone),
      'local':penalize(outside),'cross':penalize(concordant),
      'swap':update(primary,confident,lead),'light':table(confident,strong,lead),
      'adaptive':table(confident,low,lead),'selective':table(endorsed,low,lead),
      'concordance':table(endorsed,concordant,lead),'priority':table(prefer,moderate,lead),
      'fallback':table(fallback,strong,lead),'advantage':table(certain&better,low,lead),
      'signal':table(agree&((transfer<.025)&(~nominal|(support<.10))),low,lead)}
 # Membership-only first-place calibration. Never offer an unlisted
 # candidate when correcting teacher lead under either of these tests.
 present=(primary==lead[:,None]).any(1)
 reliable=(report[:,20]>.04)&(report[:,20]>2.*selected)
 analog=(comparison[:,20]>comparison[:,0])&(activity[:,20]>activity[:,0])
 approve=nominal&(support<.09)&(transfer<.025)&(agree|analog|reliable)
 boundary=~nominal&(support>4.*transfer)&(transfer<.012)&(agree|reliable)
 solo=present&approve
 challenge=present&(approve|boundary)
 severe=outside|lone
 fine=outside&~(report>.08)
 # Use the direct chemistry corroboration for the head, the assay sign
 # for protection and query-local evidence for the fallback ordering.
 tests={'pure':outside,'paired':severe,'verified':fine,'responsive':strong,
        'select':(local<.32)&(sign<.48)&~early&(report<.08)}
 for key,bad in tests.items():
  safe=penalize(bad)
  qualified=(safe==lead[:,None]).any(1)
  out['held_'+key]=safe
  out['safe_'+key]=update(safe,qualified&challenge,lead)
  if key=='pure':
   out['direct_only']=update(safe,qualified&solo,lead)
   out['margin_only']=update(safe,qualified&(reliable&((transfer<.03)|nominal))&certain,lead)
   out['direct_chem']=update(safe,qualified&nominal&((reliable&certain)|((support<.08)&agree)),lead)
   out['complete']=update(safe,qualified&((nominal&((support<.1)&agree|reliable&certain))|boundary),lead)
   out['flexible']=update(safe,qualified&((nominal&((support<.1)&agree|reliable&certain))|((transfer<.018)&(support>=transfer)&agree)),lead)
   out['compact']=update(safe,qualified&agree&(transfer<.03)&(nominal&(support<.1)|~nominal&(support>2.*transfer)),lead)
 for key,v in out.items():
  check(np.all(np.diff(np.sort(v,axis=1),axis=1)>0),'Duplicate '+key)
  check(np.array_equal(known[v].sum(1),original.sum(1)),'Role count')
  check(np.array_equal(v[~known[v]],primary[~original]),'Transfer slate')
 return out
