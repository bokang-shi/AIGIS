"""Fixed enrichment control for an already screened Joint Prediction library.

No evidence crosses the caller-supplied neighbour list. The prior is a
historical mean and three gallery moments, aligned to reviewed rows.
"""
import numpy as np
import joint_lineage18 as lineage
import joint_context18 as context
import joint_context_vote18 as resolver
from joint_broad_identity18 import canonical
from joint_panel_policy18 import need
TARGETS=20429
OPTIONS=('historical','zero')
MODES=('inside','agreement','broad_spare')
def prepared(data,known):
 """Validate a prior.npz already matched to the requested axis and release."""
 known=np.asarray(known)
 need(known.dtype==bool and known.shape==(TARGETS,)and known.sum()==1593,'Review roles')
 need(np.array_equal(data['known'],known),'Historical support mismatch')
 need(data['axis'].item()=='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec','Unknown target axis')
 value=data['prior']
 need(value.shape==(4,TARGETS)and value.dtype==np.float32 and np.isfinite(value).all(),'Invalid prior')
 need((value>=0).all()and(value[3]<=1).all()and (value[1:,known]==0).all(),'Invalid background rates')
 need(np.min(value[2]-value[1]*value[1])>=-1.e-6 and np.all(value.sum(1)>0),'Invalid moments')
 return value
def conditional(known,prior,source,query,correct,broad,early,first,solo,gate,peers,weights,*,option='historical'):
 """Pre-screened active cases only. Input peer indices reference source rows.

 source is a tuple of the sparse reference matrices from lineage.signals
 and context.reduce_bank. query is the corresponding sparse matrix of
 nominated candidates. Peers must already exclude self and aliases.
 """
 need(option in OPTIONS,'Unknown normalization')
 pool,base=source;n=pool.shape[0]
 need(n==base.shape[0]and 0<n<2**24 and base.shape[1]==pool.shape[1]==TARGETS,'Incompatible voter tables')
 need(prior.shape==(4,TARGETS)and prior.dtype==np.float32,'Invalid background vectors')
 need(((peers>=0)&(weights>.33)).any(1).all(),'Inactive cases require prior fallback')
 # The original kernels expect sums over their reference tables. Converting
 # a binary32 mean to binary64 before scaling by this exact integer ensures
 # normalization returns the same mean regardless of the number of nonvoters.
 total=prior.astype('f8')*n if option=='historical'else np.zeros(prior.shape,'f8')
 if option=='historical':need(np.array_equal(total/n,prior),'Reference normalisation drift')
 history=dict(pool=pool,total=total[0],known=known,control='exact')
 gallery=dict(bank=base,total=total[1:])
 # The historical sums contain no current queries. No focal subtraction is needed.
 absent=np.full(len(peers),-1,'i4')
 v=lineage.predict(history,correct,broad,early,first,solo,gate,peers,weights,absent,batch=64)
 inputs=dict(correct=correct,broad=broad,first=first,exact_visible=v['visible'],exact_rank=v['rank'],exact_preserve=v['preserve'])
 votes,fields=context.predict(query,gallery,peers,weights,absent,batch=32)
 chosen=resolver.place(known,inputs,votes,fields,np.ones(len(peers),bool))
 return {k:chosen[k]for k in MODES},dict(rate=votes['rate'][:,0],corroboration=fields['rate'][:,6].astype('i4'))
def refocus(service,decision,prior,*,reference=None,option='historical'):
 """Preserve supplied parent and trace. Only Joint enrichment controls change.

 Pass the same reference object used for the parent call. If none, votes
 come from the query library. Use prepared() on the signed prior first.
 """
 need(option in OPTIONS,'Unknown normalization')
 anchors,orders,trace,batch=decision
 if not orders:return decision
 source=batch if reference is None else reference
 need(source['review_contract']==batch['review_contract']==service.version,'Reference contract')
 known=service.known
 active=trace['index'];peer=trace['peers'];w=trace['weights']
 reps,mapping,_=canonical(*source['entries'][1:])
 need(len(reps)==int(trace['representatives']),'Unexpected reference membership')
 need(np.array_equal(active,np.flatnonzero(((peer>=0)&(w>.33)).any(1))),'Invalid trace')
 if not len(active):return anchors,orders,dict(trace,background_scope=option),batch
 need(peer.min()>=-1 and peer.max()<len(mapping),'Invalid neighbour IDs')
 p=peer[active];weights=w[active];used=(p>=0)&(weights>.33)
 near=np.where(used,mapping[p],-1).astype('i4')
 need(np.array_equal(p[used],reps[near[used]]),'Duplicate representation of voter')
 if reference is None:
  need(not ((near==mapping[active,None])&used).any(),'Self voter')
 # Remove every unreferenced row, preserving the original canonical order.
 keys,inverse=np.unique(near[used],return_inverse=True)
 near[used]=inverse.reshape(-1);voters=reps[keys]
 pos=source['positions'][voters]
 pool=lineage.signals(pos[:,0],pos[:,1],source['ballot'][voters],source['solo'][voters])
 field=context.reduce_bank(source['views'][voters],known)
 query=context.reduce_bank(batch['views'][active],known)
 lookup=service.direct.inverse
 early=np.array([[lookup[t]for t in anchors['early'][trace['positions'][i]]['order']]for i in active],'i4')
 choices,details=conditional(known,prior,(pool,field),query,orders['correct'][active],orders['broad'][active],
     early,batch['ballot'][active],batch['solo'][active],trace['confidence'][active],near,weights,option=option)
 new=dict(orders)
 for key,val in choices.items():
  old=orders[key];changed=old.copy();changed[active]=val
  mask=known[old]
  need(np.array_equal(known[changed],mask)and np.array_equal(changed[mask],old[mask]),'Direct movement')
  need((np.diff(np.sort(changed,axis=1),axis=1)>0).all(),'Repeated nomination')
  new[key]=changed
 return anchors,new,dict(trace,**details,background_scope=option),batch
def analyze(service,batch,prior,*,reference=None,option='historical'):
 return refocus(service,service.analyze(batch,reference=reference),prior,reference=reference,option=option)

