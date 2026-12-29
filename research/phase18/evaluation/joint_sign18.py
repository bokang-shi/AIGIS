"""Peer-density controls, fixed-role and sign-aware competition, no labels.

A no-neighbour input removes the whole message. The density-only input keeps
the true score multiset but has no visibility of any neighbour's predictions.
The two missing-edge controls are inference interventions, without refitting.
"""
import numpy as np
import joint_panel_evidence18 as ep
from joint_panel_policy18 import need
from joint_matched18 import orders as reorder
from joint_panel_evidence18 import gather
CONTROL=('zero','density')
BASE=('local','actual','zero','density','random')
VERIFY=('members_local','members_actual','slots_local','slots_actual','corroborated')
def ablate(model,bank,index,p,s):
 need(p.shape==s.shape and p.shape==(len(index),12),'Mismatched peers')
 groups={}
 for tag in CONTROL:
  nbs=np.full_like(p,-1)if tag=='zero'else p
  w=np.zeros_like(s)if tag=='zero'else s
  # Hide all real donor IDs behind a disjoint sentinel during equality
  # matching. Padded and absent candidates never receive signed evidence.
  mask=dict(bank,sorted=np.array([-1],bank['sorted'].dtype),idx=np.array([0],'i4'))
  cols,x=ep.assemble(bank,index,nbs,w,reference=mask)
  feat=lambda f:x[:,:,cols.index(f)]
  need(not feat('peer_appears').any()and not feat('peer_fraction').any(),'Visible label under masking')
  v=np.where((nbs>=0)&(w>ep.MIN),w,0.)
  np.testing.assert_array_equal(feat('peer_available')[:,0],(v>0.).sum(1))
  np.testing.assert_array_equal(feat('peer_maximum')[:,0],v.max(1))
  a,b,_=x.shape;out={}
  for target in ('activity','credit'):
   tree=model.boosters[target]
   need(tree.feature_name()==list(cols),'Column ordering')
   score=tree.predict(x.reshape(a*b,-1),raw_score=True,num_threads=model.nthreads)
   need(np.isfinite(score).all(),'Non-finite control')
   out[target]=score.reshape(a,b).astype('f')
  groups[tag]=out
 return groups
def combined(credit,sign):
 return credit-.26*np.logaddexp(0.,-sign)
def controls(known,order,ids,contexts):
 # Keep the actual anchor unchanged when replacing all chemical edges.
 goal=known[order];inside=order[:,:,None]==ids[:,None,:]
 available=goal&inside.any(2);pos=inside.argmax(2)
 out={}
 for tag,x in contexts.items():
  y=combined(x['credit'],x['activity'])
  rank=np.argsort(-y,axis=1,kind='stable')[:,:10]
  full=gather(ids,rank)
  out['slots_'+tag]=np.where(goal,gather(full,(goal.cumsum(1)-1).clip(0)),order)
  fixed=np.where(available,gather(y,pos),-np.inf)
  seq=gather(order,np.argsort(-fixed,axis=1,kind='stable'))
  out['members_'+tag]=np.where(available,gather(seq,(available.cumsum(1)-1).clip(0)),order)
  need(np.array_equal(np.sort(out['members_'+tag],axis=1),np.sort(order,axis=1)),'Unexpected entry')
 return out
def assays(contexts):
 sign={k:v['activity']for k,v in contexts.items()}
 real=sign['actual'];core=sign['local']
 # The first lift contains candidate-specific support plus interactions
 # with molecule-level density. Use the same learned weights on both sides.
 delta=(real-sign['density']).clip(-2.5,2.5)
 fused=.55*real+.25*sign['density']+.20*core
 return dict(sign,blend=fused,contrast=core+delta,edge=delta,
             geometry=sign['density']-sign['zero'])
def rescue(known,anchor,ids,contexts):
 n,w=anchor.shape
 need(w==10 and ids.shape==(n,112)and known.dtype.kind=='b'and known[ids].all(),'Offer contract')
 own=contexts['local'];actual=contexts['actual']
 take=np.arange(n)
 rv=known[anchor]
 seen=anchor[:,:,None]==ids[:,None,:]
 live=rv&seen.any(2)
 # Recover the same approved corroborated order with the original raw heads.
 heads=dict(without=own['credit'],isolated=own['activity'],credit=actual['credit'],activity=actual['activity'])
 frozen=reorder(known,anchor,ids,heads)[0]['corroborated']
 get=assays(contexts)
 first=actual['credit'];signed=get['actual'];local=get['local'];union=get['blend']
 expected=.80*first+.20*own['credit']
 merit=expected-.55*np.logaddexp(0.,-union)
 def current(base):
  ix=base[:,:,None]==ids[:,None,:]
  return ix.any(2),ix.argmax(2)
 def intervene(base,require_weak,protect,replace,ceiling):
  # Select the highest-supported new candidate. The least credible
  # member can yield its slot only if a measured-sign signal agrees.
  participating,ix=current(base)
  exists=(base[:,:,None]==ids[:,None,:]).any(1)
  c=expected
  confident=(union>.30)&(signed>0.)&(local>-.3)
  slot=np.where(~exists&confident,merit,-np.inf)
  offer=slot.argmax(1)
  eligible=participating&(rv.cumsum(1)>protect)
  # A more conservative variant requires sign agreement on both sides.
  if require_weak:eligible&=gather((union<-.3)&(signed<0.)&(local<.2),ix)
  outgoing=np.where(eligible,gather(merit,ix),np.inf)
  dst=outgoing.argmin(1)
  old=ix[take,dst]
  ok=eligible.any(1)&(slot[take,offer]>outgoing[take,dst]+ceiling)
  ok&=(union[take,offer]>union[take,old]+.6)&(c[take,offer]>c[take,old]-.25)
  if replace:
   result=base.copy();result[take[ok],dst[ok]]=ids[take[ok],offer[ok]]
   return result
  # No new entry in the reorder-only arm.
  priority=np.where(participating,gather(merit,ix),-np.inf)
  challenger=priority.argmax(1)
  lead=rv.argmax(1)
  l=ix[take,lead];u=ix[take,challenger]
  permitted=participating[take,lead]&(challenger>lead)
  permitted&=(merit[take,u]-merit[take,l]>.75)&(union[take,u]>union[take,l]+.65)
  permitted&=(signed[take,u]>.4)&(local[take,u]>0.)&(first[take,u]>first[take,l])
  if require_weak:permitted&=signed[take,l]<0.
  answer=base.copy()
  answer[take[permitted],lead[permitted]]=ids[take[permitted],u[permitted]]
  answer[take[permitted],challenger[permitted]]=ids[take[permitted],l[permitted]]
  return answer
 out=dict(anchor=anchor,corroborated=frozen)
 out['signed_reorder']=intervene(frozen,False,0,False,.0)
 out['weak_reorder']=intervene(frozen,True,0,False,.0)
 out['risk_swap']=intervene(frozen,True,1,True,.0)
 out['tail_swap']=intervene(frozen,False,3,True,.25)
 out['tail_strong']=intervene(frozen,False,3,True,1.25)
 out['risk_order']=intervene(out['weak_reorder'],True,1,True,.0)
 out['joint_sign']=intervene(out['risk_order'],False,4,True,.6)
 for k,v in out.items():
  need(np.array_equal(rv,known[v])and np.array_equal(v[~rv],anchor[~rv]),'Transfer role disturbed')
  need((np.diff(np.sort(v,axis=1),axis=1)>0).all(),'Duplicate candidate')
 return out

