"""Normalize corroboration on the intersection of historical forecast permissions."""
import numpy as np
import union_core as live
import leader_core as front
import first_core as head
BODY=('blend','sequence','union','response','reversed','sparing','concordance','rescue','resist','direct')
def compressed(ids,pool,valid):
 present=pool>=0
 keep=present&valid[pool.clip(min=0)]
 rank=keep.cumsum(1)
 match=(ids[:,:,None]==pool[:,None,:])&keep[:,None,:]
 return (rank[:,None,:]*match).sum(2)
def prepare(allow,p,c):
 # Negative projected addresses are absent, never a vote for a row.
 ids=c['ids']
 ok=c['allowed']&c['covered']
 q=np.arange(len(ids))
 restricted={k:compressed(ids,p[k],allow)for k in ('refine','strict','supplement','sparing')}
 old=restricted['refine'];tr=restricted['supplement'];rr=restricted['strict']
 first=old==1
 ref,strict,temp,spare=(live.first_rank(restricted[k])for k in ('refine','strict','supplement','sparing'))
 signed=live.logistic(c['sign']-.69)
 direct=(tr>0)&(c['sign']>.69)&(c['priority']>-3.)
 affirmed=(rr<=3)&(rr>0)&(restricted['sparing']>0)
 # Preserve the exact arithmetic of the original two-source blend.
 combine=(.55*ref).astype('f4')
 combine+=(.45*temp).astype('f8')
 mix=.49*ref+.10*strict+.41*temp
 adjusted=.46*ref+.10*strict+.44*temp*(.68+.47*signed)
 union_members=(old>0)|(rr>0)|(tr>0)
 def compact(u,admit=False):
  scores=np.where(ok&union_members&((u>0)|first),u,-1.)
  if admit:
   challenger=(old==2)&direct&(tr==1)&affirmed
   ahead=challenger&~(first&direct).any(1)[:,None]
   scores=np.where(ahead&ok,4.,scores)
  scores=np.where(first&ok,3.,scores)
  # Stable order under ties. In the two-source parity control the
  # supplemental tier precedes the paired chemistry tier.
  if u is combine:
   n=ids.shape[1]
   priority=np.where(tr>0,tr,n+old)
   perm=np.argsort(priority,axis=1,kind='stable')
   j=live.take(perm,np.argsort(-live.take(scores,perm),axis=1,kind='stable'))
  else:j=np.argsort(-scores,axis=1,kind='stable')
  a=np.broadcast_to(np.arange(10)[None,:],(len(ids),10))
  occupied=c['covered'][:,:10]
  z=np.where(occupied,live.take(j,occupied.cumsum(1)-1),a)
  live.insist((live.take(ids,z)>=0).all()and (live.take(scores,z)[occupied]>0).all(),'coverage adjustment')
  return z.astype('u1')
 return dict(blend=compact(combine),sequence=compact(temp+.005*ref),union=compact(mix),
   response=compact(adjusted),reversed=compact(.46*ref+.10*strict+.44*temp*(1.15-.47*signed)),
   sparing=compact(.35*ref+.11*spare+.10*strict+.44*temp*(.68+.47*signed)),
   concordance=compact(mix+.1*temp*affirmed),rescue=compact(adjusted,True),
   resist=compact(.64*ref+.07*strict+.29*temp*(.60+.80*signed)),
   direct=np.broadcast_to(np.arange(10,dtype='u1')[None,:],p['refine'].shape))
def stronger(known,compatible,x,rates):
 live.insist(x['sparing'].shape==x['refine'].shape,'control shape')
 live.check_ids(x['sparing'],len(x['refine']),known)
 c,h,legacy=head.select(known,compatible,x,rates)
 bodies=prepare(compatible,x,c)
 form=live.ranked(c,'combined')
 observed=(x['supplement']>=0)
 p=x['priority'].astype('f8');r=x['response'].astype('f8')
 s=live.logistic(r-.69)
 u=p-p[:,:1]
 # Expected active breadth within the service's own aligned nominations, relative to the leader.
 mass=np.exp(u)*s*observed
 alternative=mass[:,1:].sum(1)
 wide=np.log1p(alternative)
 clear=(mass[:,0]-.65*wide).clip(-1.,1.)
 high=live.logistic(p[:,0]+np.log(20.))*observed[:,0]
 many=wide*high;focus=clear*high
 # Corroboration can be strong even if the chemical body and service do
 # not cover the same nominees. No matching requirement for breadth.
 head_score,boost=h
 top=legacy['joint'][1]
 qualified=(c['r']['supplement'][:,0]==1)*s[:,0]*high
 support=(c['r']['strict'][:,0]==1)&(c['r']['specific'][:,0]==1)
 challenge=(c['r']['supplement'][:,0]>0)&(c['r']['supplement'][:,0]<=3)
 more=qualified+support*challenge*high*.35
 rel=np.clip(many-.12,-.2,.95)
 shape=np.clip(focus-.14,-.75,.7)
 return c,bodies,(form,h,legacy,top,rel,shape,more)
RULES=('joint','joint_high','direction','pricing','breadth','peak','severity','reject','sensitive','convex','robust','linear','opposing')
def adjusted(fields):
 form,h,legacy,top,rel,shape,more=fields
 n=len(top)
 a,b=legacy['direction']
 z=np.zeros(n)
 return {
  'joint':(top,z+.86),'joint_high':(top,z+1.32),'direction':(b,z+.86),
  'pricing':(top+1.2*more,z+.86),'breadth':(top+1.2*more,.86+1.4*rel),
  'peak':(top+1.12*shape,.86-.85*shape),
  'severity':(top+.75*more,.91+1.15*rel-.65*shape),
  'reject':(top-.75*more,.91-1.15*rel+.65*shape),
  'sensitive':(top+.82*more+.35*b,.79+1.45*rel-.95*shape),
  'convex':(.74*top+.42*b,.86+.91*rel),
  'robust':(np.maximum(top,.58*b),.91+1.3*rel),
  'linear':(.61*top+.62*b,.8+1.12*rel-.45*shape),
  'opposing':(top+1.2*more,.86-1.4*rel)}
def layout(fields,score,cost):
 form,h=fields[:2]
 lead,tail=score
 ids,prices=form
 bids=prices.copy()
 bids[:,0]+=lead
 bids[:,:10]=np.minimum.accumulate(bids[:,:10],axis=1)
 bids[:,11:]-=tail[:,None]
 return front.price((ids,bids),h,cost)
def admit(order,body):
 mask=order<30
 return np.where(mask,live.take(body,mask.cumsum(1)-1),order).astype('u1')
def forecast(known,compatible,p,rates,*,mode='pricing',body='union',cost=-.5):
 live.insist(mode in RULES and body in BODY and np.isfinite(cost),'invalid rule')
 c,bodies,fields=stronger(known,compatible,p,rates)
 seq=admit(layout(fields,adjusted(fields)[mode],cost),bodies[body])
 return live.take(np.column_stack((c['ids'],c['queue'])),seq)

