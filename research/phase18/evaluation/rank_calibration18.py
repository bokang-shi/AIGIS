"""List-level competition between supported and 184-way discovery signals.

Inference consumes frozen ranks and logits for one query or an arbitrary
batch. It cannot inspect folds or outcomes. "Supported" means eligible in
the current historical mask. All ten positions remain globally competitive.
"""
import numpy as np
def take(x,j):return np.take_along_axis(x,j,axis=1)
def sort(ids,a):
 ix=np.argsort(-a,axis=1,kind='stable')[:,:10]
 return take(ids,ix),take(a,ix)
def evidence(x,weak=0.):
 """Smooth probability of reporting an active pair, without forcing sign."""
 a=np.where(np.isfinite(x),x,0.)
 r,b,c=np.moveaxis(a[:,:,:3],2,0)
 logp=lambda z:-np.logaddexp(0.,-z)
 return np.where(np.isfinite(x[:,:,0]),np.exp(.55*logp(c)+.45*logp(r)+(.45+weak)*logp(b)),-1.)
def conditional(x):
 return np.exp(-np.logaddexp(0.,np.where(np.isfinite(x[:,:,1]),-x[:,:,1],0.)))
def support(x,codes,reference):
 return np.where(reference[:,:,None]==codes[:,None,:],x[:,None,:],0.).max(2)
def restore(known,anchor,candidates):
 d=known[anchor];order=np.argsort(~d,axis=1,kind='stable')
 old=take(anchor,order)
 keep=d.sum(1)
 j=np.arange(10)[None,:]
 outsiders=~(candidates[:,:,None]==anchor[:,None,:]).any(2)
 pos=np.argsort(~outsiders,axis=1,kind='stable')
 fresh=take(candidates,pos)
 out=np.where(j<keep[:,None],old,take(fresh,(j-keep[:,None]).clip(0)))
 if not known[out].all()or np.any(np.diff(np.sort(out,axis=1),axis=1)==0):raise ValueError('Direct recovery failed')
 return out
def splice(direct,transfer,score_d,score_t,minimum=0,maximum=10):
 """Monotone competition. Preserve both within-role orders and anchor count."""
 n=len(direct);a=np.maximum.accumulate(score_d[:,::-1],1)[:,::-1]
 b=np.maximum.accumulate(score_t[:,::-1],1)[:,::-1]
 j=np.arange(10)[None,:]
 cutoff=np.broadcast_to(maximum,n)[:,None];floor=np.broadcast_to(minimum,n)[:,None]
 if not np.all((floor>=0)&(cutoff>=floor)&(cutoff<=10)):raise ValueError('Role budget')
 merit=np.concatenate([b,np.where(j<cutoff,a,-1.)],axis=1)
 chosen=np.argsort(-merit,axis=1,kind='stable')[:,:10]>=10
 lack=np.maximum(0,floor-chosen.sum(1,keepdims=True))
 chosen|=np.cumsum((~chosen)[:,::-1],axis=1)[:,::-1]<=lack
 return np.where(chosen,take(direct,(chosen.cumsum(1)-1).clip(0)),take(transfer,((~chosen).cumsum(1)-1).clip(0)))
def rank_vote(ids,order,known):
 agree=(ids[:,:,None]==order[:,None,:])&~known[order][:,None,:]
 ordinal=(~known[order]).cumsum(1)
 return (agree/np.maximum(1.,ordinal[:,None,:])**1.42).sum(2)
def direct_votes(direct_ids,direct_logits,anchor,known):
 ok=np.isfinite(direct_logits).all(2)
 if not np.array_equal(ok,np.isfinite(direct_logits).any(2))or not np.all(ok.sum(1)>=10):raise ValueError('Direct scores')
 if not known[direct_ids[ok]].all():raise ValueError('Role error')
 u=evidence(direct_logits)
 head,score=sort(direct_ids,u)
 locked=restore(known,anchor,head)
 locked_credit=support(u,direct_ids,locked)
 return head,score,locked,locked_credit
def protected(known,reference,proposed):
 mask=known[reference]
 return np.where(mask,reference,take(proposed,((~mask).cumsum(1)-1).clip(0)))
def check(known,ids,score,expected):
 if known.shape!=(20429,)or known.dtype!=bool:raise ValueError('Membership')
 if ids.ndim!=2 or ids.shape[1]!=184 or score.shape!=(*ids.shape,4):raise ValueError('Wide field size')
 valid=ids>=0
 if ids.min()<-1 or ids.max()>=len(known)or known[ids[valid]].any()or not valid[:,:160].all():raise ValueError('Roster')
 if not np.array_equal(np.isfinite(score).all(2),valid):raise ValueError('Wide signal')
 if expected.shape!=(len(ids),10)or expected.min()<0 or expected.max()>=len(known):raise ValueError('Reference')
def crossed(known,anchors,direct_ids,direct_logits,ids,raw,normalized):
 p=anchors['prior'];check(known,ids,raw,p)
 valid=ids>=0
 d,ds,f,fs=direct_votes(direct_ids,direct_logits,p,known)
 missing=known[p].sum(1)
 r,b,c,l=np.moveaxis(np.where(valid[:,:,None],normalized,0.),2,0)
 vote=.36*rank_vote(ids,p,known)+.30*rank_vote(ids,anchors['depth'],known)+.16*rank_vote(ids,anchors['narrow'],known)
 vote+=.18*rank_vote(ids,anchors['large'],known)
 strength=.40*r+.60*c+.32*l
 prior=evidence(raw)
 relative=np.exp(-np.logaddexp(0.,-(strength/1.32-8.0)))
 combined=.50*prior+.50*relative
 # Anchor with prior twelve- and 184-candidate decisions. Shrink uncertain
 # cross-block probability estimates towards the operational rank votes.
 def combine(z,extra=.10,sign=0.):
  bonus=np.maximum(1.e-7,conditional(raw))**sign
  return np.where(valid,(z+extra*vote)*bonus,-1.)
 x,ss=sort(ids,combine(combined))
 y,sy=sort(ids,combine(combined,.035))
 h,sh=sort(ids,combine(conditional(raw)*combined,.12,.4))
 plain,sp=sort(ids,combine(np.zeros_like(prior),.10))
 out={'cross_rank':protected(known,p,x),'cross_vote':protected(known,p,plain)}
 k=np.arange(1.,11.)[None]
 for label,order,appeal in [('calibrated',x,ss),('open',y,sy),('guard',h,sh)]:
  a=.65*appeal+.035/k**1.5
  out['cross_'+label]=splice(f,order,fs,a,missing)
  out['free_'+label]=splice(d,order,ds,a)
  if label=='calibrated':
   out['cross_lean']=splice(f,order,fs,1.75*a,missing)
   out['cross_dual']=splice(f,order,fs,.55*a,missing)
   out['cross_head']=splice(f,order,fs,.23*vote.max(1)[:,None]/k**1.4,missing)
   out['cross_same']=splice(f,order,fs,a,missing,missing)
  elif label=='guard':
   constrained=restore(known,p,sort(direct_ids,evidence(direct_logits,.5))[0])
   sd=support(evidence(direct_logits,.5),direct_ids,constrained)
   out['cross_sign']=splice(constrained,order,sd,a,missing)
 for tag,q in out.items():
  if tag.startswith('cross_')and not np.all(~known[p]|(p[:,:,None]==q[:,None,:]).any(2)):
   raise ValueError('Direct member removed')
 return out
def interpolation(known,anchors,direct_ids,direct_logits,ids,models,corrected,quality):
 check(known,ids,models['rich'],corrected)
 p=corrected
 rich=models['rich'];bal=models['balanced'];omit=models['unoriented']
 d,ds,f,fs=direct_votes(direct_ids,direct_logits,p,known)
 missing=known[p].sum(1)
 original=take(quality,np.argsort(~known[p],axis=1,kind='stable'))
 # A rank-based fallback helps regularize weakly covered direct proteins.
 a=.68*fs+.32*original+.008/np.arange(1.,11.)[None]**1.55
 out={}
 for label,score,sign in [('pooled',.40*rich+.25*bal+.35*omit,0.),('single',rich,0.),
               ('guard',.40*rich+.25*bal+.35*omit,.65),('portable',models['portable'],0.)]:
  px=evidence(score,sign)
  top,rr=sort(ids,px)
  t=.010/np.arange(1.,11.)[None]**1.55+rr
  out['role_'+label]=protected(known,p,top)
  out['both_'+label]=splice(f,top,a,t,missing)
  out['reduce_'+label]=splice(f,top,a,t)
  if label=='pooled':
   out['both_fixed']=splice(f,top,a,t,missing,missing)
   out['both_conservative']=splice(f,top,a,.52*t,missing)
   out['both_discovery']=splice(f,top,a,1.95*t,missing)
   out['both_retained']=splice(f,top,a,t,np.minimum(2,missing))
   out['direct_refit']=splice(d,top,ds,t)
  if label=='single':
   # Baseline identity must match the previous full-cohort fit exactly.
   r,b,c,_=np.moveaxis(np.where(np.isfinite(score),score,0.),2,0)
   lp=lambda v:-np.logaddexp(0.,-v)
   raw=np.where(np.isfinite(score[:,:,0]),.55*lp(c)+.45*(lp(r)+lp(b)),-np.inf)
   exact,_=sort(ids,raw)
   out['baseline']=protected(known,anchors['prior'],exact)
 return out
