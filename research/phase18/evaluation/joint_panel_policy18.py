"""Finite-budget Joint Prediction policies over frozen model outputs.

All protein indices are zero-based reviewed IDs. Every operation uses only
the caller's independent predictions, eligible peer evidence and frozen
historical models. The caller supplies a fixed library or a one-way prior
reference, never assessment labels, years, assay IDs or membership flags.
"""
import numpy as np
from joint_panel_response18 import direct_only
ALTERNATIVES=('joint_direct','mixed_direct','head_safe','admit','review','wide_review','priority','expand',
              'series','series_protected','series_isolated','series_control','historical','novel_only','frequency_only',
              'rank_gain','recover','equilibrate')
def take(v,i):return np.take_along_axis(v,i,axis=1)
def need(x,s):
 if not x:raise ValueError(s)
def profile(orders,factors,power=.8):
 # Stable inverse-rank fusion on the union of the submitted ballots.
 total=sum(a.shape[1]for a in orders)
 voters=np.concatenate(orders,axis=1)
 coeff=np.concatenate([f/np.arange(1,o.shape[1]+1,dtype='f')**power for o,f in zip(orders,factors,strict=True)])
 n=len(voters);idx=np.arange(n)[:,None]
 rank=np.argsort(voters,axis=1,kind='stable')
 ordered=take(voters,rank)
 first=np.ones_like(ordered,bool);first[:,1:]=np.diff(ordered,axis=1)!=0
 group=first.cumsum(1)-1
 def reduce(value):
  a=np.zeros((n,total),'f')
  np.add.at(a,(idx,group),value)
  return a
 points=reduce(coeff[rank]);first_votes=reduce(np.isin(rank,np.cumsum([0]+[v.shape[1] for v in orders[:-1]])))
 pool=np.full((n,total),-1,'i4')
 row,col=np.nonzero(first);pool[row,group[row,col]]=ordered[row,col]
 points[pool<0]=-1.
 order=np.argsort(-points,axis=1,kind='stable')
 return take(pool,order),take(points,order),take(first_votes,order)
def direct_fusion(old,known,hint,amount=1.,fixed=False):
 # Combine the direct preferences without changing the count or location
 # of direct offers. Re-ranking cannot invent an unsupported receptor.
 direct=known[old]
 prior=take(old,np.argsort(~direct,axis=1,kind='stable'))
 n=len(old)
 votes=np.concatenate([prior,hint[:,:10]],axis=1)
 own=known[prior]*(1/np.arange(1.,11.)**.95)
 new=known[prior] if fixed else np.ones_like(own)
 prior_score=np.concatenate([own,amount*np.ones_like(new)/np.arange(1.,11.)**.95],axis=1)
 ix=votes[:,:,None]==votes[:,None,:]
 strength=(ix*prior_score[:,None,:]).sum(2)
 first=~np.tril(ix,-1).any(2)
 ok=known[votes]&first
 if fixed:ok[:,10:]=False
 assert np.all(ok.sum(1)>=direct.sum(1))
 chosen=take(votes,np.argsort(-np.where(ok,strength,-1.),axis=1,kind='stable'))
 out=np.where(direct,take(chosen,direct.cumsum(1).clip(1)-1),old)
 need(np.array_equal(known[out],direct),'Direct role changed')
 return out
def exchange(original,known,nominees,counts,*,location=7,fixed=False,head=2):
 # Candidate collisions are resolved before displacing any original.
 # In strict mode only existing unsupported slots can be occupied.
 n=len(original);rank=np.arange(10)[None,:]
 current=original.copy()
 for j in range(int(np.max(counts,initial=0))):
  free=~(nominees[:,:,None]==current[:,None,:]).any(2)&(nominees>=0)
  take_one=free.argmax(1);v=nominees[np.arange(n),take_one]
  update=(counts>j)&free.any(1)
  role=known[current];pref=role.cumsum(1);unseen=(~role).cumsum(1)
  slots=(rank>=head)&np.where(role,pref>1,unseen>1)
  if fixed:slots&=~role
  step=np.broadcast_to(location,(n,))[:,None]+j
  if fixed:slots&=rank>=step
  last=np.where(slots,rank,-1).max(1)
  update&=last>=0
  position=np.minimum(np.maximum(step[:,0],head),last)
  target=np.minimum(position,last)
  if fixed:
   target=np.where(slots,rank,10).min(1)
   last=target
  moving=update[:,None]&(rank>target[:,None])&(rank<=last[:,None])
  shifted=np.where(moving,np.roll(current,1,axis=1),current)
  changed=np.where(update[:,None]&(rank==target[:,None]),v[:,None],shifted)
  current=changed
  # Do not let a displaced incumbent return on a second admission.
  nominees=np.where((nominees[:,:,None]==original[:,None,:]).any(2),-1,nominees)
 if fixed:
  role0=known[original]
  need(np.array_equal(role0,known[current])and np.array_equal(original[role0],current[role0]),'Direct slot modified')
 return current
def choose(sure,early,known,direct,novel,peers,similarity):
 n=len(early)
 if not n:return {}
 def active(v):return known[v]
 for v in (sure,early):
  need(v.shape==(n,10)and(v>=0).all()and(v<len(known)).all(),'Malformed anchor')
  need((np.diff(np.sort(v,axis=1),axis=1)>0).all(),'Duplicate anchor')
 hint,quality,heads=profile([direct[k]for k in ('joint','measured','credit','calibrated','specific','list')],
       [1.,.63,.58,.48,.36,.44])
 hint=hint[:,:12]
 need((hint>=0).all()and known[hint].all(),'Missing known candidates')
 unfamiliar,consensus,leaders=profile([novel[k]for k in ('transport','counter','retained','frequency_free','distinct','overlap')],
       [1.,.74,.47,.46,.77,.56])
 unfamiliar=unfamiliar[:,:12]
 need((unfamiliar>=0).all()and not known[unfamiliar].any(),'Unsupported candidates overlap direct bank')
 w=(np.maximum(np.where(peers>=0,similarity,0.)-.33,0.)/.32)**2
 effective=w.sum(1)**2/np.maximum((w*w).sum(1),1.e-9)
 peer=np.minimum(1.,np.sqrt(w.sum(1)/1.8))
 evidence=peer>0.
 coherent=(peer>.45)&(effective>1.30)
 # A calibrated direct logit, conditional activity and agreement determine
 # whether to favour earlier transfer. No prevalence of the panel is known.
 strength=direct['joint_gate'][:,3];sign=direct['joint_gate'][:,4]
 reliable=(strength>.05)&(sign>-.45)&(heads[:,0]>=3)
 assured=(strength>1.1)&(sign>.05)&(heads[:,0]>=4)
 lead=~active(early[:,0])
 room=(~active(early)).sum(1)
 allow=lead|((~active(early[:,:3])).any(1)&(room>=2))
 choose_early=allow&~reliable
 flexible=np.where(choose_early[:,None],early,sure)
 # Conservative and full competitive options keep their own identities.
 board=direct_fusion(flexible,known,hint,.74)
 locked=direct_fusion(sure,known,hint,.81,True)
 strong=direct_only(flexible,known,direct['measured'])
 robust=direct_fusion(sure,known,hint,1.26)
 stringent=direct_fusion(early,known,hint,.74)
 confident=np.where(reliable[:,None],strong,board)
 winner0=novel['transport_gate'][:,0]
 gap=novel['transport_gate'][:,1]
 unique=(leaders[:,0]>=3)|((leaders[:,0]>=2)&(consensus[:,0]-consensus[:,1]>.70))
 shifted=(leaders[:,0]>=2)&(gap>.32)&(winner0> -6.5)
 fresh=(leaders[:,0]>=2)&(novel['distinct_gate'][:,1]>.028)
 affirmative=coherent&(unique|shifted|fresh)
 careful=affirmative&~assured
 b=(evidence&~assured).astype('i4')
 first=careful.astype('i4')
 second=first+((~reliable)&unique&coherent).astype('i4')
 mature=(affirmative&unique&(gap>.66)&~reliable)&(winner0> -4.8)
 at=np.where(mature,2,np.where(affirmative&~reliable,5,8))
 # Preserve the baseline per row in the absence of chemical voters.
 out={
  'joint_direct':direct_only(sure,known,direct['joint']),
  'mixed_direct':robust,'head_safe':locked,
  'admit':exchange(robust,known,unfamiliar,first,location=8,fixed=True),
  'review':exchange(robust,known,unfamiliar,first,location=8),
  'wide_review':exchange(stringent,known,unfamiliar,b,location=7),
  'priority':exchange(stringent,known,unfamiliar,second,location=at),
  'expand':exchange(stringent,known,unfamiliar,b+(coherent&~reliable).astype('i4'),location=5),
  'series':exchange(board,known,unfamiliar,second,location=at),
  'series_protected':exchange(board,known,unfamiliar,first,location=6,fixed=True),
  'series_isolated':exchange(board,known,novel['frequency_free'],second,location=at),
  'series_control':direct_fusion(flexible,known,direct['self'],.74),
  'historical':exchange(board,known,novel['original'],second,location=at),
  'novel_only':exchange(early,known,unfamiliar,second,location=at),
  'frequency_only':exchange(board,known,novel['distinct'],second,location=at),
  'rank_gain':board,
  'recover':exchange(confident,known,unfamiliar,b+first,location=6),
  'equilibrate':exchange(confident,known,unfamiliar,first,location=np.where(unique&~reliable,3,7))}
 assert tuple(out)==ALTERNATIVES
 for k,v in out.items():
  anchor=early if k in ('priority','expand','wide_review','novel_only')else sure
  v[~evidence]=anchor[~evidence]
  need((v>=0).all()and(v<len(known)).all()and(np.diff(np.sort(v,axis=1),axis=1)>0).all(),'Invalid competitive order')
 return out
def allocate(sure,early,known,direct,novel,peers,similarity,batch=512):
 if len(sure)==0:raise ValueError('Empty library')
 result={}
 for first in range(0,len(sure),batch):
  ix=slice(first,first+batch)
  sub={k:v[ix]for k,v in direct.items()};extra={k:v[ix]for k,v in novel.items()}
  decisions=choose(sure[ix],early[ix],known,sub,extra,peers[ix],similarity[ix])
  for k,v in decisions.items():result.setdefault(k,[]).append(v.astype('i2'))
 return {k:np.concatenate(v)for k,v in result.items()}
