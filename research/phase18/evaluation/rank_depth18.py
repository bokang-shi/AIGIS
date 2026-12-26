"""Per-compound, independent wide rescue for approved experimental receivers.

No scores or outcomes from another compound enter a decision. All historical
fields refer to the same donor filter as the incoming ten. The protected
rankings are generated upstream by the fixed models, not chemical labels.
"""
import numpy as np
from rank_depth_cues18 import take,cues
from rank_depth_probe18 import reweight,agreement,outer,keep_positions,candidate_count,raw_depth
from rank_guard18 import gather

SIZE=20429
VIEWS=('consensus','composite','relative_mixed')
PROTECTED=('report','sign','active','listwise','conditional','guarded','relative','relative_no_sign','relative_guarded')
_RANDOM=np.random.default_rng(781036).permutation(np.arange(12,160))[:10]

def check(test,why):
 if not test:raise ValueError(why)

def _valid(known,d,reference):
 n=len(d['corrected'])
 ids=d['ids']
 check(ids.shape==(n,184)and d['slot'].shape==(n,160),'Expected 160 receiver + 24 extra slots')
 check(ids.dtype.kind=='i'and (ids[:,:160]>=0).all()and ids.min()>=-1 and ids.max()<SIZE,'Slate index')
 check(not known[ids[ids>=0]].any(),'Direct identity in transfer slate')
 q=np.sort(ids,axis=1)
 check(((q[:,1:]<0)|(np.diff(q,axis=1)>0)).all(),'Duplicate slate')
 for k in ('positive','weak','score'):
  v=d[k]
  check(v.shape==ids.shape and np.isfinite(v).all()and v.min()>=0,'Donor evidence '+k)
 check(np.isfinite(d['slot']).all(),'Slot score')
 c=d['c'];u=d['union']
 check(u.shape==(n,2,12)and c.shape==(n,2,12,3)and np.isfinite(c).all()and c.min()>=0 and c.max()<=1,'Union features')
 check(d['corrected'].shape==(n,10),'Incoming top ten')
 a,b=d['top'],d['heads']
 check(a.ndim==b.ndim==3 and(a.shape[1],b.shape[1])in((2,6),(3,9))
        and a.shape[0]==b.shape[0]==n and a.shape[2]==b.shape[2]==10,'Wide ranking order')
 for key in ['corrected','union','top','heads']+(['narrow']if reference else []):
  z=d[key]
  check(z.dtype.kind in 'iu'and z.min()>=0 and z.max()<SIZE,'Index '+key)
  check((np.diff(np.sort(z.astype('i4'),axis=-1),axis=-1)>0).all(),'Duplicate '+key)
 check(known[u[:,0]].all()and not known[a].any(),'Incorrect role')
 check(np.array_equal(np.sort(u[:,1]),np.sort(ids[:,:12])),'Union transfer order')
 if reference:
  narrow=d['narrow'];check(narrow.shape==(n,10),'Narrow reference')
  check(np.all(known[narrow]|(narrow[:,:,None]==ids[:,None,:12]).any(2)),'Narrow reference coverage')
  check(np.all(known[b]==known[narrow][:,None,:]),'Protected positions')
  check(np.all((~known[b])|(b==narrow[:,None,:])),'Protected direct order')

def _choose(d,known,modes):
 base=d['corrected'];n=len(base)
 x=cues(d,known)
 z=reweight(x,'joint');signals=agreement(x,z)
 t,transfer=candidate_count(base,known,d['union'],d['c'])
 cutoff=np.maximum(1,np.where(transfer>.012,t.cumsum(1),0).max(1))
 enabled=x['transfer']<.18
 # The sign is the smoothed share of favourable *historical* evidence.
 # It is never a measured value of the query under assessment.
 sign=signals['sign'];position=signals['position']
 support=1.+.5*(signals['contact']>0)+.7*(sign>.55)
 value=.0035*(signals['agreement']+.15)**.40*support*(24./np.maximum(13,position))**.75
 value=np.where(z>=0,value,-1.)
 value*=np.where(x['transfer'][:,None]>.30,.10,np.where(x['transfer'][:,None]>.14,.4,1.))
 order=np.argsort(-value,axis=1,kind='stable')
 score=take(value,order);fresh=take(z,order)
 a,b,c=np.moveaxis(d['c'].reshape(n,24,3).astype('f'),2,0)
 index=d['union'].reshape(n,24)
 observed=gather(base,index,.8*a*b+.2*c,0.)
 conditional=gather(base,index,b,.5)
 direct=~t
 rank=np.arange(1.,11.)[None,:]
 risk=np.where(direct,1.3,1.)*observed*(.55+.7*conditional)+.030/(rank**1.12)
 fixed=(t&(t.cumsum(1)==1))|(direct&(direct.cumsum(1)==1))
 def place(lock,threshold):
  loss=np.where(fixed|(rank<=lock),10.,risk)
  weakest=np.argsort(loss,axis=1,kind='stable')
  enter=(score>take(loss,weakest)*threshold)&(rank<=4)&enabled[:,None]
  dropped=np.zeros_like(enter)
  np.put_along_axis(dropped,weakest,enter,axis=1)
  check(not np.any(dropped&fixed),'Role anchor')
  survivors=take(base,np.argsort(dropped,axis=1,kind='stable'))
  def apply(candidates):
   check(np.all(~enter|(candidates>=0)),'Offer coverage')
   return outer(survivors,np.where(enter,candidates,-1),(3,5,7,9))
  return apply
 offer=place(3,0.)
 out=dict(depth_four=offer(fresh),depth_confident=place(2,.40)(fresh),
     depth_protected=keep_positions(base,known,np.where(enabled[:,None],z,-1),cutoff,3))
 if 'narrow'in d:
  # No c, query labels or measured receptor identity choose a position here.
  out['depth_block_only']=keep_positions(d['narrow'],known,z,1,3)
 if modes:
  out.update(depth_raw=offer(d['ids'][:,12:22]),
       depth_chance=offer(d['ids'][:,_RANDOM]),
       depth_history=offer(raw_depth(d,'bioslot')),depth_votes=offer(reweight(x,'vote')))
  # A much stricter optional rule can decline uncorroborated promotions.
  use=(signals['contact']>0)&(signals['sign']>.55)&enabled[:,None]
  out['depth_selective']=keep_positions(base,known,np.where(use,z,-1),cutoff,3)
  for name in ('depth_chance','depth_raw','depth_history','depth_votes'):
   value=out[name]
   original=(value[:,:,None]==base[:,None,:]).any(2)
   alternative=(out['depth_four'][:,:,None]==base[:,None,:]).any(2)
   check(np.array_equal(original,alternative)and np.array_equal(value[original],out['depth_four'][alternative]),'Matched substitution')
 for name,z in out.items():
  check(z.shape==(n,10)and z.min()>=0 and z.max()<SIZE,'Invalid result '+name)
  check((np.diff(np.sort(z,axis=1),axis=1)>0).all(),'Repeated result '+name)
  source=d['narrow']if name=='depth_block_only'else base
  check(np.array_equal(z[:,0],source[:,0]),'Head retention')
  if name in ('depth_protected','depth_selective','depth_block_only'):
   check(np.array_equal(known[z],known[source])and np.array_equal(z[known[z]],source[known[source]]),'Direct retention')
 return out

def rescue(corrected,active_known,union_ids,c,ids,slot,positive,weak,score,
           transfer_top,protected_top,*,narrow=None,controls=False):
 """Build experimental wide top tens from a single compatible model bank.

 corrected is the corrected teacher [n,10]. active_known is the boolean
 support vector in reviewed order, union_ids [n,2,12] are direct and
 transfer nominees, c [n,2,12,3] gives report, conditional and recovery.
 ids [n,184] are 160 receiver and 24 additional alignment candidates with
 -1 padding on extras only. slot [n,160] is the receiver slot score.
 positive, weak and score [n,184] are historical donor-alignment features.
 transfer_top and protected_top contain [n,heads,10] rankings for all 184
 candidates in VIEWS and PROTECTED order. Use either the complete three
 and nine heads, or exactly their first two and six for matched controls.
 If supplied, narrow is the 12-candidate protected top ten on the same
 bank. No direct positions may differ between protected heads and narrow.
 """
 known=np.asarray(active_known)
 check(known.shape==(SIZE,)and known.dtype==bool,'Support vector')
 d=dict(corrected=corrected,union=union_ids,c=c,ids=ids,slot=slot,positive=positive,
         weak=weak,score=score,top=transfer_top,heads=protected_top)
 if narrow is not None:d['narrow']=narrow
 d={k:np.asarray(v)for k,v in d.items()}
 check(d['corrected'].ndim==2 and len(d['corrected'])>0,'Empty batch')
 n=len(d['corrected'])
 check(all(z.ndim and len(z)==n for z in d.values()),'Row alignment')
 out={}
 for lo in range(0,n,1024):
  sl=slice(lo,lo+1024)
  block={k:v[sl]for k,v in d.items()}
  _valid(known,block,narrow is not None)
  result=_choose(block,known,controls)
  if not out:out={k:np.empty((n,10),'i4')for k in result}
  for k,v in result.items():out[k][sl]=v
 return out
