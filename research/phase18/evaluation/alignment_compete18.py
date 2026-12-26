"""Query-only admission for competing evidence in an eligible late receiver.

All decisions use input evidence for one molecule, never its assay source,
cohort label or the scores of any other molecule. The same rules act on both
late panels. Candidate indices refer to a 20,429-member reviewed universe.
"""
import numpy as np
from partner_service18 import check,take,N
from alignment_runtime18 import decode
TAGS=('fixed','sure','explore','front','careful','anchor','transfer','balanced','active','selective','static','no_timeline',
   'no_contact','no_chemistry','recruit','conditional','orientation','scrambled','sign','without_sign',
   'existing_support','single_support','single_selective','strong_support','first_support','unfamiliar_only','direct_only')
def safe(z,n,k):
 z=np.asarray(z)
 check(z.shape==(n,k)and z.dtype.kind in 'iu'and z.min()>=0 and z.max()<N,'Bad candidate indices')
 check((np.diff(np.sort(z.astype('i4'),1),axis=1)>0).all(),'Repeated candidate')
def address(table,source,ids):
 table.fill(-1)
 index=np.arange(len(source))
 table[index[:,None],source]=np.arange(source.shape[1],dtype='i2')
 return table[index[:,None],ids]
def valid(ids,count):
 z=np.argsort(ids,axis=1,kind='stable')
 sort=take(ids,z)
 first=sort>=0
 first[:,1:]&=sort[:,1:]!=sort[:,:-1]
 good=np.zeros_like(first)
 np.put_along_axis(good,z,first,1)
 check((good.sum(1)>=count).all(),'Insufficient candidates')
 return good
def leader(ids,value,ok,k=10):
 order=np.argsort(-np.where(ok,value,-np.inf),axis=1,kind='stable')[:,:k]
 return take(ids,order)
def blend(known,transfer,choices):
 direct=take(known,(~choices).cumsum(1).clip(1,10)-1)
 unfamiliar=take(transfer,choices.cumsum(1).clip(1,10)-1)
 return np.where(choices,unfamiliar,direct)
def pattern(levels):
 bank=np.array([[0]*10,[0,0,0,0,0,0,0,1,0,0],[0,0,0,1,0,0,1,0,0,0],
   [0,1,0,1,0,1,0,0,1,0],[1,0,1,0,1,0,0,1,0,1],[1,1,0,1,0,1,0,1,0,1]],bool)
 return bank[levels]
def packed_history(raw,loc):
 present=loc>=0
 at=loc.clip(0)
 block=raw[np.arange(len(loc))[:,None],at]
 f=decode(block)
 r,a,b,k,s,z,w,t=np.moveaxis(f,-1,0)
 orient=.6*(.54*r+.46*a)+.72*np.arcsinh(k)
 null=.6*w+.72*np.arcsinh(t)
 return np.where(present,orient,0.),np.where(present,b,0.),np.where(present,null,0.)
def block(known,base,prior,sure,supported,sparing,single,single_safe,confidence,confidence_one,
          shared,timed,site,projection,fixed,closed,empirical,union,calibration,chemistry,
          relative,margin,shared_scores,timed_scores,methods):
 n=len(base)
 # In all cases a supported proposal belongs to the same response bank.
 # No target-specific offsets are used, other than historical priors that
 # were already used to generate the unaltered candidate lists.
 for a in (base,prior,sure,supported,sparing,single,single_safe):
  safe(a,n,10)
 for a in (supported,sparing,single,single_safe):check(known[a].all(),'Expected direct order')
 for a in (shared,timed,site,projection,fixed,closed,empirical,union[:,1]):
  safe(a,n,a.shape[1]);check(not known[a].any(),'Expected unsupported proposals')
 check(chemistry.shape==(n,24,18)and calibration.shape==(n,2,12,3),'Receiver input shapes')
 check(np.isfinite(chemistry).all()and np.isfinite(calibration).all(),'Finite receiver inputs')
 check(known[union[:,0]].all()and not known[union[:,1]].any(),'Risk-set order')
 check(len(known)==N and known.dtype==bool,'Support flags')
 for u in (confidence,confidence_one,relative,margin):
  check(u.shape==(n,)and np.isfinite(u).all(),'Invalid query evidence')
 evidence=shared_scores is not None
 if evidence:
  check(shared_scores.dtype==timed_scores.dtype==np.int8,'Use original quantized scores')
  check(shared_scores.shape==(*shared.shape,8)and timed_scores.shape==(*timed.shape,8),'Score order')
 else:
  check(timed_scores is None,'Missing paired alignment')
  check(not set(methods)&{'orientation','scrambled','sign','without_sign'},'Missing model')
 refs=[np.where(known[b],-1,b)for b in (base,prior,sure)]
 # Only current-query input rankings and a bounded number of candidates per
 # channel can enter the output. Repeated candidates still receive one vote
 # from every distinct path that actually nominated them.
 ids=np.column_stack([*refs,shared[:,:12],timed[:,:12],site[:,:12],projection[:,:12],empirical[:,:5],
                     union[:,1,:8],fixed[:,:5],closed[:,:4]]).astype('i4')
 good=valid(ids,10);table=np.empty((n,N+1),'i2')
 def relative_rank(z,rate=.6,mode='position'):
  pos=address(table,z,ids)
  if mode=='role':
   order=(z>=0).cumsum(1)-1
   rank=take(order,pos.clip(0));a=.86*rank+.14*pos
  else:a=pos
  return np.where(pos>=0,1./(1.+rate*np.maximum(a,0)),0.).astype('f')
 legacy,prev,conservative=[relative_rank(v,.75,'role')for v in refs]
 common=relative_rank(shared,.58);history=relative_rank(timed,.5)
 fixed0=relative_rank(fixed,.58);closed0=relative_rank(closed,.5)
 local=relative_rank(site,.36);global0=relative_rank(projection,.42)
 specific=relative_rank(empirical,.98)
 receipt=relative_rank(union[:,1],.64)
 confirm=ids==empirical[:,:1]
 anchored=(relative>.72)&(margin>1.1)
 supported_contact=(margin>.4)&(relative>.59)
 seen=(local>0)|(global0>0)
 # A very strong template and local site agreement can each corroborate
 # a transfer. A receptor appearing only via the historical prior lacks
 # this molecule-specific corroboration.
 e=confirm&(anchored[:,None]|(seen&supported_contact[:,None]))
 direct,transfer=(.5*calibration[:,:,:,0]*calibration[:,:,:,1]+.5*calibration[:,:,:,2]).max(2).T
 label=(transfer>.012)&~known[base[:,0]]
 gap=.72*confidence+.28*confidence_one
 close=chemistry[:,0,13]
 trusted=(gap>1.)|(direct>.14)|(close>.56)
 responsive=(gap<.55)&(direct<.115)&(close<.52)
 scarce=(gap<.025)&(direct<.075)&(close<.46)
 familiar=(gap>2.)|(direct>.32)|(close>.67)
 level=np.select([familiar,trusted,scarce,responsive],[1,2,5,4],default=3)
 contact_level=np.where(anchored&(direct<.22)&(gap<1.8),4,level)
 intensity=np.where(familiar,0,np.where(trusted,1,np.where(scarce,4,3)))
 gate=pattern(contact_level);cautious=pattern(intensity)
 # A control favors direct chemistry when other inputs are absent.
 chemfree=np.where(familiar,1,np.where(trusted,2,3))
 guard=np.where((anchored|label)&~trusted,4,chemfree)
 blind=pattern(guard)
 roles={'fixed':~known[base],'explore':~known[prior],'sure':~known[sure]}
 context=.43*prev+.36*legacy+.09*conservative+.10*receipt
 receptor=.17*local+.12*global0+.17*specific+.73*e
 joint=.84*common+.22*history+.21*np.minimum(common,history)
 utility=context+receptor+joint
 prior_control=context+receptor+.84*fixed0+.22*closed0+.21*np.minimum(fixed0,closed0)
 candidates=leader(ids,utility,good)
 # The first two unsupported roles can come from different sources. Scores
 # from the two correlated representations are not independent replications.
 variants={'static':prior_control,'no_timeline':context+receptor,'no_contact':context+joint,
     'no_chemistry':.17*local+.12*global0+.17*specific+joint,
     'recruit':utility+.28*receipt+.22*local,'conditional':context+receptor+.42*common+.74*history}
 if evidence:
  at=address(table,shared,ids);bt=address(table,timed,ids)
  ax,asign,anull=packed_history(shared_scores,at)
  bx,bsign,bnull=packed_history(timed_scores,bt)
  # Duplicate target and query pairs use the same compatibility function.
  # Different GEMM batches can change the least significant bits, hence
  # the explicit priority instead of double counting a repeated estimate.
  orient=np.where(at>=0,ax,bx);sign=np.where(at>=0,asign,bsign);null=np.where(at>=0,anull,bnull)
  outlier=np.tanh(orient/1.2);contrast=np.tanh(sign/.25)
  variants.update(orientation=utility+.56*np.tanh((orient+.33*sign)/1.2),
       scrambled=utility+.56*np.tanh(null/1.2),sign=utility+.56*outlier+.21*contrast,
       without_sign=utility+.56*outlier)
 out={}
 for k in methods:
  if k=='direct_only':z=supported
  elif k=='unfamiliar_only':z=candidates
  elif k in roles:
   # Preserve the complete incoming role allocation and identities.
   old={'fixed':base,'explore':prior,'sure':sure}[k];role=roles[k]
   z=np.where(role,old,take(supported,(~role).cumsum(1).clip(1,10)-1))
  else:
   seats={'active':pattern(np.maximum(level,3)),'front':gate,'careful':cautious,'anchor':blind,'transfer':~known[prior],
     'existing_support':~known[sure],'strong_support':pattern(np.minimum(level,3)),
     'first_support':pattern(np.where(level>=4,3,level))}.get(k,pattern(level))
   active={'selective':sparing,'single_support':single,'single_selective':single_safe}.get(k,supported)
   pool=leader(ids,variants[k],good)if k in variants else candidates
   if k=='front':pool=leader(ids,np.where(e,3.,utility),good)
   z=blend(active,pool,seats)
  out[k]=z.astype('i4')
  safe(z,n,10)
 return out

def compete(known,base,prior,sure,supported,sparing,single,single_safe,confidence,confidence_one,
            shared,timed,site,projection,fixed,closed,empirical,union,calibration,chemistry,
            relative,margin,shared_scores=None,timed_scores=None,methods=('balanced',),batch=384):
 methods=tuple(methods)
 check(set(methods)<=set(TAGS)and 0<len(methods)==len(set(methods)),'Unknown comparison')
 n=len(base)
 args=(base,prior,sure,supported,sparing,single,single_safe,confidence,confidence_one,
          shared,timed,site,projection,fixed,closed,empirical,union,calibration,chemistry,
          relative,margin,shared_scores,timed_scores)
 check(n>0 and 1<=batch<=768 and all(x is None or len(x)==n for x in args),'Row lengths')
 out={k:np.empty((n,10),'i4')for k in methods}
 for start in range(0,n,batch):
  j=slice(start,start+batch)
  y=block(known,*(x[j]if x is not None else None for x in args),methods)
  for k,v in y.items():out[k][j]=v
 return out
