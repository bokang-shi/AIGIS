"""Pure membership changes under a screened Joint Prediction library."""
import numpy as np
ANCHORS=('agreement','broad_spare')
SPONSOR='__peers_deadline'
def verify(value,msg):
 if not value:raise ValueError(msg)
def body(x,risk,shape):
 verify(x.shape==shape and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<len(risk),'Forecast indices')
 verify((np.diff(np.sort(x,axis=1),axis=1)>0).all(),'Duplicate proposal')
def context(order,risk,prior,library,ix,peer,weights):
 n=len(order);body(order,risk,(n,10));body(library,risk,(len(library),10))
 verify(len(risk)==20429 and risk.dtype==bool and prior.shape==risk.shape,'Role mask')
 verify(risk[library].all(),'Supported nominee in unfamiliar library')
 verify(ix.shape==(n,)and peer.shape==weights.shape==(n,12)and peer.min()>=-1 and peer.max()<len(library),'Prior references')
 used=(peer>=0)&(weights>.33)
 verify(not ((peer==ix[:,None])&used).any(),'Self nomination')
 ranked=np.sort(np.where(used,peer,-1),axis=1)
 verify(not ((np.diff(ranked,axis=1)==0)&(ranked[:,1:]>=0)).any(),'Duplicated reference')
 self_=(order[:,:,None]==library[ix,None,:3]).any(2)
 nmatch=np.zeros((n,10),'u1');q,k=np.nonzero(used)
 for low in range(0,len(q),16384):
  sl=slice(low,low+16384);i=q[sl];dest=peer[i,k[sl]]
  yes=(order[i,:,None]==library[dest,None,:3]).any(2)
  np.add.at(nmatch,i,yes.astype('u1'))
 memory=self_|(nmatch>=2)
 mask=risk[order]
 valid=used.sum(1)>=2
 tail=mask&(mask.cumsum(1)>2)&valid[:,None]
 return dict(tail=tail,shield=tail&~memory,priority=tail&~memory&(prior[order]==0.))
def eligible(base,proposed,risk):
 verify(proposed.ndim==2 and len(proposed)==len(base)and proposed.min()>=-1 and proposed.max()<len(risk),'Candidate format')
 ok=proposed>=0
 verify(risk[proposed[ok]].all(),'Forbidden role')
 return ok&~(proposed[:,:,None]==base[:,None,:]).any(2)
def replace(base,available,offers,accept,quota=1):
 candidate=base.copy();position=np.broadcast_to(np.arange(10),base.shape)
 remaining=available.copy();take=accept.copy()
 for _ in range(quota):
  first=take.argmax(1);last=np.max(np.where(remaining,position,-1),1)
  q=np.flatnonzero(take.any(1)&(last>=0))
  if not len(q):break
  chosen=offers[q,first[q]]
  candidate[q,last[q]]=chosen
  remaining[q,last[q]]=False
  take[q]&=offers[q]!=chosen[:,None]
 if quota>1:
  q=np.flatnonzero((candidate!=base).sum(1)==2)
  if len(q):
   ij=np.where(candidate[q]!=base[q])[1].reshape(len(q),2)
   candidate[q[:,None],ij]=candidate[q[:,None],ij[:,::-1]]
 return candidate
def decide(base,risk,prior,library,ix,peer,weights,offers):
 protect=context(base,risk,prior,library,ix,peer,weights)
 allowed={k:eligible(base,v,risk)for k,v in offers.items()}
 result={'base':base.copy()}
 for k,p in offers.items():
  a=allowed[k]
  for name,permitted in protect.items():
   result[k+'_'+name]=replace(base,permitted,p,a)
  if k!='molecule':
   match=np.zeros_like(a)
   for i in range(0,len(a),2048):
    sl=slice(i,i+2048)
    match[sl]=(p[sl,:,None]==offers['molecule'][sl,None]).any(2)
   result[k+'_corroborated']=replace(base,protect['priority'],p,a&match)
 hybrid=np.stack([offers['paired'],offers['family']],2).reshape(len(base),-1)
 permitted=eligible(base,hybrid,risk)
 result['pair_and_family']=replace(base,protect['priority'],hybrid,permitted,2)
 for k,v in result.items():
  verify(np.array_equal(v[~protect['tail']],base[~protect['tail']])and np.array_equal(risk[v],risk[base]),'Protected set changed')
  verify(((v!=base).sum(1)<=(2 if k=='pair_and_family'else 1)).all(),'Quota exceeded')
  verify((np.diff(np.sort(v,axis=1),axis=1)>0).all()and v.min()>=0,'Invalid admission')
 return result,protect

