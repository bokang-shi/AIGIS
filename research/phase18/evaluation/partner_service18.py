"""Experimental Independent Prediction from a fixed historical partner bank.

A chemistry query provides donor scores. The projection never consults other
queries, a study, an assessment roster or an observed benchmark outcome.
The scores below are for directional ranking, not calibrated probabilities.
"""
from pathlib import Path
import hashlib,json
import numpy as np

N=20429
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
GUARD='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
def check(valid,text):
 if not valid:raise ValueError(text)
def digest(path):
 with Path(path).open('rb')as file:return hashlib.file_digest(file,'sha256').hexdigest()
def take(x,k):return np.take_along_axis(x,k,axis=1)
def donor_credit(feat):
 # Features are direct normalized responses and weighted analogue evidence,
 # aggregated over historical ligands. No probability of a transfer edge is
 # assumed for a weak-only donor. An additional mass-only variant is a control.
 a=feat.astype('f')
 credit=a[:,:,0]**2
 smooth=a[:,:,1]**2
 specific=a[:,:,2]**2
 local=.48*credit+.31*specific+.21*smooth
 signed=.48*credit*a[:,:,4]+.31*specific*a[:,:,5]+.21*smooth*a[:,:,6]
 positive=(.25*local+.75*signed)*(.9+.20*a[:,:,16])
 return dict(mass=credit,mixed=local,positive=positive,equal=(credit>0).astype('f'))

def aggregate(ids,evidence,n,depth):
 # One key per (query, target). Fragments of a molecule are never submitted
 # as separate queries. Stable sorting gives a deterministic accession-order
 # fallback when the sparse partner scores are exactly equal.
 query=np.arange(n,dtype='i4')[:,None,None]
 score=evidence.ravel()
 valid=score>0
 key=(query*N+ids.astype('i4')).ravel()[valid]
 order=np.argsort(key,kind='stable')
 unique,first=np.unique(key[order],return_index=True)
 total=np.add.reduceat(score[valid][order].astype('f8'),first)
 where=unique//N
 i=np.lexsort((unique,-total,where))
 cnt=np.bincount(where,minlength=n)
 check(cnt.min()>=depth,'Insufficient donor proposals')
 rank=np.arange(len(i))-np.repeat(np.cumsum(cnt)-cnt,cnt)
 chosen=i[rank<depth].reshape(n,depth)
 return (unique[chosen]%N).astype('i2'),total[chosen].astype('f')

class PartnerBank:
 """Verified and immutable donor→unsupported partner lists, up to 256 each."""
 def __init__(self,folder,expected,bank_sha):
  folder=Path(folder)
  check(len(expected)==64 and digest(folder/'ready.json')==expected,'Partner receipt')
  meta=json.loads((folder/'ready.json').read_text(encoding='utf8'))
  check(meta['proof']['guard']==GUARD and meta['proof']['axis']==AXIS,'Guard or universe')
  check(meta['proof']['bank']==bank_sha,'Donor fit')
  path=folder/'partners.npz'
  check(digest(path)==meta['files']['partners.npz'],'Partner data')
  with np.load(path,allow_pickle=False)as z:
   check(str(z['bank'])==bank_sha and str(z['axis_sha256'])==AXIS,'Partner alignment')
   self.d=z['donors'].astype('i4');self.direct=z['group']==2
   check(np.array_equal(np.sort(self.d),np.flatnonzero(self.direct))and self.direct.shape==(N,),'Partner membership')
   self.index=np.full(N,-1,'i4');self.index[self.d]=np.arange(len(self.d))
   names=sorted(k[:-7]for k in z.files if k.endswith('_logits'))
   self.names=tuple(names);self.ids={};self.score={}
   for k in names:
    i=z[k];v=z[k+'_logits']
    check(i.shape==v.shape==(len(self.d),256)and i.dtype.kind=='i'and i.min()>=0 and i.max()<N,'Roster shape')
    check((np.diff(np.sort(i,axis=1),axis=1)>0).all()and not self.direct[i].any(),'Partner eligibility')
    check((np.diff(v.astype('f'),axis=1)<=0).all()and np.isfinite(v).all(),'Invalid ranking score')
    self.ids[k]=i;self.score[k]=v

 def eligible(self,chemical,features):
  z=np.asarray(chemical);v=np.asarray(features)
  check(z.ndim==2 and len(z)and z.shape[1]==24 and v.shape==(*z.shape,18),'Chemical shape')
  check(np.isfinite(v).all()and v.dtype.kind=='f'and v[:,:,:3].min()>=0,'Missing chemical scores')
  check(v[:,:,4:7].min()>=0 and v[:,:,4:7].max()<=1,'Chemical fractions')
  active=v[:,:,0]>0
  check(active.any(1).all()and z.dtype.kind in 'iu'and z[active].min()>=0 and z[active].max()<N,'Unknown donor')
  check(self.direct[z[active]].all(),'Donor mismatch')
  ordered=np.sort(np.where(active,z,-1),axis=1)
  check(((ordered[:,1:]<0)|(np.diff(ordered,axis=1)>0)).all(),'Repeated donor')
  return np.where(active,self.index[np.where(active,z,0)],0),donor_credit(v)

 def first(self,chemical,features,kind='positive'):
  q,w=self.eligible(chemical,features)
  return take(q,w[kind].argmax(1)[:,None])[:,0]

 def project(self,chemical,features,*,model='historical',source='positive',depth=32,budget=8,width=56,real=True):
  """Aggregate the best historical partners of the top historical donors."""
  check(1<=depth<=width<=256 and 1<=budget<=24,'Candidate depth')
  check(model in self.ids,'Unknown partner model')
  q,w=self.eligible(chemical,features)
  check(source in w,'Donor weight mode')
  y=w[source].astype('f')
  index=np.argsort(-y,axis=1,kind='stable')[:,:budget]
  target=take(q,index);mass=take(y,index).astype('f')
  mass/=mass.sum(1,keepdims=True).clip(.000001)
  result=np.empty((len(q),depth),'i2');value=np.empty_like(result,'f')
  for lo in range(0,len(q),256):
   j=slice(lo,lo+256)
   t=target[j]
   candidates=self.ids[model][t,:width]
   logits=self.score[model][t,:width].astype('f')
   # Tempered odds times rank decay. The absolute value affects competition
   # between donors only when they have their own learned logit estimates.
   factors=(1.+np.arange(width,dtype='f')[None,None,:])**(-.67)
   if real:
    relative=(logits-logits[:,:,:1]).clip(-8)
    strength=(1.+np.exp(-.55*logits[:,:,:1])).clip(1.,18.)
    factors=factors*np.exp(.26*relative)/strength
   weights=mass[j,:,None]*factors
   result[j],value[j]=aggregate(candidates,weights,len(t),depth)
  return result,value
