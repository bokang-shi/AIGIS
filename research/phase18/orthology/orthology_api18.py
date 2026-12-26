"""Label-free retrospective human–mammal proxy. NumPy for lookup, RDKit for raw packed queries."""
import hashlib
from pathlib import Path
from types import SimpleNamespace as State
import numpy as np
AGREEMENT='914c14002c18949dccf60610e4c0d044ade419a92a5285024291a0b3e237350b'
BASIS='bfdc83c7e96c3bd9b9667f2bdb1cddaff45b8f191e9aa9a2991b30370db3e6e1'
AXIS='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'

def _check(test,what):
 if not test:raise ValueError(what)

def _fields(path,signature,names):
 with path.open('rb') as f:
  dig=hashlib.sha256()
  for b in iter(lambda:f.read(1024*1024),b''):dig.update(b)
  _check(dig.hexdigest()==signature,'expected signed '+path.name)
  f.seek(0)
  with np.load(f,allow_pickle=False) as x:
   _check(str(x['axis'])==AXIS,'protein order')
   data={k:x[k] for k in names}
 for item in data.values():item.flags.writeable=False
 return data

def load(root,*,live=False):
 """Archive mode does not import RDKit. Live mode skips every archived development query."""
 p=Path(root)
 needed=['candidate','prior','counts','bounds']
 if live:needed+=['background_scores','background_pop']
 else:needed+=['arm','origin','bins','human','proxy']
 z=State(**_fields(p/'agreement.npz',AGREEMENT,needed),live=live)
 _check(z.candidate.shape==(84,) and np.all(np.diff(z.candidate)>0),'candidate identities')
 _check(z.prior.shape==(20429,) and ((z.prior[z.candidate]>0)&(z.prior[z.candidate]<50)).all(),'historical support')
 z.column=np.full(len(z.prior),-1,'i4');z.column[z.candidate]=np.arange(len(z.candidate));z.column.flags.writeable=False
 if live:
  from rdkit import DataStructs,__version__
  _check(__version__=='2024.03.4','canonical RDKit release')
  v=State(**_fields(p/'basis.npz',BASIS,['candidate','five','ref','start','weights','count']))
  _check(np.array_equal(v.candidate,z.candidate),'reference identities')
  _check(v.five.shape==(1982,5,256) and v.five.dtype==np.uint8,'packed vectors')
  _check(np.array_equal(v.start,np.cumsum(v.count)-v.count) and v.count.sum()==len(v.ref),'reference offsets')
  z.library=tuple([DataStructs.CreateFromBinaryText(k.tobytes()) for k in v.five[:,j]] for j in range(5))
  z.start,z.ref,z.weights=v.start,v.ref,v.weights
  bg=np.searchsorted(z.bounds,z.background_pop)
  z.sorted_bg=[np.sort(z.background_scores[bg==k],axis=0).T.copy() for k in range(10)]
  _check(np.array_equal(np.bincount(bg),z.counts),'historical calibration bins')
 else:
  _check(z.arm.shape==z.origin.shape==z.bins.shape==(47751,),'query roster')
  _check(z.human.shape==z.proxy.shape==(47751,84),'feature shape')
 return z

def _packet(z,h,m,bins):
 return State(candidate=z.candidate,column=z.column,denom=(z.counts[bins]+1).astype('i4'),human=h,proxy=m,bins=bins)

def lookup(z,index,*,arm=None,origin=None):
 """Select full mixed-roster row numbers. Optional identities guard against incorrect joins."""
 _check(not z.live,'load the lookup archive')
 ix=np.atleast_1d(np.asarray(index))
 _check(ix.ndim==1 and ix.dtype.kind in 'iu' and (ix>=0).all() and (ix<47751).all(),'integer row indices')
 for k,x in ((z.arm,arm),(z.origin,origin)):
  if x is not None:_check(np.array_equal(k[ix],np.atleast_1d(x)),'identity crosswalk')
 return _packet(z,z.human[ix],z.proxy[ix],z.bins[ix])

def predict(z,five):
 """Score packed query fingerprints without ligand identifiers, test labels or peer queries."""
 _check(z.live,'load live=True')
 from rdkit import DataStructs as ds
 x=np.asarray(five)
 if x.ndim==2:x=x[None]
 _check(x.dtype==np.uint8 and x.ndim==3 and x.shape[1:]==(5,256),'uint8[n,5,256] required')
 _check(np.any(x[:,0],axis=1).all(),'empty Morgan fingerprint')
 counts=np.unpackbits(x[:,0],axis=1).sum(1)
 bins=np.searchsorted(z.bounds,counts)
 stats=np.empty((len(x),len(z.start)),'f4')
 for i,row in enumerate(x):
  sim=np.zeros(len(z.library[0]),dtype='f8')
  for channel,bank,w in zip(row,z.library,z.weights):
   q=ds.CreateFromBinaryText(channel.tobytes())
   sim+=w*np.asarray(ds.BulkTanimotoSimilarity(q,bank))
  stats[i]=np.maximum.reduceat(sim[z.ref],z.start)
 tail=np.empty_like(stats,dtype='u2')
 for g in np.unique(bins):
  k=np.flatnonzero(bins==g)
  for j,s in enumerate(z.sorted_bg[g]):tail[k,j]=len(s)+1-np.searchsorted(s,stats[k,j],side='left')
 return _packet(z,tail[:,:84],tail[:,84:],bins)

def features(p,target=None):
 """Return eligibility and empirical upper tails. Smaller tails indicate stronger similarity."""
 if target is None:
  a=p.human;b=p.proxy;den=p.denom[:,None];mask=np.ones_like(a,bool)
 else:
  t=np.asarray(target)
  _check(t.ndim in (1,2) and t.dtype.kind in 'iu' and t.shape[0]==len(p.denom),'one row per query')
  _check((t>=0).all() and (t<20429).all(),'reviewed identities only')
  col=p.column[t];mask=col>=0
  ix=np.arange(len(t)).reshape((len(t),)+(1,)*(t.ndim-1))
  den=p.denom[ix]
  a=np.where(mask,p.human[ix,col.clip(0)],den)
  b=np.where(mask,p.proxy[ix,col.clip(0)],den)
 h=a.astype('f4')/den.astype('f4');m=b.astype('f4')/den.astype('f4')
 return dict(available=mask,human=h,proxy=m,agreement=np.maximum(h,m))

def rank(p,k=10,mode='agreement'):
 """Top k additional proposals within this 84-protein channel. Never edits a baseline."""
 _check(0<k<=len(p.candidate),'k outside calibrated bank')
 if mode=='agreement':
  score=np.maximum(p.human,p.proxy).astype('i4')*4096+p.human+p.proxy
 elif mode in ('human','proxy'):score=getattr(p,mode)
 else:raise ValueError('unknown evidence choice')
 return p.candidate[np.argsort(score,axis=1,kind='stable')[:,:k]]

