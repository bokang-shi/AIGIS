"""Dated semantic profiles and historical molecular views. No late outcomes."""
from citation_bank18 import *
import torch
from functools import lru_cache
from scipy.sparse.csgraph import connected_components
VOCAB=65521+32768
MAXLEN=96
NEAR=8
EMBED=1280
FPINS={'offaxis':'f3c64a0ad20fba1acfba035f4da6ec876a818780eb63c991b0ec28aaefd9905f',
       'supported_late':'1961634b30745257e62eb27be3a2ea7f5473de07516784c223355177c133489b'}
def identity():
 return {p:sha(HERE/p) for p in ['CITATION_PLAN.md','citation_bank18.py','citation_sources18.json','linked_bank18.py',
    'linked_sources18.json','horizon_sources18.json','lexical_data18.py','lexical_net18.py','LEXICAL_PROTOCOL.md']}
def pack(t,kind,device='cuda'):
 return torch.as_tensor(np.ascontiguousarray(t),dtype=kind,device=device)
def compact(d):
 # Inverse document frequency is always local to the snapshot. Raw topic
 # identities are stable across archives. Co-citation and words use separate
 # hash ranges. Restrict references to limited historical co-citations.
 total=None
 for key,w in zip(VIEWS,[.33,.14,.14,.31,.18]):
  z=tfidf(language(d,key))*w
  total=z if total is None else total+z
 ref=d.raw['pmid'];cix=np.full(len(d.raw['acc']),-1,'i4')
 i=np.flatnonzero(d.valid);cix[d.ids[i]]=i
 q=np.repeat(cix,np.diff(d.raw['pmid_start']));ok=q>=0
 _,j,n=np.unique(ref[ok],return_inverse=True,return_counts=True)
 n=n[j.ravel()];retain=(n>=2)&(n<=48)
 idx=(ref[ok][retain].astype('i8')*1000457+8351)%32768
 z=sparse.csr_matrix((np.ones(len(idx),'f'),(q[ok][retain],idx)),shape=(N,32768))
 words=sparse.hstack([total,.17*tfidf(z)],format='csr')
 words.eliminate_zeros();words.sort_indices()
 # Keep the most informative distinct terms and normalise the mass.
 x=np.zeros((N,MAXLEN),'i4');v=np.zeros_like(x,'f')
 for r in np.flatnonzero(d.valid):
  a,b=words.indptr[r:r+2]
  keep=np.argsort(-words.data[a:b],kind='stable')[:MAXLEN]+a
  x[r,:len(keep)]=words.indices[keep]
  v[r,:len(keep)]=words.data[keep]
 v=normal(v)
 assert np.isfinite(v).all()and (v[~d.valid]==0).all()
 return x,v
@lru_cache(None)
def raw():
 f=A/'full/esm.npy';m=D/'molecule.npy';assert sha(f)==LANG and sha(m)==DENSE
 return np.load(f,mmap_mode='r'),np.load(m,mmap_mode='r')
@lru_cache(None)
def standard():
 a,b=raw();h=data(DAYS[0])
 use=h.measured[h.valid[h.measured]]
 def norm0(x):return x.mean(0,dtype='d').astype('f'),x.std(0,dtype='d').astype('f').clip(.045)
 mean,sd=norm0(a[use,2])
 u,v=norm0(b[h.earlier['donors']])
 return mean,sd,u,v
def history(k):
 date=k if k in DAYS else LAST
 if k in DAYS:
  p=foundation(k+'/episodes','queries')
  origin=p['queries'];x=raw()[1][origin];key=k+'/molecular'
 else:
  path=I/'evaluation'/(k+'_features.npz')
  assert sha(path)==FPINS[k]
  x=read(path,'molecule')['molecule'];origin=np.arange(len(x));key=LAST+'/'+k
 v=foundation(key,'origin','ids','x')
 assert np.array_equal(v['origin'],origin)
 z=v['x'][:,:NEAR].astype('f')
 w=np.array([.3,.3,.3,5,5,5,5,3,5,5,5,5,5,10,1,1,10,1,10,1,15,1,3,1,2],'f')
 mean,sd,u,a=standard()
 x=((x.astype('f')-u)/a).clip(-6.,6.)
 assert np.isfinite(x).all()and np.isfinite(z).all()
 return origin,x,v['ids'][:,:NEAR],z*w
def seq_source(training=True):
 e=raw()[0];mu,var=standard()[:2]
 z=(e[:,2].astype('f')-mu)/var
 return pack(z.clip(-6.,6.),torch.float16)
def groups(z):
 m=len(z['queries']);i,j=z['papers'].T
 j=m+np.unique(j,return_inverse=True)[1].ravel()
 size=int(j.max())+1
 c=sparse.csr_matrix((np.ones(len(j),'i4'),(i,j)),shape=(size,size))
 g=connected_components(c,directed=False)[1][:m]
 return np.bincount(g)[g]
def episode(k,sequence,train):
 date=k if k in DAYS else LAST
 d=data(date);ids,weights=compact(d)
 origin,x,t,x0=history(k)
 assert not d.earlier['risk'][t].any()and (t>=0).all()
 if train:
  assert k in DAYS
  z=foundation(k+'/episodes')
  assert np.array_equal(origin,z['queries'])
  g=groups(z);tp=z['receptor'];valid=d.valid[tp]
  # Include missing-profile donor indices so these are retained with a
  # neutral offset. A missing outcome profile cannot supervise alignment.
  axis=np.union1d(d.measured,tp[valid])
  q=z['pair'][valid];j=tp[valid];y=z['sign'][valid]
  novel=d.earlier['risk'][j]
  count=np.bincount(q,minlength=len(origin))[q]
  atten=(g[q]**(-.5)/np.sqrt(count)).astype('f');atten/=atten.mean()
  ix=pack(q,torch.long);receivers=np.searchsorted(axis,j)
  t_id=pack(receivers,torch.long)
  known=torch.zeros((len(origin),len(axis)),dtype=torch.bool,device=ix.device)
  known[ix,t_id]=True
  assert known.sum().item()==len(ix)
  objective=SimpleNamespace(known=known,q=ix,i=t_id,y=pack(y,torch.float32),
     w=pack(atten,torch.float32),novel=pack(np.flatnonzero(novel),torch.long),
     split=dict(total=len(tp),pairs=int(valid.sum()),active=int((y>0).sum()),weak=int((y==0).sum()),
       new=int(novel.sum()),first=int(z['first'].min()),last=int(z['first'].max()),receptors=len(axis)))
 else:
  axis=np.arange(N);objective=None
 idx=np.searchsorted(axis,t)
 assert np.array_equal(axis[idx],t)
 misplaced=shuffle(d)[axis]
 assert np.array_equal(d.valid[misplaced],d.valid[axis])
 def tokens(idx):
  return pack(ids[idx],torch.int32),pack(weights[idx],torch.float16)
 i=pack(axis,torch.long)
 return SimpleNamespace(panel=k,axis=axis,origin=origin,mask=pack(d.valid[axis],torch.bool),
    sequence=sequence if not train else sequence[i],words=tokens(axis),wrong=tokens(misplaced),
    risk=pack(d.earlier['risk'][axis],torch.bool),m=pack(x,torch.float16),ids=pack(idx,torch.long),
    x=pack(x0,torch.float16),objective=objective)
