"""One mutually exclusive study holdout per historical query.
Remove EVERY ligand touching the withheld papers, even multi-paper ligands.
Then purge stereochemical, parent, neutral, radius-two and scaffold aliases.
"""
import numpy as np
from paths18 import *
REF='5652e48ba6cd87047bf4e4f02370447c325e4c73e22c8384ce07214e444775ff'
N=8;SEED=450391
def authority():
 root=R if LOCAL else R/'workstation'
 f=root/'publication/results/episodes/donors/reference.npz'
 assert sha(f)==REF
 z=read(f,'index','origin','doc','edges','scaffold','hfp','neutral','conn')
 assert len(z['index'])==238471 and len(z['origin'])==213310
 assert (np.diff(z['origin'])>0).all()
 n=len(z['index']);u=z['origin'];v=z['edges']
 assert np.all(np.bincount(v[:,0],minlength=n)[u]==1)
 assert np.all(z['doc'][v[:,0]][np.isin(v[:,0],u)]==v[np.isin(v[:,0],u),1])
 return z
def assignment(a):
 # Whole papers placed in decreasing size order, ties random. This needs
 # neither target identities nor labels. Largest imbalance is one query.
 ids,ix,c=np.unique(a['doc'][a['origin']],return_inverse=True,return_counts=True)
 rng=np.random.default_rng(SEED)
 ids=np.lexsort((rng.uniform(size=len(ids)),-c));bucket=np.zeros(N,int)
 out=np.empty_like(ids)
 for k in ids:
  j=bucket.argmin();out[k]=j;bucket[j]+=c[k]
 assert bucket.max()-bucket.min()<=1
 return out[ix.ravel()].astype('i1')
def isolate(a,query,verify=True):
 u=a['origin'][query];n=len(a['index'])
 if len(u)==0:return np.ones(n,bool),{}
 paper=np.isin(a['edges'][:,1],a['doc'][u]);ban=np.zeros(n,bool);ban[a['edges'][paper,0]]=True
 assert ban[u].all();audit={'paper':int(ban.sum())}
 for k in ('scaffold','hfp'):
  hit=np.isin(a[k],a[k][u]);audit[k]=int((hit&~ban).sum());ban|=hit
 keys=np.r_[a['neutral'][u],a['conn'][u]]
 alias=np.isin(a['neutral'],keys)|np.isin(a['conn'],keys)
 audit['alias']=int((alias&~ban).sum());ban|=alias
 if verify:
  # Set intersection recomputes every condition without membership of
  # the excluded arrays in the above order.
  good=~ban
  p=a['edges'][good[a['edges'][:,0]],1]
  assert not len(np.intersect1d(p,a['doc'][u]))
  for k in ('scaffold','hfp'):assert not len(np.intersect1d(a[k][good],a[k][u]))
  assert not len(np.intersect1d(keys,np.r_[a['neutral'][good],a['conn'][good]]))
  assert len(u)+int(good.sum())<=n
 audit['excluded']=int(ban.sum());assert audit['excluded']==sum(v for k,v in audit.items()if k!='excluded')
 return ~ban,audit
def construct():
 assert SCOPE=='publication'
 tag='offer_folds'
 if (J/(tag+'.json')).exists():verified(tag);return
 a=authority();u=a['origin'];split=assignment(a);rows=[];keep=[]
 for k in range(N):
  loc=np.flatnonzero(split==k)
  good,meta=isolate(a,loc)
  rows.append(dict(fold=k,queries=len(loc),papers=len(np.unique(a['doc'][u[loc]])),donors=int(good.sum()),**meta))
  keep.append(good);stamp(rows[-1])
 keep=np.stack(keep,0)
 assert (keep.mean(1)>.7).all() and not np.any(keep[split,u])
 p=O/'offer/partition.npz';save(p,fold=split,allowed=keep,origin=u,reference=REF)
 f=F/'offer/folds.tsv';table(f,rows)
 done(tag,[p,f],source=sha(Path(__file__)),reference=REF,seed=SEED,receipt=sha(p),n=N)
if __name__=='__main__':construct()
