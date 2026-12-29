"""Retrieve signed preference pairs instead of single neighbours under double exclusion."""
from types import SimpleNamespace as NS
import numpy as np
from base20 import disjoint,cut,digest
DCH=('drug_fp','drug_graph','drug_graph0','drug_middle','drug_end')
PCH=('prot_local','prot_esm','prot_protbert','pair_tr','pair_quad','pair_position','pair_curvature',
     'bio_domain','bio_molecular','bio_pathway','bio_physical','bio_region','bio_cavity','bio_placebo')
# All downstream operations on a pair are symmetric until an explicit signed difference.
WIDTH=12
DF=7
PF=15
FORMATS=('aligned','reassigned','sequence','placebo')
def axis(z,key,bank,q):
 a,f=np.unique(z[key][bank],return_inverse=True)
 b,g=np.unique(z[key][q],return_inverse=True)
 return a,b,f.ravel(),g.ravel()
def normalized(a,fields,query,bank):
 x=np.stack([a[k][np.ix_(query,bank)]for k in fields],2)
 y=(x-x.mean(1,keepdims=True))/np.maximum(1.e-5,x.std(1,keepdims=True))
 return np.asarray(y.clip(-4.,9.)*.32,dtype='f')
def duel(g,sign,rng):
 count=np.bincount(g);hits=np.bincount(g,weights=sign)
 use=np.flatnonzero((hits>0)&(hits<count))
 triples=[]
 for j in use:
  take=np.flatnonzero(g==j)
  pos=take[sign[take]];neg=take[~sign[take]]
  n=len(pos)*len(neg)
  # A broad screen is allowed more than one contrast but a bounded number.
  sample=rng.choice(n,min(n,12),replace=False)
  triples.append(np.column_stack([pos[sample//len(neg)],neg[sample%len(neg)]]))
 assert triples
 pairs=np.vstack(triples);u,v=pairs.T
 assert (g[u]==g[v]).all()and sign[u].all()and not sign[v].any()
 inv=np.unique(g[u],return_inverse=True)[1].ravel()
 flip=rng.choice([-1.,1.],len(use)).astype('f')[inv]
 assert len(u)>=WIDTH
 return NS(positive=u,negative=v,flip=flip,noise=rng.uniform(-1.e-6,1.e-6,len(u)).astype('f'),n=len(use),seal=digest(pairs))
def feature(u,v,style):
 seq=v[:,:,:3].mean(2)
 chem=.50*u[:,:,0]+.50*u[:,:,1:].mean(2)
 d=np.concatenate([u,chem[:,:,None],u.max(2,keepdims=True)],2)
 if style=='sequence':
  pr=np.zeros(v.shape[:2]+(13,),'f')
  pr[:,:,:3]=v[:,:,:3]
  protein=seq
 else:
  pr=v[:,:,:13].copy()
  if style=='placebo':pr[:,:,12]=v[:,:,13]
  protein=.53*seq+.19*pr[:,:,3:7].mean(2)+.28*pr[:,:,7:].mean(2)
 p=np.concatenate([pr,protein[:,:,None],pr.max(2,keepdims=True)],2)
 assert p.shape[-1]==PF and d.shape[-1]==DF
 return d,p
def gather(duels,target,anchor,other,receiver,pair):
 ap,an=duels.positive,duels.negative
 n=len(target)
 ref=other[ap];pos=receiver[ap];neg=receiver[an]
 assert (other[an]==ref).all()
 result=np.empty((n,WIDTH,anchor.shape[2]+2*pair.shape[2]),'f')
 flips=np.empty((n,WIDTH),'f')
 for start in range(0,n,80):
  sl=slice(start,start+80)
  row=target[sl,0,None];col=target[sl,1,None]
  a=anchor[:,:, -2][row,ref]
  left=pair[:,:, -2][col,pos];right=pair[:,:, -2][col,neg]
  close=np.maximum(left,right);delta=np.abs(left-right)
  h=.52*a+.33*close+.15*delta
  # Signed orientation is never used to select a historical example.
  score=h+.15*np.minimum(a,close)+duels.noise
  take=np.argpartition(-score,WIDTH-1,axis=1)[:,:WIDTH]
  x=anchor[row,ref[take]]
  y=pair[col,pos[take]]
  z=pair[col,neg[take]]
  result[sl]=np.concatenate((x,.5*(y+z),y-z),2)
  flips[sl]=duels.flip[take]
 return result,flips
def local(a,z,b,q,seed):
 disjoint(z,b,q);rng=np.random.default_rng(seed)
 drug,drugq,i,ii=axis(z,'drug',b,q);prot,protq,j,jj=axis(z,'t',b,q)
 u=normalized(a,DCH,drugq,drug);v=normalized(a,PCH,protq,prot)
 y=z['y'][b].astype(bool)
 along=duel(i,y,rng);across=duel(j,y,rng)
 order=rng.permutation(len(prot));swap=np.arange(len(prot))
 swap[order]=np.roll(order,1)
 assert (swap[j]!=j).all()
 out={}
 for mode in FORMATS:
  k=swap[j]if mode=='reassigned'else j
  d,p=feature(u,v,mode)
  drug_side,flip_p=gather(along,np.column_stack((ii,jj)),d,i,k,p)
  prot_side,flip_d=gather(across,np.column_stack((jj,ii)),p,k,i,d)
  out[mode]=(drug_side,prot_side)
  if mode=='aligned':
   cp=drug_side.copy();cd=prot_side.copy()
   cp[:,:,-PF:]*=flip_p[:,:,None];cd[:,:,-DF:]*=flip_d[:,:,None]
   out['random']=(cp,cd)
 return out,dict(eligible=len(b),receivers=len(q),bank=digest(b),queries=digest(q),labels=digest(y),drug=along.seal,
                 receptor=across.seal,mixed_drugs=along.n,mixed_proteins=across.n,assignment=digest(swap))
def design(a,z,i,j,cell,sd):
 r=np.r_[i,j];where=np.full(len(z['y']),-1,'i4');where[r]=np.arange(len(r))
 outputs={};audit={}
 roles=np.unique(z['fold'][i]).tolist()
 assert len(roles)==9
 for role in roles+[cell]:
  if role==cell:b,q=i,j
  else:
   train,held=cut(z['fold'][i],role)
   b,q=i[train],i[held]
  assert not np.intersect1d(b,j).size
  cols,audit[str(role)]=local(a,z,b,q,int(sd)*4711+int(cell)*811+int(role)*43)
  for mode,pair in cols.items():
   if mode not in outputs:outputs[mode]=tuple(np.full((len(r),*m.shape[1:]),np.nan,'f')for m in pair)
   for current,y in zip(outputs[mode],pair,strict=True):
    assert np.isnan(current[where[q]]).all()
    current[where[q]]=y
 assert all(np.isfinite(x).all()for p in outputs.values()for x in p)
 return outputs,audit
