"""Fixed-catalogue relation messages within one native candidate set.

Construct all historical edges before fitting the grouped development folds.
No development observations enter these graphs. The directed historical
rows represent an observed partner distribution with explicit shrinkage.
The structural and functional rows retain their original affinity scale.
"""
from bench import *
from series_paths18 import digest
from scipy.sparse import csr_matrix
from scipy.special import softmax
from collections import OrderedDict
import gc
BIOLOGY=(Path(os.environ['BIO'])/'inputs'if ON_CX3 else OUT)/'biology.npz'
BIO_SHA='5bad6af12d4965073929c858e9571dfa5f0401496032dd3c948118ae2d5524cf'
REMAP_SEED=738165
HIST=('assayed','aa','aw','wa','ww')
MOL=('structural','function','network')
ALL_REL=HIST+MOL
CTX=('leader','inbound','outbound','strongest','molecule','overlap','inclusion','breadth')
BASIC=('history','history_sign','history_discordance','peer_gap','top_width','peak','other_mean','other_peak','concentration','molecule_gap')
def history(events):
 eligible=events['eligible']
 i=events['identity'].astype('i8');paper=events['doc'].astype('i8')
 target=events['target'].astype('i4');y=events['sign'];ep=events['endpoint']
 assert np.all((paper>=0)&(paper<30000))and np.all((ep==0)|(ep==1))and np.all(eligible[target])
 # Per ligand x paper x endpoint. Repeated rows were collapsed by the
 # registration, contradictory labels contribute exposure only.
 keys,ix=np.unique((i*30000+paper)*2+ep,return_inverse=True)
 ix=ix.ravel();docs=keys//2%30000
 degree=np.bincount(ix)
 doc_n=np.bincount(docs)
 discount=(1.+doc_n[docs]/24.)**(-.5)
 assert np.isin(y,(-1,0,1)).all()
 def incidence(mask):
  z=csr_matrix((np.ones(mask.sum(),'f'),(ix[mask],target[mask])),shape=(len(keys),TGT))
  assert z.nnz==int(mask.sum())and z.data.max()==1.
  return z
 any0=incidence(np.ones(len(y),bool));a=incidence(y==1);w=incidence(y==0)
 supports=np.column_stack([np.asarray(z.sum(0)).ravel()for z in (any0,a,w)])
 assert np.all(supports[:,0]>=supports[:,1:].sum(1))
 table={};notes={}
 for name,(left,right)in zip(HIST,[(any0,any0),(a,a),(a,w),(w,a),(w,w)],strict=True):
  # Normalize by total weighted exposure, including observations where
  # there was no measured partner. The total outgoing weight is <= 1.
  denom=np.asarray(left.T@discount).ravel()
  weight=(discount/np.maximum(degree-1,1)).astype('f')
  raw=(left.T@right.multiply(weight[:,None])).toarray()
  np.fill_diagonal(raw,0.)
  mat=(raw/(denom[:,None]+2.)).astype('f')
  assert mat.min()>=0. and mat.sum(1).max()<=1.+1.e-5
  table[name]=mat
  notes[name]=dict(edges=np.count_nonzero(mat),rows=(mat.sum(1)>0).sum(),max_weight=mat.max(),digest=digest(mat))
 return table,supports,dict(edges=notes,episodes=len(keys),observations=len(ix),multi_target=np.sum(degree>1),
     largest_panel=degree.max(),papers=len(np.unique(docs)),exposure=digest(supports))
def biological():
 assert sha(BIOLOGY)==BIO_SHA
 def matrix(key):
  z=read(BIOLOGY,key)[key]
  assert z.shape==(TGT,TGT)and np.isfinite(z).all()and not np.any(z.diagonal())
  assert np.array_equal(z,z.T)and np.abs(z).max()<1.00001
  return np.clip(z,0,1,out=z)
 # These mixtures predate development evaluation. Report separate
 # pretraining controls for the measured and protein-derived sources.
 structure=.34*matrix('family')+.4*matrix('esm')**2+.26*np.sqrt(matrix('seq'))
 function=.56*matrix('mf')+.44*matrix('pathway')
 network=matrix('physical')
 return dict(structural=structure,function=function,network=network)
def rotate(support,eligible):
 # Preserve support stratum, sign stratum and the complete graph spectrum.
 # A cyclic displacement within a random ordering minimizes fixed points.
 n,active,weak=support.T
 support_bin=np.floor(2.*np.log2(n+1)).astype('i4')
 sign_bin=np.minimum(4,np.floor(5.*(active+1.)/(active+weak+2.)).astype('i4'))
 index=support_bin*5+sign_bin
 rng=np.random.default_rng(REMAP_SEED)
 ids=np.arange(len(n),dtype='i4')
 cells=np.unique(index[eligible]);sizes=[]
 for value in cells:
  q=rng.permutation(np.flatnonzero((index==value)&eligible))
  if len(q)>1:ids[q]=np.roll(q,int(rng.integers(1,len(q))))
  sizes.append(len(q))
 np.testing.assert_array_equal(np.sort(ids),np.arange(len(ids)))
 np.testing.assert_array_equal(index,index[ids]);np.testing.assert_array_equal(eligible,eligible[ids])
 fixed=np.count_nonzero(eligible&(ids==np.arange(len(ids))))
 assert fixed==sizes.count(1)
 return ids,dict(bins=len(cells),fixed=fixed,moved=int(eligible.sum())-fixed,seed=REMAP_SEED,rotation=digest(ids))
def graphs(events):
 table,support,cfg=history(events)
 table.update(biological())
 assert tuple(table)==ALL_REL
 rotate_id,stamp=rotate(support,events['eligible'])
 cfg.update(biological=BIO_SHA,shuffle=stamp)
 return table,support,rotate_id,cfg
def names(rel):
 return list(BASIC)+[str(k)+'/'+t for k in rel for t in CTX]
def gather(ids,order,mol,support,table,rel,permuted=None):
 # Pure per-query transform. The support columns also appear in the
 # baseline and remain unpermuted in every topology control.
 valid=ids>=0
 assert np.all(valid.sum(1)>=2)
 safe=np.where(valid,ids,0).astype('i4')
 edges=safe if permuted is None else permuted[safe]
 n,a,w=np.moveaxis(support[safe],-1,0)
 o=np.where(valid,order,-1.e4).astype('f')
 m=np.where(valid,mol,-1.e4).astype('f')
 x=softmax(o,axis=1);y=softmax(m,axis=1)
 best=np.argmax(o,axis=1);ii=np.arange(len(o))
 v=np.partition(o,-2,axis=1)
 top,second=v[:,-1:],v[:,-2:-1]
 other=np.broadcast_to(top,o.shape).copy();other[ii,best]=second[:,0]
 peak=np.exp(o-top);all_mass=peak.sum(1,keepdims=True)
 # logsumexp of the remaining candidates. Recompute the left-out winner
 # independently to retain very small non-winner probabilities.
 rival=(all_mass-peak).clip(min=1.e-24)
 rival[ii,best]=np.where(np.arange(o.shape[1])[None]==best[:,None],0.,peak).sum(1).clip(min=1.e-24)
 gap=o-top-np.log(rival)
 values=[np.log1p(n),(a+.5)/(a+w+1.),(n-a-w)/(n+1.),o-other,top-second,top,
    gap,other,np.sum(x*x,axis=1,keepdims=True),m-m.max(1,keepdims=True)]
 for k in rel:
  # g[q, source, receiver], with self edges zero.
  g=table[k][edges[:,:,None],edges[:,None,:]]
  g*=valid[:,:,None];g*=valid[:,None,:]
  source=g[ii,best]
  active=x[:,:,None]*g
  mass=active.sum(1)
  reverse=(g*x[:,None,:]).sum(2)
  # Sum of source probabilities pointing to this choice, normalized
  # separately from raw mass to avoid rewarding a dominant choice twice.
  corrected=(mass/(1.-x).clip(min=1.e-5)).clip(max=1.)
  feature=[source,mass,reverse,active.max(1),(y[:,:,None]*g).sum(1),
     np.minimum(mass,reverse),corrected,g.sum(1)/(valid.sum(1,keepdims=True)-1)]
  # log1p avoids losing very small weights in the later half-precision spool.
  values.extend([np.log1p(v*512.)for v in feature])
 ans=np.stack([np.where(valid,v,0.)for v in values],axis=2).astype('f')
 assert ans.shape==(*ids.shape,len(names(rel)))and np.isfinite(ans).all()
 return ans
def blocks(data,support,table,rel,permuted=None,step=96):
 look=data['names'];ids=data['ids'];v=data['x']
 o=v[:,:,look.index('order')];m=v[:,:,look.index('mol_log')]
 out=np.empty((*ids.shape,len(names(rel))),'f2')
 for i in range(0,len(o),step):
  s=slice(i,i+step)
  out[s]=gather(ids[s],o[s],m[s],support,table,rel,permuted)
 # Probe repeated order, singleton and chunks. Exactly identical packed
 # features are required because these feed threshold splits.
 idx=np.array([0,1,len(o)-1,len(o)//2,1])
 for probe in (idx,idx[1:2]):
  test=gather(ids[probe],o[probe],m[probe],support,table,rel,permuted)
  np.testing.assert_array_equal(out[probe],test.astype('f2'))
 return out,names(rel)

