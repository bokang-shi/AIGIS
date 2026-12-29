"""Label-free sequence/domain and historical pharmacology channels for relation learning."""
from candidates18 import *
PAIR=8
def mapping(group):
 # Match propensity for direct measurement in the reassignment control.
 rng=np.random.default_rng(730197)
 index=np.arange(20429)
 for mask in (group==0,group>0):
  z=np.flatnonzero(mask);o=z[np.lexsort((rng.random(len(z)),group[z]))]
  for cell in np.array_split(o,max(1,len(o)//45)):
   j=rng.permutation(cell);index[j]=np.roll(j,1)
 assert (index!=np.arange(len(index))).all()and len(np.unique(index))==20429 and ((group[index]>0)==(group>0)).all()
 return index
def reference(a):
 ids=a.older['earlier_rows'];off=a.older['earlier_offset'];nums=np.diff(off)
 assert len(ids)==len(a.sign)==nums.sum() and nums.shape==(20429,)
 def csr(val):return sparse.csr_matrix((np.asarray(val,dtype=np.float32),ids,off),shape=(20429,int(ids.max())+1))
 observed=csr(np.ones(len(ids)));act=csr(a.sign==1);weak=csr(a.sign==-1);act.eliminate_zeros();weak.eliminate_zeros()
 assert observed.has_canonical_format
 return nums,observed,act,weak
@torch.no_grad()
def build(a,pool):
 t0=time.time()
 size,obs,p,w=reference(a)
 swap=mapping(size)
 anchors=np.unique(a.narrow['real_id'])
 dst=np.union1d(anchors,swap[anchors])
 col=np.full(20429,-1);col[dst]=np.arange(len(dst))
 ix=tensor(dst);t=torch.empty((20429,len(dst),PAIR),device='cuda',dtype=torch.float16)
 # Use the catalogue, never an evaluation library, for centering sequence features.
 seq=np.load(REG/'esm.npy',mmap_mode='r')
 import torch.nn.functional as F
 for feat in (0,1):
  orig=tensor(np.ascontiguousarray(seq[:,(1,2)[feat]]),torch.float32)
  unit=F.normalize(orig-orig.mean(0))
  t[:,:,feat]=(unit@unit[ix].T).clamp(-1.,1.).half()
  del orig,unit
 Pf=sparse.load_npz(REG/'pfam.npz').astype(np.float32)
 assert Pf.shape[0]==20429 and np.all(Pf.data==1.)
 def load_feature(x):return tensor(np.asarray(x,dtype=np.float32),torch.float32)
 q=load_feature(Pf.sum(1)).ravel().clamp_min(1).sqrt()
 n=load_feature(size).clamp_min(1.).sqrt()
 for i in range(0,len(q),500):
  sl=slice(i,i+500)
  def intersect(left,right):return load_feature((left[sl]@right[dst].T).toarray())
  shared=intersect(Pf,Pf)
  co=intersect(obs,obs)
  pp=intersect(p,p);wp=intersect(w,p);pw=intersect(p,w)
  t[sl,:,2]=shared/(q[sl,None]*q[ix][None,:])
  t[sl,:,3]=co/(n[sl,None]*n[ix][None,:])
  t[sl,:,4]=co.log1p()*.25
  t[sl,:,5]=pp/(co+1.)
  t[sl,:,6]=(pp-wp)/(pp+wp+1.)
  t[sl,:,7]=(pp-pw)/(pp+pw+1.)
  assert torch.isfinite(t[sl]).all()
 pool.identity=pool.ids.long().clamp_min(0)
 pool.relabel=tensor(swap)
 pool.relations=t
 pool.col=tensor(col)
 assert int(pool.col[pool.identity[:,:18]].min())>=0
 assert int(pool.col[pool.relabel[pool.identity[:,:18]]].min())>=0
 stamp('relations ready',t.shape,round(time.time()-t0,1),int(torch.cuda.memory_allocated()/2**20))
def edges(pool,q,mode):
 r=pool.identity[q]
 if mode=='permuted':r=pool.relabel[r]
 k=pool.col[r[:,:18]]
 t=pool.relations[r[:,:,None],k[:,None,:]]
 mask=(r[:,:,None]!=r[:,None,:18])&pool.valid[q,:,None]&pool.valid[q,None,:18]
 t=t.masked_fill(~mask[:,:,:,None],0.)
 if mode=='sequence':t[:,:,:,3:]=0
 if mode=='assay':t[:,:,:,:3]=0
 return t,mask

