"""Frozen ligand-independent axes for the 2,607 measured-response positions."""
from response_source19 import *
from scipy.sparse import load_npz
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
G=A/'phase18_2026-12-25/registry/full'
BASIS=DEST/'relations.npz';BCARD=DEST/'relations.json'
def norm(x):
 v=x.astype('f')
 return v/np.linalg.norm(v,axis=1,keepdims=True).clip(1.e-5)
def vectors(k,rank):
 # Use positive spectrum only, fixed sign orientation.
 x=.5*(k+k.T);x-=x.mean(0);x-=x.mean(1,keepdims=True)
 h=1/np.sqrt(np.diag(x).clip(.10))
 x=x*h[:,None]*h[None,:]
 u,v=eigh(x.astype('d'),subset_by_index=(T-rank,T-1),check_finite=True)
 assert u.min()>0
 v*=np.sign(v[np.argmax(np.abs(v),0),np.arange(rank)])
 v*=np.sqrt(u)[None,:]
 return norm(v)
def run():
 if BCARD.is_file():
  b=json.loads(BCARD.read_text());assert b['sha']==sha(BASIS)and b['code']==sha(Path(__file__))
  say('REUSED',sha(BCARD));return
 p=M/'atlas/join.npz'
 assert sha(p)==FILES[p]
 with np.load(p)as d:acc=d['accession']
 src={};record={}
 def use(n):
  f=G/n;src[n]=sha(f);return f
 registry=np.load(use('axis.npz'))['acc'].astype(str)
 lookup={k:i for i,k in enumerate(registry)}
 ix=np.array([lookup[k]for k in acc],dtype='i8')
 assert len(np.unique(ix))==T
 np.testing.assert_array_equal(registry[ix],acc)
 def embedding(n,mask):
  mat=np.load(use(n+'.npy'),mmap_mode='r')[ix].astype('f')
  ok=np.isfinite(mat).all(2)&(np.linalg.norm(mat,axis=2)>.01)&mask
  mat=np.where(ok[:,:,None],mat,0.)
  pooled=mat.sum(1)/ok.sum(1).clip(1)[:,None]
  have=ok.any(1)
  record[n]=int(have.sum())
  assert have.sum()>T//4
  v=norm((pooled-pooled[have].mean(0))*have[:,None])
  say(n,record[n]);return v@v.T
 def incidence(n):
  f=load_npz(use(n+'.npz')).tocsr()[ix].astype('f')
  f.eliminate_zeros()
  assert f.min()>=0
  f.data[:]=1.
  df=np.bincount(f.indices,minlength=f.shape[1])
  f.data[:]=np.sqrt(np.log((T+1.)/(df[f.indices]+1.)))
  h=1./np.sqrt(np.asarray(f.power(2).sum(1)).ravel().clip(.05))
  record[n]=int(np.count_nonzero(np.diff(f.indptr)))
  say(n,record[n]);return (f@f.T).toarray()*h[:,None]*h[None,:]
 hole=np.load(use('esm_cavity.npz'))['mask'][ix].astype(bool)
 domains=np.load(use('esm_regions.npz'))['domain_mask'][ix,None].astype(bool)
 seq=embedding('esm',True);dom=embedding('esm_domain',domains)
 site=embedding('esm_cavity',hole)
 decoy=embedding('esm_cavity_control',hole)
 family=incidence('pfam');mf=incidence('evidence/before24_mf')
 core=.36*seq+.18*dom+.16*family+.08*mf
 rank=192
 out=dict(sequence=vectors(seq,rank),biology=vectors(core+.22*site,rank),decoy=vectors(core+.22*decoy,rank),
     no_cavity=vectors(core,rank),ids=ix,acc=acc,axis=axis())
 save(BASIS,**out)
 note(BCARD,dict(code=sha(Path(__file__)),sha=sha(BASIS),join=sha(p),inputs=src,coverage=record,rank=rank))
 say('READY',sha(BCARD))
if __name__=='__main__':
 with threadpool_limits(limits=2):run()
