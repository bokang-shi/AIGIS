"""Nested receptor retrieval tasks using publication-disjoint donor evidence.

Two separate partitions remove exact sequence siblings or entire training
Pfam components. The training event is a molecule and a recipient fold.
All publication and training-mask restrictions apply BEFORE the search.
"""
from panel18 import *
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch,argparse

SETS={'common':['offaxis','offaxis_c34_clean','offaxis_natural'],'bdb':['offaxis_bdb'],
      'prot0':['prot0'],'family1':['family1']}
NAMES=('common','prot0','family1','bdb')
def selected(fit):
 ps=[panel(n)for n in SETS[fit]]
 for p in ps[1:]:
  assert np.array_equal(p['tr'],ps[0]['tr'])
 return ps
def identity(p):
 h=hashlib.sha256()
 for k in ('tr','lig','x','target','trdoc','label','px','end'):
  h.update(k.encode());h.update(p[k].tobytes())
 return h.hexdigest()
def domains(d):
 f=A/'full'
 assert np.array_equal(read(f/'pfam_meta.npz','acc')['acc'],axis()['acc'])
 return sparse.load_npz(f/'pfam.npz').tocsr()[d].astype(bool)
def allocate(d,kind,nfold=5):
 assert kind in ('sequence','family')
 sg=axis()['seq_group'][d];v,inv=np.unique(sg,return_inverse=True)
 ix=sparse.csr_matrix((np.ones(len(d),bool),(np.arange(len(d)),inv.ravel())),shape=(len(d),len(v)))
 if kind=='family':ix=sparse.hstack([ix,domains(d)]).tocsr()
 count,ic=connected_components(ix@ix.T,directed=False,return_labels=True)
 mass=np.bincount(ic);rng=np.random.default_rng(10409+nfold)
 order=np.lexsort((rng.random(count),-mass))
 sizes=np.zeros(nfold,int);parts=np.zeros(count,int)
 for k in order:
  fold=sizes.argmin();parts[k]=fold;sizes[fold]+=mass[k]
 out=parts[ic]
 assert sizes.min()>=12 and sizes.max()<len(d)*.90
 for i in range(nfold):
  assert not (ix[out==i]@ix[out!=i].T).nnz
 return out.astype('i4')
def design(p):
 d,t=np.unique(p['target'],return_inverse=True)
 t=t.ravel().astype('i4');n=len(p['lig'])
 x=p['x'];doc,src=np.unique(p['trdoc'],return_inverse=True);src=src.ravel()
 pub=sparse.csr_matrix((np.ones(len(x),bool),(x,src)),shape=(n,len(doc)))
 # Pseudo-queries are single-publication molecules only. No such restriction
 # is imposed on the evidence bank. Every reference sharing that publication
 # is removed, including all instances of replicate-study ligands.
 single=pub.getnnz(1)==1
 query_pub=np.full(n,-1,'i4')
 query_pub[single]=pub.indices[pub.indptr[:-1][single]]
 return dict(d=d,t=t,x=x,pub=pub.T.tocsr(),query_pub=query_pub,single=single)
def episodes(p,kind,a,nfold=5):
 folds=allocate(a['d'],kind,nfold)
 for fold in range(nfold):
  y=p['label'];x=a['x'];t=a['t'];test=folds[t]==fold
  q=np.unique(x[test&a['single'][x]])
  reference=np.unique(x[~test])
  donors=np.flatnonzero(folds!=fold);rec=np.flatnonzero(folds==fold)
  assert not np.intersect1d(donors,rec).size
  qsrc=a['query_pub'][q]
  assert (qsrc>=0).all()
  yield dict(query=q,library=reference,donors=donors,rec=rec,train=~test,fold=fold,kind=kind,qsrc=qsrc)
def pub_mask(pub,src):
 # Duplicate publications common within a block. Expand sparse vetoes only.
 counts=np.diff(pub.indptr)[src]
 i=np.repeat(np.arange(len(src)),counts)
 j=pub.indptr[src[i]]+np.arange(len(i))-(np.cumsum(counts)-counts)[i]
 return i,pub.indices[j]
def unpack(z,device):
 u=torch.as_tensor(z,device=device);sh=torch.arange(8,device=device,dtype=torch.uint8)
 return ((u[...,None]>>sh)&1).view(len(u),5,2048).transpose(0,1).contiguous().half()
@torch.no_grad()
def fingerprints(p,device):
 u,_=five(p)
 X=torch.empty((5,len(u),2048),device=device,dtype=torch.float16)
 cnt=torch.empty((5,len(u)),device=device,dtype=torch.float32)
 for s in range(0,len(u),2048):
  X[:,s:s+2048]=unpack(u[s:s+2048],device)
  cnt[:,s:s+2048]=X[:,s:s+2048].sum(2,dtype=torch.float32)
 assert (cnt.sum(0)>0).all()
 return X,cnt,u
@torch.no_grad()
def search(p,a,episode,bank,k=128,block=160,pilot=False):
 X,N,raw=bank;n=X.shape[1];dev=X.device
 q,lib,src=(episode[k]for k in ('query','library','qsrc'))
 allowed=torch.zeros(n,dtype=torch.bool,device=dev)
 allowed[lib]=True
 if pilot:q=q[:24];src=src[:24]
 refs=[];scores=[];similarity=[]
 for start in range(0,len(q),block):
  qq=q[start:start+block];idx=torch.as_tensor(qq,device=dev,dtype=torch.long)
  i,j=pub_mask(a['pub'],src[start:start+block])
  xfirst=maximum=avg=None
  for v in range(5):
   ab=(X[v].index_select(0,idx)@X[v].T).float()
   z=ab/(N[v,idx,None]+N[v,None,:]-ab).clamp_min_(1)
   if v==0:avg=z.clone();maximum=z;xfirst=z
   else:avg.add_(z);maximum=torch.maximum(maximum,z)
  avg.mul_(.2)
  focus=.45*xfirst+.30*maximum+.25*avg
  avg.masked_fill_(~allowed[None,:],-1.)
  avg[i,j]=-1.
  # Retain an independent view of each analogue for evidence calibration.
  val,ix=avg.topk(k,dim=1)
  assert val[:,-1].min()>=0
  refs.append(ix.int().cpu().numpy());scores.append(val.half().cpu().numpy())
  similarity.append(focus.gather(1,ix).half().cpu().numpy())
  if not start:
   # Independent, exhaustive denominator and exclusion check for first row.
   chk=torch.zeros(n,dtype=torch.bool,device=dev);chk[ix[0]]=True
   assert (allowed[chk]).all() and not chk[j[i==0]].any()
   initial=ix[0,:8].cpu().numpy()
   a0=np.unpackbits(raw[qq[0]:qq[0]+1],axis=2);b0=np.unpackbits(raw[initial],axis=2)
   z0=(a0&b0).sum(2)/(a0|b0).sum(2).clip(1)
   np.testing.assert_allclose(z0.mean(1),val[0,:8].cpu().numpy(),atol=1e-6)
   np.testing.assert_allclose(.45*z0[:,0]+.30*z0.max(1)+.25*z0.mean(1),similarity[0][0,:8],atol=5e-4)
 ref=np.concatenate(refs)
 assert np.isin(ref,lib).all()and not (ref==q[:,None]).any()
 for start in range(0,len(q),1024):
  batch=slice(start,start+1024);x=a['pub'][src[batch]]
  # Verify all selected neighbour labels with a second sparse lookup.
  ii=np.repeat(np.arange(x.shape[0]),k)
  assert not np.asarray(x[ii,ref[batch].ravel()]).any()
 return dict(index=ref,sim=np.concatenate(scores),focus=np.concatenate(similarity),query=q,rec=episode['rec'],donors=episode['donors'])
def cache_path(fit,kind,j):return SCR/'nested'/fit/(kind+str(j)+'.npz')
def metadata(fit,p,kind):
 return dict(source=identity(p),axis=str(axis()['axis_sha256']),code=sha(Path(__file__)),fit=fit,kind=kind,k=128,
             folds=5,version=1,fp_sha256=sha(D/'prints.npy'),domains=sha(A/'full/pfam.npz'))
def cached(fit,p,episode):
 path=cache_path(fit,episode['kind'],episode['fold'])
 info=load(path.with_suffix('.json'))
 assert info['meta']['source']==identity(p) and info['meta']['code']==sha(Path(__file__))
 assert info['sha256']==sha(path)
 z=read(path)
 for k in ['query','rec','donors']:assert np.array_equal(z[k],episode[k])
 return z
def prep(fit,pilot=False):
 p=selected(fit)[0];a=design(p);device='cuda';bank=None
 stamp('training bank',fit,len(p['x']),len(a['d']),a['single'].sum(),p['name'])
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 report=[]
 for kind in ('sequence','family'):
  meta=metadata(fit,p,kind)
  for ep in episodes(p,kind,a):
   when=time.monotonic()
   path=cache_path(fit,kind,ep['fold']);side=path.with_suffix('.json')
   if not pilot and path.is_file()and side.is_file():
    rec=load(side)
    if rec['meta']==meta and sha(path)==rec['sha256']:report.append(rec);continue
   if bank is None:bank=fingerprints(p,device)
   z=search(p,a,ep,bank,k=meta['k'],pilot=pilot)
   stamp(fit,kind,ep['fold'],len(z['query']),len(ep['rec']),len(ep['library']),round(time.monotonic()-when,1),'s')
   if pilot:break
   save(path,**z)
   rec=dict(meta=meta,sha256=sha(path),path=path.name,queries=len(z['query']),references=len(ep['library']),recipients=len(ep['rec']),fold=ep['fold'],nearest_mean=float(z['sim'][:,0].astype('f').mean()))
   write(side,rec);report.append(rec)
 if pilot:return
 assert len(report)==10
 dest=F/'nested'/(fit+'_retrieval.json')
 write(dest,dict(fit=fit,source=identity(p),n_single=int(a['single'].sum()),n_ligands=len(p['lig']),n_events=len(p['x']),cursor=report,
                 gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),torch=torch.__version__))
 done('nested_retrieval_'+fit,[dest],fit=fit,source=identity(p))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--fit',choices=NAMES);ap.add_argument('--pilot',action='store_true')
 args=ap.parse_args();torch.set_num_threads(TH)
 prep(args.fit or NAMES[SLOT-1],args.pilot)
