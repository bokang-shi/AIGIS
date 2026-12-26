"""Conditional molecular mean embeddings and signed directions for every risk protein."""
from citation_bank18 import *
import argparse
WIDTH=640
def sketch(b):
 # CountSketch over five hashed binary vectors with deterministic signs.
 # The index and sign are fixed independently of all training data.
 rng=np.random.default_rng(512128)
 mask=rng.integers(0,256,size=(5,256),dtype='u1')
 count=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('i1')
 value=count[b&mask]*2-count[b]
 return value.astype('f').sum(1)
def base_molecule(x,b,mean,sd):
 dense=normal(((x.astype('f')-mean)/sd).clip(-4.,4.))
 return np.column_stack([dense*.80,normal(sketch(b))*.60])
def train_chemistry(d):
 b=d.earlier;idx=b['donors']
 f=D/'molecule.npy';h=D/'prints.npy';assert sha(f)==DENSE and sha(h)==FIVE
 raw=np.load(f,mmap_mode='r',allow_pickle=False);fp=np.load(h,mmap_mode='r',allow_pickle=False)
 train=raw[idx].astype('f')
 mean=train.mean(0,dtype='d').astype('f');sd=train.std(0,dtype='d').astype('f').clip(.02);del train
 u=np.empty((len(idx),WIDTH),'f')
 for i in range(0,len(idx),1536):
  j=idx[i:i+1536];u[i:i+len(j)]=base_molecule(raw[j],fp[j],mean,sd)
 mu=u.mean(0,dtype='d').astype('f')
 u-=mu
 a=((u.T@u).astype('d')/len(u));scale=np.trace(a)/WIDTH
 eig,v=np.linalg.eigh(a);whiten=((v*np.sqrt(scale/(eig.clip(0)+.75*scale)))@v.T).astype('f')
 assert np.isfinite(whiten).all()
 meta=dict(mean=mean,sd=sd,mu=mu,whiten=whiten)
 for j in range(0,len(u),6400):
  sl=slice(j,j+6400);u[sl]=normal(u[sl]@whiten)
 sample=[0,1,len(u)-1,0,39]
 compare=encode(raw[idx[sample]],fp[idx[sample]],meta)
 np.testing.assert_allclose(compare,u[sample],atol=3.e-6)
 return u,meta
def encode(dense,bits,meta):
 x=base_molecule(dense,bits,meta['mean'],meta['sd'])-meta['mu']
 return normal(x@meta['whiten'])
def empirical(d,u):
 a=d.earlier
 q=a['ligand'];t=np.searchsorted(d.measured,a['target'])
 assert np.array_equal(d.measured[t],a['target'])
 n=len(d.measured)
 w=(1./np.sqrt(np.bincount(q)[q])).astype('f')
 def moments(g):
  row=sparse.csr_matrix((g,(t,q)),shape=(n,len(u)))
  size=np.asarray(row.sum(1)).ravel()
  return (row@u)/(size[:,None]+1.6),size
 y=a['response']
 full,volume=moments(w);pos,np1=moments(w*y);neg,np0=moments(w*(1.-y))
 # Under very unbalanced evidence, shrink the sign direction to zero.
 scale=np.sqrt(np1*np0/((np1+1.5)*(np0+1.5)))
 signs=(pos-neg)*scale[:,None]
 active=(pos+.5*full)/1.5
 return np.column_stack((active,full,signs)),volume,np.column_stack([np1,np0])
def projection(d,tag,kernel,emp,size,support):
 a=d.measured;u=d.unknown
 c=kernel[:len(a)].astype('d');c=(c+c.T)*.5
 np.testing.assert_allclose(c,kernel[:len(a)],atol=.0001)
 reg=.28+1.35/np.sqrt(1.+size)
 c.flat[::len(c)+1]+=reg
 rhs=emp.copy();rhs[~d.valid[a]]=0.
 # Kernel plus positive noise is positive definite.
 co=solve(c,rhs,assume_a='pos',check_finite=False)
 np.testing.assert_allclose(c@co,rhs,atol=1.e-6)
 x=kernel[len(a):];assert len(x)==len(u)
 pred=(x@co.astype('f')).reshape(len(u),3,WIDTH)
 assert (pred[~d.valid[u]]==0).all()
 strength=np.linalg.norm(pred,axis=2)
 pred/=strength[:,:,None]+np.array([.09,.09,.12],'f')[None,:,None]
 peak=x.max(1);support_vec=np.column_stack((peak,np.log1p(np.maximum(x,0.).sum(1)),
   np.sqrt((x*x).sum(1)),np.sqrt(np.maximum(x,0.).sum(1)),
   np.log1p(np.maximum(x,0.)@support),strength))
 assert np.isfinite(pred).all() and np.isfinite(support_vec).all()
 return pred.astype('f2'),support_vec.astype('f'),co.astype('f')
def info():
 return {k:sha(HERE/k)for k in ['citation_bank18.py','citation_moments18.py','linked_bank18.py','linked_sources18.json',
   'horizon_sources18.json','CITATION_PLAN.md']}
def location(date):return M/'citations'/date
def one(date,probe=False):
 tag='cite_fit_'+date;signature=info();t=time.time()
 if (J/(tag+'.json')).exists()and not probe:
  check=verified(tag);assert check['program']==signature and check['titles']==PIN[date];return
 d=data(date);u,meta=train_chemistry(d);emp,size,support=empirical(d,u)
 del u;gc.collect()
 target=d.unknown
 if probe:d.unknown=target[:257]
 destination=location(date);rows=np.r_[d.measured,d.unknown];files=[]
 stats={};z,cols=descriptors(d)
 pieces=[z];keys=list(cols);phase=d.date
 for kind,k in cross(d,rows):
  p,x,co=projection(d,kind,k,emp,size,support)
  y=np.zeros((N,x.shape[1]),'f');y[d.unknown]=x
  pieces.append(y);keys.extend([kind+'_info'+str(i)for i in range(x.shape[1])])
  stats[kind]={'active_covered':int(np.count_nonzero(x[:,-3]>1.e-6)),
              'assay_covered':int(np.count_nonzero(x[:,-2]>1.e-6)),
              'response_covered':int(np.count_nonzero(x[:,-1]>1.e-6))}
  fields={'prototype':p,'coefficients':co}
  if probe:
   import tempfile
   with tempfile.TemporaryDirectory()as root:
    f=Path(root)/(kind+'.npz');save(f,**fields)
    for key,x in read(f).items():np.testing.assert_array_equal(x,fields[key])
  else:
   f=destination/(kind+'.npz');save(f,**fields)
   files.append(f)
  stamp(date,kind,p.shape,stats[kind],round(time.time()-t,2))
  del co,p,k;gc.collect()
 if not probe:
  f=destination/'reference.npz';save(f,**meta,cols=np.asarray(keys),descriptors=np.column_stack(pieces),supported=d.measured,
   unknown=target,mask=d.valid,scale=size,counts=support)
  files.append(f)
  done(tag,files,titles=PIN[date],program=signature,panels=stats,total=len(target),channels=CHANNELS,seconds=time.time()-t,
    ids=HORIZON['horizon_historical_'+date],dense=DENSE,fp=FIVE,esm=LANG)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--date',choices=DATES);p.add_argument('--probe',action='store_true')
 args=p.parse_args();assert SCOPE=='publication'
 with threadpool_limits(TH):one(args.date or DATES[SLOT-1],args.probe)
