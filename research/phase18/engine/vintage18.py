"""Conditional transfer using a 2023 annotation graph over a fixed modern roster.

Permutations keep donor rows in place. The conditional operator subtracts
redundant evidence among similar donor proteins. Fit inputs are historical
chemical and protein descriptors, never assessment outcomes or holdout IDs.
"""
from analytic18 import *
from scipy.sparse import csr_matrix
from scipy.linalg import solve_triangular
VINTAGE=('sequence','annotation','participants','scrambled','semantic','joint','roles_only')
ARCHIVE=I/'chemistry'/'nov2023'
TAGS='87989ad370a8c5d6c370eb4f566a743f800cf0d872fa25c80a73d870cd085a74'
ROLE='95f63e15363f49e4460c6b2b60b337cd2ea5c9905c509b0aa1aa562e11430b2f'
def material():
 reg=axis();a=ARCHIVE/'annotation23.npz';b=ARCHIVE/'participants23.npz'
 assert sha(a)==TAGS and sha(b)==ROLE
 h=read(a);q=read(b)
 for z in h,q:
  assert np.array_equal(z['acc'],reg['acc'])and str(z['axis_sha256'])==str(reg['axis_sha256'])
 assert not h['sequence_changed'][h['row']].any()
 assert h['covered'][q['recipient']].all()and np.unique(q['recipient']).size==3757
 assert np.all(np.bincount(q['entity'],minlength=len(q['fp']))==q['frequency'])
 return h,q
def smooth_ip(x,ref):
 # Nonnegative kernel with both long- and short-range terms.
 z=(x[ref]@x.T).clip(-1.,1.)
 return .4*np.exp(3.5*(z-1.))+.6*np.exp(12.*(z-1.))
def seq(d):
 E=features18()
 response=0.
 for j,w in enumerate([.20,.35,.45]):
  x=E[:,j].astype('f');mu=x[d].mean(0);sd=x[d].std(0).clip(.05)
  x=normal(((x-mu)/sd).clip(-6.,6.))
  response=response+w*smooth_ip(x,d)
 assert np.isfinite(response).all()
 return response.astype('f')
def exact(h,d,fields):
 keep=np.isin(h['group_names'][h['groups'][h['col']]],fields)
 i=h['row'][keep];j=h['col'][keep];assert len(i)
 a=csr_matrix((np.ones(len(i),'f'),(i,j)),shape=(len(h['acc']),len(h['tags'])))
 assert a.nnz==len(i)
 weight=np.log1p(len(h['acc'])/(4.+a.getnnz(0)))**.72
 a.data*=weight[a.indices].astype('f')
 a=a.multiply(1./np.sqrt(a.multiply(a).sum(1).A).clip(1e-6)).tocsr()
 response=(a[d]@a.T).toarray().astype('f')
 return response.clip(0.,1.)
def functional(h,d):
 # Equalize incompatible identifier vocabularies before addition.
 x=.36*exact(h,d,['InterPro','Pfam','PANTHER','Gene3D'])
 x+=.27*exact(h,d,['go_F','ec3','ec4'])
 x+=.18*exact(h,d,['go_P','Reactome'])
 x+=.09*exact(h,d,['go_C'])
 x+=.10*exact(h,d,['keyword'])
 return x
def direct_kernel(fp):
 x=bits(fp);out=np.zeros((len(fp),len(fp)),'f')
 for v in x:
  cnt=v.sum(1);m=v@v.T;out+=.2*m/(cnt[:,None]+cnt[None,:]-m).clip(1.)
 assert np.isfinite(out).all()and np.allclose(out,out.T,atol=1.e-5)
 return out
def chemical(h,r,d):
 """Similarity of *sets* of recorded participants, separated by biochemical role."""
 T=direct_kernel(r['fp'])
 T=.30*T+.55*T**2+.15*np.eye(len(T),dtype='f')
 response=.20*exact(h,d,['rhea','cofactor','ligand','reaction'])
 f=np.log1p(len(r['acc'])/(3.+r['frequency'])).astype('f')
 for role,w in enumerate([.34,.38,.08]):
  ok=r['kind']==role;i,j=r['recipient'][ok],r['entity'][ok]
  a=csr_matrix((f[j],(i,j)),shape=(len(r['acc']),len(T)))
  used=np.flatnonzero(a.getnnz(1));sub=a[used]
  v=sub@T
  den=np.sqrt(sub.multiply(v).sum(1).A.ravel().clip(1.e-9))
  scale=np.zeros(a.shape[0],'f');scale[used]=1./den
  norm=a.multiply(scale[:,None]).tocsr()
  c=(norm@(norm[d]@T).T).T
  assert np.isfinite(c).all()and c.max()<1.0005
  response+=w*c.clip(0.,1.)
 return response
def conditional(x,d,lam):
 # Symmetrize numerical roundoff without using the predictor’s evaluation set.
 a=x[:,d];assert np.allclose(a,a.T,atol=5.e-5)
 a=.5*(a+a.T);a.flat[::len(a)+1]+=lam
 low=np.linalg.cholesky(a.astype('d')).astype('f')
 out=np.zeros_like(x)
 for i in range(0,x.shape[1],1024):
  z=solve_triangular(low,x[:,i:i+1024],lower=True,check_finite=False)
  out[:,i:i+1024]=solve_triangular(low,z,lower=True,trans='T',check_finite=False)
 np.testing.assert_allclose(a@out[:,::721],x[:,::721],atol=3.e-5,rtol=2.e-4)
 return out
def random_group(d,h,r,seed=43291):
 n=len(h['acc']);x=np.bincount(h['row'],minlength=n)
 c=np.bincount(r['recipient'],minlength=n)
 group=(np.floor(np.log2(1+x)).astype('i4')*4+np.minimum(c,3))
 group[d]=-1
 rng=np.random.default_rng(seed)
 indices=np.arange(n)
 for tag in np.unique(group):
  if tag<0:continue
  m=np.where(group==tag)[0];indices[m]=rng.permutation(m)
 assert np.array_equal(indices[d],d)and np.array_equal(np.sort(indices),np.arange(n))
 return indices
def build(d,arm,h,r,parts=None):
 n=len(h['acc']);assert arm in VINTAGE and len(d)==len(set(d))
 parts={}if parts is None else parts
 def use(name):
  if name not in parts:
   fn={'seq':lambda:seq(d),'func':lambda:functional(h,d),'chem':lambda:chemical(h,r,d)}[name]
   parts[name]=fn()
  return parts[name]
 if arm=='sequence':x=use('seq').copy()
 elif arm=='annotation':x=.53*use('seq')+.47*use('func')
 elif arm=='semantic':x=.17*use('seq')+.83*use('func')
 elif arm=='roles_only':x=.21*use('seq')+.79*use('chem')
 else:
  c=use('chem');f=use('func')
  if arm=='scrambled':
   ix=random_group(d,h,r)
   c=c[:,ix];f=f[:,ix]
  x=.40*use('seq')+.36*f+.24*c
 assert x.shape==(len(d),n)and np.all(x>=0)and np.isfinite(x).all()
 # Normalize before the covariance adjustment. Kernels without annotations
 # still have a full sequence channel, even at receptor positions absent in 2023.
 y=conditional(x,d,.19)
 assert np.isfinite(y).all()
 return x,y
def generate(name,arms,small=False):
 assert SCOPE=='publication'
 h,r=material();p=panel(PANELS[name][0]);d=np.unique(p['target'])
 if small:d=d[np.linspace(0,len(d)-1,53,dtype='i4')]
 started=time.time();parts={}
 for arm in arms:
  if arm=='joint':continue
  key='vintage_'+name+'_'+arm
  if not small and (J/(key+'.json')).exists():verified(key);continue
  x,y=build(d,arm,h,r,parts)
  stamp(name,arm,'transfer',x.shape,float(x.max()),float(y.min()),round(time.time()-started,2))
  if not small:
   dest=M/'vintage'/name/(arm+'.npz')
   # Store raw and conditional operators separately. Quantization is checked
   # before committing the inference weights.
   save(dest,traditional=x.astype('f2'),conditional=y.astype('f2'),donors=d,source=cohort(p),axis=str(axis()['axis_sha256']),arm=arm)
   check=read(dest)
   for k,v in [('traditional',x),('conditional',y)]:
    assert np.max(np.abs(check[k].astype('f')-v))<.001
   done(key,[dest],source=cohort(p),biology=TAGS,chemistry=ROLE,donors=len(d),seconds=time.time()-started)
  del x,y;gc.collect()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true')
 ap.add_argument('--fit',choices=FITNAMES);a=ap.parse_args()
 with threadpool_limits(limits=TH,user_api='blas'):generate(a.fit or FITNAMES[SLOT-1],VINTAGE,a.smoke)
