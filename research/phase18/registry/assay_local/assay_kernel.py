"""Nonlinear molecule variation at fixed historical assay, protein and endpoint."""
from evidence import *
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
from scipy.stats import rankdata
from scipy.optimize import minimize
from scipy.sparse import vstack
from scipy.sparse.linalg import norm as sparse_norm
FEATURES=(0,1,4)
LATTICE=1536
DIMS=384+len(FEATURES)*256
TAGS=('response','binary','shuffled','exposure','linear')
SEED=485231
RIDGE=.45
STRIDE=2048
def code():
 return {p.name:sha(p)for p in (HERE_LOCAL/'evidence.py',Path(__file__),SCRIPT)}
def params(ids):
 x=np.load(O/'molecule.npy',mmap_mode='r')
 bits=np.load(O/'prints.npy',mmap_mode='r')
 sm=np.zeros(384,'f8');ss=sm.copy();freq=np.zeros((3,2048),'f8')
 for i in range(0,len(ids),STRIDE):
  row=ids[i:i+STRIDE];u=x[row].astype('f8')
  sm+=u.sum(0);ss+=(u*u).sum(0)
  z=np.unpackbits(bits[row][:,FEATURES],axis=2)
  freq+=z.sum(0)
 mu=sm/len(ids)
 sd=np.sqrt(ss/len(ids)-mu*mu)
 sd=sd.clip(min=max(1.e-5,.05*float(np.median(sd))))
 idf=np.log((float(len(ids))+200)/(freq+200)).clip(.3,6.)**.5
 signs=np.random.default_rng(816431).choice([-1.,1.],(3,2048))
 return dict(center=mu.astype('f'),scale=sd.astype('f'),sketch=(idf*signs).astype('f'))
def encode(mol,bits,ref):
 check(mol.shape==(len(bits),384)and bits.shape==(len(bits),5,256))
 # Quantized, bounded dot products are exact in float32 on CPU or GPU.
 v=((mol.astype('f')-ref['center'])/ref['scale']).clip(-5.,5.)
 def norm(x):
  den=np.sqrt((x*x).sum(axis=-1,keepdims=True,dtype='f8')).astype('f')
  return x/den.clip(min=1.e-8)
 dense=norm(v)*np.float32(.4**.5)
 a=np.unpackbits(bits[:,FEATURES],axis=-1).astype('f')
 a*=ref['sketch'][None]
 folded=norm(a.reshape(len(a),3,8,256).sum(2))*np.float32(.2**.5)
 y=np.rint(np.column_stack((dense,folded.reshape(len(a),-1)))*LATTICE)
 check(y.shape==(len(mol),DIMS)and np.isfinite(y).all())
 size=(y*y).sum(1)
 check(size.max()<2**24 and abs(y).max()<=2048 and size.min()>.35*LATTICE**2)
 return y.astype('f2')
def encode_ids(ids,ref):
 mol=np.load(O/'molecule.npy',mmap_mode='r')
 bits=np.load(O/'prints.npy',mmap_mode='r')
 out=np.empty((len(ids),DIMS),'f2')
 for i in range(0,len(ids),STRIDE):
  ix=ids[i:i+STRIDE]
  out[i:i+len(ix)]=encode(mol[ix],bits[ix],ref)
 return out
def fit(a,x):
 # Coefficients at a cell are constrained to sum to zero. No intercept is exported.
 total=len(a.q)
 n=len(a.receptor)
 contrast=np.empty((total,len(TAGS)),'f8')
 rng=np.random.default_rng(SEED)
 count=np.bincount(a.t[a.first[:-1]],minlength=n)
 maximum=0.;error=0.
 for i,b in enumerate(a.first[:-1]):
  e=a.first[i+1];sl=slice(b,e);m=e-b
  t=a.t[b];y=a.y[sl].astype('f8')
  z=.65*y+.35*((rankdata(a.px[sl],method='average')-.5)/m)
  target=np.column_stack([z,y,rng.permutation(z),np.ones(m)])
  local=np.ascontiguousarray(x[a.q[sl]],dtype='f')
  k=(local@local.T).astype('f8')/LATTICE**2
  np.clip(k,0,1,out=k);k*=k;k*=k
  k[np.diag_indices(m)]+=RIDGE
  w=cho_solve(cho_factor(k,overwrite_a=True,check_finite=False),target,check_finite=False)
  gamma=w[:,:3]-w[:,3:4]*(w[:,:3].sum(0)/w[:,3].sum())[None]
  error=max(error,float(np.abs(gamma.sum(0)).max()))
  # Retain the assay balance, attenuate very small cells, avoid support rewards.
  precision=(m/(m+8.))**.5
  gamma*=precision
  contrast[sl,:3]=gamma
  contrast[sl,3]=1./m
  contrast[sl,4]=precision*(y/y.sum()-(1-y)/(m-y.sum()))
  maximum=max(maximum,float(abs(gamma).max()))
 check(np.isfinite(contrast).all() and error<1.e-8)
 for j in (0,1,2,4):check(np.max(abs(np.bincount(a.t,weights=contrast[:,j],minlength=n)))<1.e-8)
 return contrast.astype('f'),count.astype('i4'),dict(maximum=maximum,intercept_residual=error)
def compose(a,coef):
 # Shared orientation and deterministic sparsity make every prediction a function
 # of one molecular row and the frozen observed assay bank.
 def block(j):
  m=csr_matrix((coef[:,j],(a.t,a.q)),shape=(len(a.receptor),len(a.ids)),dtype='f')
  m.sum_duplicates();m.sort_indices()
  return m
 return vstack([block(i)for i in range(4)],format='csr'),block(4)
def training(c,persist=True):
 p=WORK/(c.date+'_weights.npz');metadata=p.with_suffix('.json')
 a=cells(c)
 if metadata.exists():
  logdata=item(metadata);check(logdata['source']==a.info and logdata['code']==code())
  z=load(pin(p,logdata['data']),'coef','donors','ids','count','center','scale','sketch')
  check(np.array_equal(a.receptor,z['donors'])and np.array_equal(a.ids,z['ids']))
  par={k:z[k]for k in ('center','scale','sketch')}
  x=encode_ids(a.ids,par);check(digest(x)==logdata['encoded'])
  coef=z['coef'];count=z['count']
 else:
  par=params(a.ids);x=encode_ids(a.ids,par)
  log(c.date,'encoded',x.shape,'peak',status())
  coef,count,details=fit(a,x)
  if persist:
   room(8*2**20)
   save(p,coef=coef,donors=a.receptor,ids=a.ids,count=count,**par)
   note(metadata,dict(code=code(),axis=AX,bank=TRAIN,guard=GUARD,assay=SERIES,
       molecules=PROJ,prints=FP_SHA,authority=c.manifest,source=a.info,encoded=digest(x),data=sha(p),fit=details))
 w,l=compose(a,coef)
 log(c.date,'training',len(a.receptor),len(a.ids),'peak',status())
 return NS(a=a,x=x,w=w,l=l,par=par,count=count)
def scaler(v,l,count):
 # Extract one score for each earlier target. Exposure is an unsigned control.
 n=len(count)
 z=v.reshape(4,n,-1)
 evidence=np.maximum(z[3],0)
 reliability=np.sqrt(.045*count[:,None].astype('f')+evidence)
 out={k:np.ascontiguousarray((z[j]/reliability).T)for j,k in enumerate(TAGS[:3])}
 out['linear']=np.ascontiguousarray((l/np.sqrt(count[:,None].astype('f'))).T)
 out['exposure']=np.ascontiguousarray(np.log1p((evidence/count[:,None]).T*12.).astype('f'))
 return out
def evaluate_cpu(model,query):
 # Work in reference chunks so large histories never require a second dense copy.
 check(query.ndim==2 and query.shape[1]==DIMS and len(query)<=128)
 q=np.ascontiguousarray(query.T,'f')
 dot=np.empty((len(model.x),len(q[0])),'f')
 for i in range(0,len(dot),8192):
  dot[i:i+8192]=model.x[i:i+8192].astype('f')@q
 dot*=np.float32(1/LATTICE**2)
 l=model.l@dot
 dot.clip(0,1,out=dot);dot*=dot;dot*=dot
 v=model.w@dot
 return scaler(v,l,model.count)
def links(c,donor):
 # Leave each query receptor and all exact twins out of the transfer bank,
 # including the pseudo-unfamiliar controls during early calibration.
 axis=get_axis();seq=axis.seq_group
 d,k,mu,meta=foundation(c)
 use=np.flatnonzero(np.isin(donor,d))
 ix=np.searchsorted(d,donor[use])
 check(np.array_equal(d[ix],donor[use]))
 a=opened(c.date);raw=representation(a,donor[use])
 present=np.sum(np.column_stack([(x!=0).any(1)for x in raw.values()]),axis=1)
 raw=np.column_stack(list(raw.values()))/np.sqrt(present.clip(min=1)).astype('f')[:,None]
 active=donor[use];near=[];score=[]
 for j in range(0,N,512):
  sl=slice(j,j+512)
  v=k[sl][:,ix].clip(min=0.)
  context=(raw[sl]@raw[active].T).clip(min=0.)
  v*=.85;v+=.15*context
  v[seq[sl,None]==seq[active][None,:]]=0.
  y=greatest(v,12)
  best=np.take_along_axis(v,y,axis=1)
  val=best**3
  val/=(.035+val.sum(1,keepdims=True))
  near.append(use[y].astype('i4'));score.append(val)
 near=np.vstack(near);score=np.vstack(score)
 check(not np.any((seq[:,None]==seq[donor[near]])&(score>0)))
 # A donor reassignment preserves dated availability and annotation coverage.
 mask=np.zeros(N,'i4');mask[active]=1
 swap=blockswap(a,mask,9941+c.year)
 remap=donor.copy();remap[use]=swap[active]
 check(np.array_equal(np.sort(remap),donor))
 mixed=np.searchsorted(donor,remap)
 def sparse(ids):
  safe=score*(seq[:,None]!=seq[donor[ids]])
  y=csr_matrix((safe.ravel(),ids.ravel(),np.arange(N+1)*12),shape=(N,len(donor)),dtype='f')
  y.eliminate_zeros();y.sort_indices();return y
 base=sparse(near);changed=sparse(mixed[near])
 return NS(matrix=base,control=changed,info=dict(source=meta,edges=digest(near),weights=digest(score),
    permuted=digest(mixed),changed=int((remap!=donor).sum()),active=len(use),donors=len(donor)))
def smoke():
 c=cut(CAL)
 a=cells(c,True)
 now=time.time();model=training(c,False)
 q=encode_ids(a.ids[:72],model.par)
 t=time.time();z=evaluate_cpu(model,q);elapsed=time.time()-t
 t=time.time();maps=links(c,model.a.receptor)
 for k,v in z.items():log(k,v.shape,np.round(np.quantile(v,[.025,.5,.975]),6))
 check(all(np.array_equal(z[k][[2,1,50]],v)for k,v in evaluate_cpu(model,q[[2,1,50]]).items()))
 log('measured',maps.info['changed'],elapsed,'wall',time.time()-now,'peak',status())
if __name__=='__main__':
 if '--test'in sys.argv:smoke()
 else:
  for d in sys.argv[1:]or FITS:
   check(d in FITS);model=training(cut(d));del model;gc.collect()

