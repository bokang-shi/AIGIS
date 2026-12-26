"""Receptor-versus-receptor preference via historical pair classifiers.

The class is the receptor under which a ligand was reported. If it was
reported under both, both contributions enter the balanced objective.
A missing association is never assigned an activity sign. A regularized
shared metric, target-specific covariance and an identically regularized
covariance swap all see the identical centers, activities and support.
"""
from sibling_project18 import *
from scipy import linalg
from concurrent.futures import ThreadPoolExecutor
GEOMETRY=('global','local','swapped')
VARIABLES=CHANNELS+('wins','leader_report','leader_activity')
QUERIES=('report','association','selective','selective_null')
PENALTY=.57
CHUNK=32
def shared(x,penalty):
 d=x['cov'].shape[-1]
 c=x['cov'].mean(0,dtype='d')*2
 c.flat[::d+1]+=penalty
 return np.linalg.inv(c).astype('f')
def coefficients(a,x,inv,penalty,verify=False):
 # Equal total evidence per receptor. The midpoint is a class-balanced
 # molecular intercept. The same normal equations fit five responses.
 mean=x['mean'];mu=x['responses'];cross=x['cross'];cov=x['cov']
 permutation=x['relabel'];n,d=mean.shape
 delta=mean-mean[a]
 midpoint=.5*(mean+mean[a])
 offset=.5*(mu-mu[a])
 right=cross-cross[a]+.5*delta[:,:,None]*(mu+mu[a])[:,None,:]
 # Shared covariance plus a rank-one between-class term via Sherman-Morrison.
 diff=delta@inv.T
 first=(inv@right)
 proj=np.einsum('nl,nlo->no',delta,first)/(2.+np.einsum('nl,nl->n',delta,diff)[:,None])
 first-=diff[:,:,None]*proj[:,None]
 identity=np.eye(d,dtype='f')*penalty
 w=np.empty((n,len(GEOMETRY),d,len(CHANNELS)),'f')
 w[:,0]=first
 error=0.
 for i in range(n):
  sharedpart=identity+.5*delta[i,:,None]*delta[i,None,:]
  for j,(p,b)in enumerate(((i,a),(permutation[i],permutation[a])),1):
   h=cov[p]+cov[b]+sharedpart
   fac=linalg.cho_factor(h,lower=True,check_finite=False)
   w[i,j]=linalg.cho_solve(fac,right[i],check_finite=False)
   if verify and i%59==0:
    error=max(error,float(np.max(abs(h@w[i,j]-right[i]))))
 intercept=offset[:,None,:]-np.einsum('nd,ngdo->ngo',midpoint,w)
 assert np.max(abs(w[a]))<1.e-4 and np.max(abs(intercept[a]))<1.e-4 and error<1.e-4,error
 w[a]=0.;intercept[a]=0.
 return w,intercept
def contrast(q,w,b):
 n=len(q);out=q@np.ascontiguousarray(w.transpose(2,0,1,3)).reshape(w.shape[2],-1)
 return out.reshape(n,*b.shape)+b
def assignment(ids):
 n,m=ids.shape
 assert ids.min()>=0 and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
 active=np.unique(ids)
 rng=np.random.default_rng(SEED+992)
 return [(int(k),*np.nonzero(ids==k))for k in rng.permutation(active)]
def run_one(job,s,inv,penalty,verify=False):
 a,q,r=job
 w,b=coefficients(a,s,inv,penalty,verify)
 out=np.empty((len(q),*b.shape),'f2')
 for start in range(0,len(q),192):
  sl=slice(start,start+192)
  x=contrast(s['molecules'][q[sl]],w,b)
  assert np.isfinite(x).all()and not x[:,a].any()and np.max(abs(x))<1024.
  out[sl]=x
 if verify:
  sel=np.array([len(q)-1,0,len(q)-1])
  v=contrast(s['molecules'][q[sel]],w,b)
  np.testing.assert_allclose(v,out[sel],atol=2.e-5,rtol=.001)
 return out
def entry(path,key,block):
 count=sum(len(v[1])for v in block)
 signature=dict(run=key,anchors=[j[0]for j in block],rows=count)
 file=path.with_suffix('.json')
 if file.exists()and path.exists():
  record=json.loads(file.read_text())
  if record['configuration']==signature and record['array']==sha(path):
   return True,record['array']
 return False,signature
def solve_blocks(plan,s,folder,key,inv,penalty):
 folder.mkdir(parents=True,exist_ok=True)
 observed=[];t=time.time()
 for i in range(0,len(plan),CHUNK):
  block=plan[i:i+CHUNK]
  path=folder/f'opponents_{i:04d}.npy'
  exists,info=entry(path,key,block)
  if not exists:
   temp=path.with_suffix('.part.npy')
   shape=(info['rows'],len(s['receptor']),len(GEOMETRY),len(CHANNELS))
   stage=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=shape)
   ptr=np.r_[0,np.cumsum([len(row[1])for row in block])]
   def assign(j):
    result=run_one(block[j],s,inv,penalty,i==0 and j==0)
    stage[ptr[j]:ptr[j+1]]=result
   with ThreadPoolExecutor(max_workers=THREADS)as executor:list(executor.map(assign,range(len(block))))
   stage.flush();del stage;temp.replace(path)
   check=sha(path)
   jwrite(path.with_suffix('.json'),dict(configuration=info,array=check))
  else:check=info
  observed.append((block,path,check))
  if i%(CHUNK*3)==0:log('signed opponent blocks',i+len(block),len(plan),round(time.time()-t,1))
 return observed
def combine(blocks,s):
 # Leave the compared target itself out of its own opponent denominator.
 # For a query's strongest rival use the runner-up when scoring that rival.
 n=len(s['molecules']);count=len(s['receptor'])
 shape=(n,count,len(GEOMETRY))
 value=np.zeros((*shape,6),'f')
 direct=np.zeros((*shape,2),'f2')
 visited=np.zeros(s['probes'].shape,'i1')
 for i,(block,path,checksum)in enumerate(blocks):
  assert sha(path)==checksum
  x=np.load(path,mmap_mode='r')
  p=0
  for a,q,j in block:
   assert np.all(s['probes'][q,j]==a)
   visited[q,j]+=1
   for first in range(0,len(q),108):
    last=min(first+108,len(q))
    u=q[first:last];r=j[first:last]
    margin=x[p+first:p+last].astype('f')
    assert not margin[:,a].any()
    exposure=np.expand_dims(s['intensity'][u,r],axis=(1,2,3))
    scale=s['intensity'][u,r]
    vote=expit(2.8*margin[:,:,:,1])
    vote[:,a]=0.
    value[u,:,:,:5]+=margin*exposure
    value[u,:,:,5]+=vote*scale[:,None,None]
    winner=r==0
    # Write only non-self leader cells, so a different arrival order
    # cannot erase the subsequently required runner-up term.
    if winner.any():
     ix=u[winner]
     prior=direct[ix,a].copy()
     direct[ix]=margin[winner,:,:,:2]
     direct[ix,a]=prior
    second=r==1
    if second.any():
     ix=u[second];i0=s['probes'][ix,0]
     direct[ix,i0]=margin[second,i0,:,:2]
   p+=len(q)
  assert p==len(x)
  del x
  if i%10==0:log('aggregated opponent blocks',i+1,len(blocks))
 assert np.all(visited==1)
 for j in range(s['probes'].shape[1]):
  rows=np.arange(n);r=s['probes'][:,j]
  denom=1.-s['intensity'][:,j]
  assert (denom>.01).all()
  value[rows,r]/=denom[:,None,None]
 assert np.isfinite(value).all()and np.isfinite(direct).all()
 assert np.min(value[:,:,:,5])>=0. and np.max(value[:,:,:,5])<=1.0001
 return value,direct
def grades(x):
 report,active,sign,relative,sham,vote,challenge,lead=np.moveaxis(x,-1,0)
 supported=.50*active+.20*report+.10*sign+.20*(vote-.5)
 return (report,active,supported+.26*relative,supported+.26*sham)
def files(view):
 return SIBLING/(view+'.npz'),CACHE/(view+'.npy'),REPORT/('sibling_solve_'+view+'.json')
def solve(view):
 assert ON_CX3
 started=time.time();s,proof=load_statistics(view)
 plan=assignment(s['probes'])
 n=len(s['receptor']);d=s['mean'].shape[1]
 assert d==WIDTH and s['molecules'].shape==(N,d)
 assert s['probes'].shape==s['intensity'].shape==(N,K)
 cfg=dict(file=sha(Path(__file__)),projection=proof,view=view,geometry=GEOMETRY,channels=VARIABLES,
    methods=QUERIES,penalty=PENALTY,cohort='original_only',exposed_queries=0,rivals=K,
    evaluated_opponents=len(plan),dimensions=d,total=len(s['receptor']),systems=len(plan)*(n-1))
 stamp=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 penalty=PENALTY/d
 inv=shared(s,penalty)
 log('registered pair task',view,len(plan),d,stamp)
 with threadpool_limits(limits=1,user_api='blas'):
  blocks=solve_blocks(plan,s,CACHE/'partitions'/stamp[:20],stamp,inv,penalty)
 log('independent pair systems complete',view,round(time.time()-started,1))
 values,leader=combine(blocks,s)
 packet,path,record=files(view)
 temp=path.with_suffix('.new.npy')
 shape=(*values.shape[:3],len(VARIABLES))
 dest=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=shape)
 top=np.empty((N,len(GEOMETRY),len(QUERIES),24),'i2')
 for i in range(0,N,160):
  sl=slice(i,min(i+160,N))
  dest[sl,:,:,:6]=values[sl]
  dest[sl,:,:,6:]=leader[sl]
  ranked=grades(dest[sl].astype('f'))
  for f,y in enumerate(ranked):
   for h in range(len(GEOMETRY)):
    winners=np.argsort(-y[:,:,h],axis=1,kind='stable')[:,:24]
    top[sl,h,f]=s['receptor'][winners]
 assert np.isfinite(dest).all()
 dest.flush();del dest;temp.replace(path)
 compressed(packet,top=top,prior=s['probes'],opponents=s['receptor'][s['probes']],weights=s['intensity'],
           receptor=s['receptor'],support=s['support'],mass=s['weight'],rates=s['responses'])
 done(record.stem,[packet],configuration=cfg,signature=stamp,grid=sha(path),shape=shape,
    checkpoint_digests=[u[2]for u in blocks],seconds=time.time()-started)
 log('signed pair scores',view,shape,round(time.time()-started,1))

def fixture():
 assert not ON_CX3
 rng=np.random.default_rng(55733);n=23;p=17;size=412;m=42
 x=angular(rng.normal(size=(size,p)).astype('f'))
 y=rng.normal(size=(size,len(CHANNELS))).astype('f');y[:,0]=1.
 z=dict(lig=np.arange(size),receptor=np.arange(n),target=np.r_[np.arange(n),rng.integers(0,n,size-n)],
  y=y,weight=(.2+rng.random(size)).astype('f'),degree=np.ones(size,'i4'))
 count,scale,output,w=statistics(z)
 s=systems(x,z,count,scale,output,w)
 rows=angular(rng.normal(size=(m,p)).astype('f'))
 ids=np.stack([rng.choice(n,size=K,replace=False)for _ in range(m)])
 intensity=rng.random(size=ids.shape).astype('f');intensity/=intensity.sum(1,keepdims=True)
 s.update(molecules=rows,receptor=z['receptor'],responses=output,probes=ids,intensity=intensity,relabel=rng.permutation(n))
 lam=PENALTY/p;inv=shared(s,lam)
 direct={}
 for a in range(n):
  u,b=coefficients(a,s,inv,lam,True)
  direct[a]=contrast(rows,u,b)
  for i in [0,1,n-1]:
   keep=(z['target']==a)|(z['target']==i)
   if a==i:continue
   # Independent explicit augmented design with unpenalized intercept.
   inputs=np.column_stack((x[keep],np.ones(int(keep.sum()))))
   target=z['target'][keep]
   response=np.where(target[:,None]==a,-y[keep],y[keep])
   sample=z['weight'][keep]/scale[target]
   reg=np.diag(np.r_[np.full(p,lam),0.])
   coeff=np.linalg.solve(inputs.T@(inputs*sample[:,None])+reg,inputs.T@(response*sample[:,None]))
   np.testing.assert_allclose(coeff,np.vstack((u[i,1],b[i,1])),atol=2.e-5)
 for i in range(n):
  a=i//2
  np.testing.assert_allclose(direct[i][:,a],-direct[a][:,i],atol=1.e-5)
 plan=assignment(ids)
 folder=CACHE/'solver_check'
 signature=digest(rows)+sha(Path(__file__))
 parts=solve_blocks(plan,s,folder,signature,inv,lam)
 v,h=combine(parts,s)
 again=solve_blocks(plan,s,folder,signature,inv,lam)
 assert parts[0][2]==again[0][2]
 for i in range(8):
  for t in (ids[i,0],ids[i,1],0,n-1):
   use=ids[i]!=t
   first=ids[i,use][0]
   np.testing.assert_allclose(h[i,t],direct[first][i,t,:,:2].astype('f2'),atol=1.e-5)
   score=np.stack([direct[a][i,t]for a in ids[i,use]]).astype('f2').astype('f')
   raw=np.concatenate((score,expit(2.8*score[:,:,1:2])),axis=2)
   np.testing.assert_allclose(np.average(raw,axis=0,weights=intensity[i,use]),v[i,t],atol=2.e-6)
 print('verified augmented weighted normal equations, sign reversal, anchor exclusion and checkpoint replay',v.shape,h.shape)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else solve(VIEWS[SLOT-1])

