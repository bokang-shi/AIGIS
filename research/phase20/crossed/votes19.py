"""Nested paired votes under simultaneous ligand and receptor cluster holds."""
from reference19 import *
import sys,time,ctypes as ct,subprocess,argparse
from threadpoolctl import threadpool_limits
BASE=X/'results/crossed/votes01'
threads=int(os.getenv('THREADS','2'))
CHEM={'bindingdb':'415d4131229939b918f65ebb54b86568ee63445d3537d331b8d6fd90affb41ca','biosnap':'9eedf5074742dc85206784e5e28d90c014dd7302d90c1f60d0b11a62a1447dab'}
def setup():
 p=Path(os.environ['TMPDIR'])/('paired'+str(os.getpid())+'.so')
 subprocess.run(['g++','-O3','-march=native','-fopenmp','-fPIC','-shared','-std=c++14','-fno-strict-aliasing',str(ROOT/'kernel19.cpp'),'-o',str(p)],check=True)
 lib=ct.CDLL(str(p));lib.fp.argtypes=[ct.c_int]*4+[ct.c_void_p]*2;lib.fp.restype=ct.c_int
 lib.evidence.argtypes=[ct.c_int]*6+[ct.c_void_p]*4;lib.evidence.restype=ct.c_int
 return lib
def gram(a):
 v=np.asarray(a,'f').copy()
 v=np.nan_to_num(v)
 v/=np.maximum(1e-6,np.linalg.norm(v,axis=1,keepdims=True))
 return v@v.T
def features(tag,lib):
 t=D/(tag+'.npz')
 m=X/'inputs/chemistry'/(tag+'_molformer.npz')
 assert sha(m)==CHEM[tag]
 mol=array(m)
 vv=array(t,['bits','graph','ph','esm','tr','quad'])
 b=np.ascontiguousarray(vv['bits'],'u1');n,p,l=b.shape;assert l%8==0
 sim=np.empty((n,n),'f');assert lib.fp(n,p,l,threads,b.ctypes.data,sim.ctypes.data)==0
 # Independent fingerprint identity check, including empty-bit vectors.
 for a,j in [(0,0),(5,43),(7,110),(8,58),(32,740),(137,151)]:
  v=np.unpackbits(b[a]&b[j],axis=-1).sum(1)/np.unpackbits(b[a]|b[j],axis=-1).sum(1).clip(1)
  assert abs(v.mean()-sim[a,j])<2e-6
 d={'fp':sim,'graph':gram(vv['graph'][:,1])}
 for key,k in [('middle',1),('end',-1)]:
  x=gram(mol['multi'][:,k]);bad=mol['valid']==0
  x[bad]=sim[bad];x[:,bad]=sim[:,bad]
  d[key]=x
 x=gram(mol['base'][:,1]);bad=~mol['raw_valid']
 x[bad]=sim[bad];x[:,bad]=sim[:,bad];d['raw']=x
 prot={'esm':gram(vv['esm'][:,1]),'protbert':gram(vv['ph'])}
 a=D/(tag+'_intrinsic.npz');assert sha(a)==get(ROOT/'intrinsic.json')[a.name]['sha']
 loc=array(a,['local'])['local'].astype('f');inv=loc.diagonal().clip(1.)**-.5
 prot['local']=loc*inv[None,:]*inv[:,None]
 prot['pattern']=.6*vv['quad']+.4*vv['tr']
 assert all(np.isfinite(v).all()for v in [*d.values(),*prot.values()])
 return d,prot
def labels(d,p):
 names=[*d,*p,*['null_'+k for k in p]]
 columns=[]
 for k in names:
  columns.extend(k+'.'+t for t in ('y','lig','target','err','corrected','size','high'))
 for key in names[len(d):]:
  for a in d:
   columns.extend(a+'+'+key+'.'+t for t in ('y','lig','target','err','corrected','sharp','delta','z','pos','neg','lift','high','size','freq'))
 return columns
def axes(z,ix):
 y=z['y'][ix].astype('f');assert 0<y.sum()<len(y)
 biases=[];mass=1.
 for key in ('drug','t'):
  _,i,count=np.unique(z[key][ix],return_counts=True,return_inverse=True);i=i.ravel()
  # Remove an observation's own label before measuring its residual.
  est=(np.bincount(i,weights=y)[i]-y+.85*y.mean())/(count[i]-1+.85)
  biases.append(est);mass=mass*count[i]
 lig,target=biases
 return np.ascontiguousarray(np.column_stack([y,lig,target,y-.5*(lig+target),y-lig-target+y.mean(),mass**-.35]),'f')
def calc(lib,z,d,p,r,q,columns,seed,check):
 for k in ('drug','t','dc','tc'):assert not np.intersect1d(z[k][r],z[k][q]).size,k
 ref=axes(z,r)
 swap=np.ascontiguousarray(np.random.default_rng(seed).permutation(len(r)),'i4')
 out=np.empty((len(q),len(columns)),'f')
 for i in range(0,len(q),192):
  idx=q[i:i+192];x=out[i:i+192]
  views=np.empty((len(idx),len(d)+len(p),len(r)),dtype='f')
  for j,(key,m)in enumerate([('drug',v)for v in d.values()]+[('t',v)for v in p.values()]):
   views[:,j]=m[z[key][idx,None],z[key][None,r]]
  def call(v,o):
   assert all(t.flags.c_contiguous for t in (v,ref,swap,o))
   assert not lib.evidence(len(o),len(r),len(d),len(p),len(columns),threads,v.ctypes.data,ref.ctypes.data,swap.ctypes.data,o.ctypes.data)
  call(views,x)
  if i==0 and check:
   u=np.empty((1,len(columns)),'f');call(views[:1],u)
   np.testing.assert_allclose(x[0],u[0],rtol=0,atol=1.e-6)
   # Independent NumPy reimplementation of a direct and a joint vote and a class lift.
   sd=lambda v:np.exp(.79*np.clip((v-v.mean())/max(v.std(),.0001),-6.,6.5))
   a=sd(views[0,0].astype(float));b=sd(views[0,len(d)].astype(float));w=ref[:,-1]
   assert abs(np.average(ref[:,0],weights=w*a)-x[0,0])<2.e-5
   j=columns.index('fp+esm.y')
   np.testing.assert_allclose(np.average(ref[:,:5],axis=0,weights=w*a*b),x[0,j:j+5],atol=2.e-5)
   pos=ref[:,0]>0
   def lift(i):return np.log(w[i].sum()*(w*a*b)[i].sum()/((w*a)[i].sum()*(w*b)[i].sum()))
   assert abs(lift(pos)-lift(~pos)-x[0,j+10])<2.e-5
 assert np.isfinite(out).all()
 return out
def run(cfg):
 k=cfg.slot-1;tag=TAGS[k//6];seed=SEEDS[k%6];ident=tag+'_'+str(seed)
 z=pack(tag,seed);v=D/('nested_'+ident+'.npz')
 assert sha(v)==get(ROOT/'nested_inputs.json')[v.name]['sha']
 start=time.perf_counter();lib=setup()
 with threadpool_limits(limits=threads,user_api='blas'):d,p=features(tag,lib)
 names=labels(d,p);code={f:sha(ROOT/f)for f in ('kernel19.cpp','votes19.py','reference19.py')}
 out=BASE/('pilot'if cfg.pilot else 'features')/ident
 print('ready',ident,len(names),time.perf_counter()-start,flush=True)
 with np.load(v)as raw:
  for i in range(16):
   if cfg.pilot and i!=0:continue
   f=out/f'cell{i:02d}.npz';record=f.with_suffix('.json')
   if record.exists():
    h=get(record);assert sha(f)==h['hash']and h['code']==code and h['molecular']==CHEM[tag]
    continue
   key=str(i//4)+str(i%4)
   r=raw['r'+key];q=raw['i'+key];g=raw['episode'+key]
   assert np.array_equal(q,np.flatnonzero(z['fold']==i))
   assert np.array_equal(r,np.flatnonzero((z['fold']//4!=i//4)&(z['fold']%4!=i%4)))
   y=g[:len(r)];assert np.array_equal(np.unique(y),np.arange(9)) and np.all(g[len(r):]==9)
   x=np.empty((len(g),len(names)),'f');seen=np.zeros(len(g),'i4')
   for j in range(10):
    use=r[(y//3!=j//3)&(y%3!=j%3)]if j<9 else r
    ix=np.flatnonzero(g==j)
    test=r[ix] if j<9 else q
    x[ix]=calc(lib,z,d,p,use,test,names,3119+seed+i*10+j,i==0 and j in (0,9))
    seen[ix]+=1
   assert np.all(seen==1)
   save(f,rows=np.r_[r,q],fold=g,columns=names,values=x,base=raw['x'+key],prior=raw['names'])
   info=dict(code=code,hash=sha(f),molecular=CHEM[tag],tag=tag,seed=seed,cell=i,job=os.getenv('PBS_JOBID'),release=os.getenv('REL'),
       train=len(r),test=len(q),elapsed=time.perf_counter()-start)
   t=record.with_suffix('.saving');t.write_text(json.dumps(info,indent=1)+'\n');t.replace(record)
   print(i,len(q),round(info['elapsed'],2),f.stat().st_size,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,default=int(os.getenv('SLOT',1)));p.add_argument('--pilot',action='store_true')
 run(p.parse_args())
