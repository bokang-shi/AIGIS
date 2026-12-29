"""Distance-controlled, pharmacophore-sensitive molecular views for independent retrieval.

The same registered historical chemistry and eligibility apply to all arms.
No observation labels or protein identifiers enter this feature extraction.
"""
from spatial_build18 import *
from scipy.spatial.distance import squareform
import ctypes as ct,shutil,subprocess
CPP=HERE/'spatial_views18.cpp'
VIEWS=('graph','first','ensemble','matched')
DIM=1296
BINS=np.asarray([1.20,2.03,2.94,3.94,5.03,6.30,7.92,9.95,12.86,16.95],'d')
def binary():
 compiler=os.environ.get('CXX')or shutil.which('g++')
 if not compiler and os.name=='nt':compiler=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 if not compiler:raise RuntimeError('compiler required')
 version=subprocess.run([compiler,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
 key=hashlib.sha256((version+sha(CPP)).encode()).hexdigest()[:18]
 folder=CACHE/'native'/key;folder.mkdir(exist_ok=True,parents=True)
 target=folder/('shape.dll'if os.name=='nt'else'shape.so')
 if not target.exists():
  import uuid
  tmp=target.with_name(uuid.uuid4().hex+'_'+target.name)
  flags=['-O3','-std=c++17','-fopenmp','-ffp-contract=off','-shared','-static'if os.name=='nt'else'-fPIC']
  env=os.environ.copy();env.update(TMPDIR=str(folder),TEMP=str(folder),TMP=str(folder))
  env['PATH']=str(Path(compiler).parent)+os.pathsep+env['PATH']
  subprocess.run([compiler,*flags,str(CPP),'-o',str(tmp)],check=True,env=env)
  tmp.replace(target)
 lib=ct.CDLL(str(target))
 f=lib.spatial_features
 f.argtypes=[ct.c_int]*4+[ct.c_void_p]*8;f.restype=ct.c_int
 return f,dict(source=sha(CPP),library=sha(target),compiler=version)
def evaluate(f,data):
 n=len(data['count'])
 assert np.all(data['status']==1)
 fields=[]
 for name in ('atoms','count','distance','feature','xyz','seed'):
  dtype,shape=SCHEMA[name]
  x=np.ascontiguousarray(data[name])
  assert x.shape==(n,)+shape and x.dtype==np.dtype(dtype)
  fields.append(x)
 values=np.empty((n,len(VIEWS),DIM),'f');diag=np.empty((n,2),'f')
 status=f(n,THREADS,DIM,len(VIEWS),*(v.ctypes.data for v in (*fields,values,diag)))
 assert not status and np.isfinite(values).all()and np.isfinite(diag).all()
 assert (values>=0.).all()and (diag>=0.).all()and (diag[:,0]<=1.).all()
 target=np.where(data['atoms']>=3,1.,.5)
 np.testing.assert_allclose(np.sum(values*values,axis=2),np.broadcast_to(target[:,None],values.shape[:2]),rtol=2.e-6,atol=1.e-6)
 return values,diag
def subset(z,idx):return {k:v[idx]for k,v in z.items()}
def shuffle(seed,graph):
 order=np.arange(len(graph))
 for level in np.unique(graph):
  v=np.flatnonzero(graph==level)
  for j in range(len(v)-1,0,-1):
   seed^=(seed<<13)&0xffffffff;seed^=seed>>17;seed^=(seed<<5)&0xffffffff
   i=seed%(j+1);order[v[j]],order[v[i]]=order[v[i]],order[v[j]]
 np.testing.assert_array_equal(graph[order],graph)
 return order
def manual(flat,flags):
 n=len(flags);score=np.zeros(DIM,'d')
 dist=squareform(flat)
 code=np.unpackbits(np.asarray(flags,'u1')[:,None],axis=1,bitorder='little')
 arms=[np.flatnonzero(v)for v in code]
 tag=np.where((flags&17)>0,0,np.where((flags&34)>0,1,np.where((flags&4)>0,2,3)))
 def tri(i,j):
  a=np.minimum(i,j);b=np.maximum(i,j)
  return b*(b+1)//2+a
 for i in range(n):
  for j in range(i+1,n):
   l=np.searchsorted(BINS,dist[i,j]).clip(1,len(BINS)-1)
   a=((dist[i,j]-BINS[l-1])/(BINS[l]-BINS[l-1])).clip(0.,1.)
   m=1./(len(arms[i])*len(arms[j]))
   for t in arms[i]:
    for u in arms[j]:score[tri(t,u)*10+l-1:tri(t,u)*10+l+1]+=np.asarray([1.-a,a])*m
  l,r=np.triu_indices(n,1);ok=(l!=i)&(r!=i);l,r=l[ok],r[ok]
  if not len(l):continue
  group=3*tag+(dist[i].astype('f')>np.float32(3.45))+(dist[i].astype('f')>np.float32(6.8))
  x,y=dist[i,l],dist[i,r]
  angle=((x*x+y*y-dist[l,r]**2)/(2.*x*y)).clip(-1.,1.)
  b=360+3*(tag[i]*78+tri(group[l],group[r]))
  np.add.at(score,b+1,1.-abs(angle))
  np.add.at(score,b+2*(angle>0),abs(angle))
 score[:360]*=.5/score[:360].sum()
 if n>2:score[360:]*=.5/score[360:].sum()
 return score
def verify(f,z):
 data=subset(z,np.arange(min(len(z['status']),8)))
 values,diagnostics=evaluate(f,data)
 idx=[1,0,3,1]
 repeat=subset(data,idx)
 repeat['xyz']=-repeat['xyz'][:,:,:,[1,2,0]]
 changed,check=evaluate(f,repeat)
 np.testing.assert_array_equal(changed,values[idx]);np.testing.assert_array_equal(check,diagnostics[idx])
 for i in [0,2,3]:
  n=int(data['atoms'][i]);nc=int(data['count'][i])
  flags=data['feature'][i,:n]
  g=data['distance'][i,:n*(n-1)//2]
  order=shuffle(int(data['seed'][i]),g)
  # Match the distance arithmetic at exact radial shell boundaries.
  rows=[(np.sqrt(pdist(x.astype('d'),'sqeuclidean').astype('f'))*np.float32(.01)).astype('d')for x in data['xyz'][i,:nc,:n]]
  controls=[d[order]for d in rows]
  q=np.stack([manual(d,flags)for d in rows])
  outcomes=np.stack([manual(1.43*g.astype('d')**.84,flags),q[0],q.mean(0),np.mean([manual(d,flags)for d in controls],axis=0)])
 
  np.testing.assert_allclose(values[i]**2,outcomes,atol=2.e-6,rtol=2.e-5)
  np.testing.assert_allclose(diagnostics[i],[np.mean(order!=np.arange(len(g))),np.mean(abs(np.asarray(controls)-rows))],atol=2.e-5)
 log('scalar-verified graph, primary, ensemble and rearranged descriptors')
def source(slot):
 cfg,key=registration(slot)
 receipt=REPORT/f'spatial_build_{slot}.json';record=json.loads(receipt.read_text())
 assert record['key']==key and record['configuration']==cfg and record['labels']==0
 path=FULL/f'structures_{slot}.npz'
 assert record['files'][path.name]==sha(path)
 z=read(path);np.testing.assert_array_equal(z['address'],plan()[slot])
 return z,sha(receipt)
def targets(slot):
 return CACHE/'representations'/f'views_{slot}.npy',FULL/f'views_{slot}.npz'
def run_views(slot):
 assert ON_CX3 and slot in range(PARTS)
 start=time.time()
 z,parent=source(slot)
 ok=np.flatnonzero(z['status']==1)
 v=subset(z,ok);del z
 f,kernel=binary()
 output,metadata=targets(slot)
 output.parent.mkdir(exist_ok=True,parents=True)
 temp=output.with_suffix('.partial.npy')
 shape=(len(ok),len(VIEWS),DIM)
 arr=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=shape)
 perturb=np.empty((len(ok),2),'f')
 verify(f,v)
 for i in range(0,len(ok),768):
  sl=slice(i,min(i+768,len(ok)))
  block,diag=evaluate(f,subset(v,sl))
  arr[sl]=block
  perturb[sl]=diag
 arr.flush()
 rep=np.asarray([0,len(ok)-1,len(ok)//5,1,0])
 test,diag=evaluate(f,subset(v,rep))
 np.testing.assert_array_equal(test.astype('f2'),arr[rep])
 np.testing.assert_array_equal(perturb[rep],diag)
 del arr;temp.replace(output)
 compressed(metadata,perturb=perturb,address=v['address'],count=v['count'],atoms=v['atoms'],summary=v['summary'])
 done('spatial_views_'+str(slot),[metadata],labels=0,shape=shape,views=VIEWS,worker=sha(Path(__file__)),
   kernel=kernel,matrix=sha(output),parent=parent,seconds=time.time()-start,median_perturbation=np.median(perturb,axis=0).tolist())
 log('sealed conformer vectors',shape,time.time()-start)
def fixture():
 assert not ON_CX3
 _,sig=registration(0)
 z=read(CACHE/sig[:16]/'0.npz');validate_block(z)
 real=subset(z,np.flatnonzero(z['status']==1))
 f,c=binary();verify(f,real)
 n=800;ix=np.arange(n)%len(real['status'])
 t=time.time()
 values,_=evaluate(f,subset(real,ix))
 print('descriptor timing',n,round(time.time()-t,2),c)
 assert np.any(values[:,0]!=values[:,2])
if __name__=='__main__':fixture()if '--fixture'in sys.argv else run_views(SLOT-1)
