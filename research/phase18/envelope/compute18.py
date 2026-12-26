"""Project query neighbourhoods. Cross-check the native kernel against unpacked bits."""
from bank18 import *
import subprocess,ctypes as ct,shutil
CPP=HERE/'projection18.cpp'
COLS=('support','nearest','tilt_mean','level','vote','conflict','segment','segment_delta','separation','hull','gain','ess','union','intersection','union_excess','intersection_excess','signed_weight','average_gram')
N=len(COLS)
def kernel():
 cxx=shutil.which('g++') or r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 flags=['-std=c++17','-O3','-march=native','-ffp-contract=off','-shared','-Wall']
 env=os.environ.copy();env['PATH']=str(Path(cxx).parent)+os.pathsep+env['PATH']
 version=subprocess.check_output([cxx,'--version'],env=env,text=True).splitlines()[0]
 code=hashlib.sha256((' '.join(flags)+version+sha(CPP)).encode()).hexdigest()[:18]
 name=ROOT/('geometry_'+code+('.dll'if os.name=='nt'else'.so'))
 if not name.exists():
  cmd=[cxx,str(CPP),*flags]+(['-static']if os.name=='nt'else['-fPIC'])
  f=tmp(name);subprocess.run([*cmd,'-o',str(f)],env=env,check=True);f.replace(name)
 dll=ct.CDLL(str(name));op=dll.score18
 op.argtypes=[ct.c_int]+[ct.c_void_p]*9;op.restype=ct.c_int
 return op,dict(compiler=version,flags=flags,sha_cpp=sha(CPP),build=sha(name),arch=os.getenv('PROCESSOR_IDENTIFIER'))
def independent(q,arrays,i,mask,signed):
 ids,first=np.unique(i[i>=0],return_index=True)
 flags=mask[i>=0][first]
 signs=((flags&53)>0).astype('i2')-((flags&74)>0).astype('i2')
 labels={};dup=[]
 for k,h in enumerate(ids):
  raw=arrays[int(h>=SHIFT)][h-SHIFT if h>=SHIFT else h].tobytes()
  if raw not in labels:labels[raw]=k;dup.append(k)
  elif signs[labels[raw]]!=signs[k]:signs[labels[raw]]=0
 ids=ids[dup];signs=signs[dup]
 if signed:
  keep=signs==signed;ids=ids[keep];signs=signs[keep]
 if not len(ids):return np.zeros(N)
 rows=np.array([arrays[int(u>=SHIFT)][u-SHIFT if u>=SHIFT else u] for u in ids])
 t=np.unpackbits(q,axis=-1).astype(bool);x=np.unpackbits(rows,axis=-1).astype(bool)
 def sim(a,b):
  return (((a&b).sum(-1)/(a|b).sum(-1).clip(1))*[.56,.11,.11,.11,.11]).sum(-1)
 s=sim(t,x);top=s.max();gram=sim(x[:,None],x[None,:]);np.fill_diagonal(gram,1.)
 v=np.exp(11.*(s-top));w=v/v.sum();idx=np.where(s>=top-1.e-12)[0][0]
 best=top;sep=0.;u=vmax=0.;c=cmax=0.
 prob=np.zeros(len(s));prob[idx]=1.
 i,j=np.tril_indices(len(s),-1)
 if i.size:
  a=sim(t,x[i]|x[j]);b=sim(t,x[i]&x[j])
  u=a.max();c=b.max();vmax=max(0.,(a-np.maximum(s[i],s[j])).max());cmax=max(0.,(b-np.maximum(s[i],s[j])).max())
  d=1.-gram[i,j]
  wt=(.5+.5*(s[j]-s[i])/np.maximum(1.e-9,d)).clip(0.,1.)
  logits=(1.-wt)*s[i]+wt*s[j]+d*wt*(1.-wt)
  k=np.where(logits>=logits.max()-1.e-12)[0][0]
  if logits[k]>best+1.e-14:
   prob.fill(0);prob[i[k]]=1.-wt[k];prob[j[k]]=wt[k]
   best=logits[k];sep=d[k]
 for it in range(16):
  grad=s-gram@prob;l=np.where(grad>=grad.max()-1.e-12)[0][0];dist=-prob.copy();dist[l]+=1.
  if grad@dist<=1.e-7 or dist@gram@dist<1.e-10:break
  prob+=min(1.,(grad@dist)/(dist@gram@dist))*dist
 f=prob@s+.5*(1.-prob@gram@prob)
 return np.array([len(s),top,w@s,np.log(v.sum()),w@signs,(signs==0).sum(),best,best-top,sep,f,f-best,1./(prob@prob),u,c,vmax,cmax,prob@signs,gram[i,j].mean()if i.size else 0.])
def run(quick):
 if stampfile('geometry').exists():bind('geometry');return
 assert LOCAL
 b=bind('bank');u=bind('polarity')
 assert sha(stampfile('bank'))==u['history']
 z=bank()
 for p in BANKS:assert sha(p)==b['historical'][p.relative_to(CORE).as_posix()]
 arrays=[np.load(f,mmap_mode='r')for f in BANKS]
 z0=read(ROOT/'neighbours.npz','refs','scores')
 refs=z0['refs'];weights=z0['scores'];mask=read(ROOT/'roles.npz')['role']
 op,meta=kernel();val=np.zeros((len(refs),6,N),'f');err=0.;audit=np.zeros(2,'d')
 perm=np.argsort(z['native'].ravel(),kind='stable')
 if quick:perm=perm[np.linspace(0,len(perm)-1,1024,dtype=int)]
 stamp('project',len(perm),'positions');t=time.time()
 for j in range(0,len(perm),4096):
  p=perm[j:j+4096];qid=(p//WIDTH).astype('i4')
  drift=np.zeros(3,'d');block=np.zeros((len(p),6,N),'f')
  args=[qid,z['fp'],*arrays,refs[p],mask[p],weights[p],block,drift]
  assert all(a.flags.c_contiguous for a in args)
  ret=op(len(p),*(x.ctypes.data for x in args))
  if ret:raise RuntimeError(('native geometry',ret))
  assert drift[0]<5.e-7,drift
  err=max(err,drift[0]);audit+=drift[1:];val[p]=block
  if j%32768==0:stamp('finished',j+len(p),round(err,10),round(time.time()-t,1))
 assert np.isfinite(val).all()and np.array_equal(val[:,0,0],val[:,3,0])
 assert np.array_equal(val[:,1,0],val[:,4,0])and np.array_equal(val[:,2,0],val[:,5,0])
 assert np.array_equal(val[:,0,9],val[:,3,9])
 assert np.array_equal(val[:,0,0],val[:,1,0]+val[:,2,0]+val[:,0,5])
 ncheck=0;dif=0
 for i in np.random.default_rng(3221).choice(perm,size=18 if quick else 80,replace=False):
  for k,sign in enumerate((0,1,-1)):
   ref=independent(z['fp'][i//WIDTH],arrays,refs[i].ravel(),mask[i].ravel(),sign)
   np.testing.assert_allclose(val[i,k],ref,atol=1.e-5,rtol=1.e-5)
   dif=max(dif,float(np.abs(val[i,k]-ref).max()));ncheck+=1
 stamp('independent checks',ncheck,dif)
 if not quick:
  p=ROOT/'geometry.npz';compressed(p,x=val,features=np.array(COLS))
  archive('geometry',[p],code=sha(Path(__file__)),inputs=[sha(stampfile(k))for k in ('bank','polarity')],
      build=meta,donor_drift=err,collapsed=int(audit[0]),conflicts_on_collapse=int(audit[1]),validation_drift=dif,validation_checks=ncheck*N,seconds=time.time()-t)
if __name__=='__main__':run('--probe'in sys.argv)
