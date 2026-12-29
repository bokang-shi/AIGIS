"""Independent paired-profile scoring with an outcome-blind CPU kernel."""
from addresses import *
import ctypes as ct,subprocess,shutil
from functools import lru_cache
CPP=ZONE/'panels.cpp'
ARCHIVE=DEST/'profiles.npz'
CARD=LOG/'profiles.json'
COMMON=['peak','next','mean','concentration','reversible','quantitative']
LABELS=('prior','programme','local','null0','null1','null2')
VALUE=['a','b','both','da','db','gap']
SCHEMA=COMMON+[g+'_'+c for g in LABELS for c in (VALUE+(['reversal']if g not in LABELS[:2]else []))]
DEPTH=len(SCHEMA)
GRID=32760
assert DEPTH==46 and len(set(SCHEMA))==DEPTH
@lru_cache(1)
def binary():
 c=shutil.which('g++')
 if not c and os.name=='nt':c=r'C:\rtools45\x86_64-w64-mingw32.static.posix\bin\g++.exe'
 version=subprocess.run([c,'--version'],check=True,text=True,capture_output=True).stdout.splitlines()[0]
 lib=DEST/('paired_'+sha(CPP)[:12]+('.dll'if os.name=='nt'else '.so'))
 flags=['-std=c++17','-O3','-ffp-contract=off','-mpopcnt','-fopenmp','-shared','-static'if os.name=='nt'else'-fPIC']
 if not lib.exists():
  env=os.environ.copy();env.update(TMPDIR=str(DEST),TEMP=str(DEST),TMP=str(DEST))
  env['PATH']=str(Path(c).parent)+os.pathsep+env['PATH']
  piece=DEST/(str(os.getpid())+'_'+lib.name)
  subprocess.run([c,*flags,str(CPP),'-o',str(piece)],check=True,env=env)
  piece.replace(lib)
 c=ct.CDLL(str(lib));run=c.score
 run.argtypes=[ct.c_int]*5+[ct.c_void_p]*14;run.restype=ct.c_int
 return run,dict(implementation=sha(CPP),compiler=version,flags=flags,library=sha(lib))
def historical(d,v):
 lig,ids=np.unique(d['lig'],return_inverse=True)
 ptr=np.r_[v['start'],len(ids)].astype('i4')
 assert np.all(np.diff(ptr)>0)
 packed=np.empty((len(lig),5,256),'u1')
 checked(FP,FP_SHA)
 for i in range(0,len(lig),2048):
  z=np.load(FP,mmap_mode='r')
  assert z.shape==(658360,5,256)and z.dtype==np.dtype('u1')
  packed[i:i+2048]=z[lig[i:i+2048]]
  del z
 a=dict(bank=packed,idx=ids.ravel().astype('i4'),ptr=ptr)
 assert np.array_equal(lig[a['idx']],d['lig'])
 return a
def evaluate(d,a,x,perms,off,row):
 run,_=binary()
 assert x.ndim==3 and x.shape[1:]==(5,256)
 n=len(d['lig']);m=len(row);p=len(off)-1
 assert len(a['ptr'])==p+1 and len(perms)==n and perms.shape[1]==3
 assert a['ptr'][-1]==n and off[-1]==m
 assert np.all(np.diff(off)>=0)and np.all(np.diff(a['ptr'])>0)
 res=np.empty((m,DEPTH),'f')
 if len(row)==0:return res
 arrays=(a['bank'],x,a['idx'],d['study'],a['ptr'],d['sign'].astype('i4'),d['width'],
         d['exact'].astype('i4'),d['delta'],d['pivot'],perms,off,row,res)
 for v,t in zip(arrays,('u1','u1','i4','i4','i4','i4','i2','i4','f','f','i4','i4','i4','f'),strict=True):
  assert v.dtype==np.dtype(t) and v.flags.c_contiguous,(v.shape,t,v.dtype)
 rc=run(len(a['bank']),len(x),n,p,m,*[v.ctypes.data for v in arrays])
 assert rc==0,rc
 assert np.isfinite(res).all() and res.max()<=1.00001 and res.min()>=-1.00001
 return res
def normalize(y,x):return np.sum(y*x[:,None],axis=0)/np.sum(x)
def python(d,a,x,perms,p,q):
 lo,hi=a['ptr'][p:p+2]
 idx=np.arange(lo,hi);row=a['idx'][idx]
 fp=a['bank'][row];target=x[q]
 numer=np.unpackbits(fp&target,axis=2).sum(2).astype('d')
 denom=np.unpackbits(fp|target,axis=2).sum(2).clip(1)
 sim=numer/denom;s=np.sqrt(sim[:,0]*sim[:,1:].mean(1))
 signal=d['sign'][idx];A=(signal//2).astype('d');B=(signal%2).astype('d')
 mask=d['exact'][idx]
 delta=d['delta'][idx].astype('d')
 pivot=d['pivot'][idx].astype('d')
 evidence=np.column_stack([A,B,A*B,mask*(np.tanh((pivot+delta/2.)/1.15)-(2*A-1.)),
           mask*(np.tanh((pivot-delta/2.)/1.15)-(2*B-1.)),mask*np.tanh(delta/1.3)])
 accum=[];motion=[];peaks=[];confidence=[];weight=[];w0=[]
 for group in np.unique(d['study'][idx]):
  r=np.flatnonzero(d['study'][idx]==group)
  size=len(r);u=np.exp(16*s[r])
  prior=np.sqrt(size/(size+2.)/(1.+d['width'][idx[r]].mean()/8.))
  w=prior*np.exp(12*s[r]).mean()
  w0.append(prior);weight.append(w);peaks.append(s[r].max())
  current=[evidence[r].mean(0)];ma=[];mixed=False
  for trial in [r,*list((perms[idx[r]]-lo).T)]:
   profile=evidence[trial];current.append(normalize(profile,u))
   y=profile[:,0]-profile[:,1]
   mixed=((y>0).any()and (y<0).any())
   if mixed:
    plus=u[y>0].mean();minus=u[y<0].mean()
    ma.append((plus-minus)/(plus+minus))
   else:ma.append(0.)
  confidence.append([mixed,mask[r].mean()]);motion.append(ma)
  accum.append(current)
 accum=np.asarray(accum);vote=np.asarray(motion)
 w=np.asarray(weight);ws=w/w.sum();conf=np.asarray(confidence)
 reverse=ws*conf[:,0];top=sorted(peaks+[0.])
 extra=[top[-1],top[-2],ws@peaks,ws@ws,ws@conf[:,0],ws@conf[:,1]]
 forecast=[extra,normalize(accum[:,0],np.array(w0)),normalize(accum[:,0],w)]
 for j in range(4):
  forecast.extend([normalize(accum[:,j+1],w),[reverse@vote[:,j]/max(reverse.sum(),1.e-12)]])
 return np.concatenate(forecast)
def tests(d,v,a,x,perms,off,row,y,small):
 g=np.random.default_rng(4031)
 dense=np.flatnonzero((v['reversing']>0)&(np.diff(off)>0))
 rare=np.flatnonzero((v['observations']==1)&(np.diff(off)>0))
 p=g.choice(np.r_[dense,rare],32 if small else 144,replace=False)
 original=np.arange(len(v['pair']))
 keep=np.sort(np.unique(np.r_[p,np.argmax((v['observations']*np.sign(np.diff(off))).astype('i8'))]))
 hit=np.array([g.integers(off[i],off[i+1])for i in keep])
 err=0.
 for t,j in zip(keep,hit,strict=True):
  independent=python(d,a,x,perms,t,row[j])
  np.testing.assert_allclose(independent,y[j],rtol=1.e-6,atol=1.e-6)
  err=max(err,float(np.max(np.abs(independent-y[j]))))
 # Recompute the same addresses under independent batching and reversed input.
 reverse=np.ascontiguousarray(x[::-1])
 reduced=np.r_[0,np.isin(original,keep).cumsum()].astype('i4')
 alt=evaluate(d,a,reverse,perms,reduced,(len(x)-1-row[hit]).astype('i4'))
 np.testing.assert_array_equal(alt,y[hit])
 return dict(cells=len(keep)*DEPTH,profiles=len(keep),maximum_error=err,reordered=digest(alt))
def key(index,questions):
 # Packed address is a mathematical tuple. Protein pairs are canonical.
 return index.astype('i8')*N+questions
def load_scores():
 note=json.loads(CARD.read_text())
 assert note['operation']==sha(Path(__file__))and note['addresses']==sha(ZONE/'addresses.py')
 assert note['source']==sha(ZONE/'sources.py') and note['native']['implementation']==sha(CPP)
 assert note['events']==sha(BOOK)
 assert note['files'][ARCHIVE.name]==sha(ARCHIVE) and note['signal_names']==SCHEMA and note['grid']==GRID
 return read(ARCHIVE)
def main(test):
 _,binary0=binary()
 d,v=verify()
 off,row,proof=access(v);perms,note=permute(d)
 a=historical(d,v);x=read(checkfile(EVENTS),'fp')['fp']
 if test:
  ok=np.arange(len(v['pair']))%120==0
  drop=np.repeat(ok,np.diff(off))
  off=np.r_[0,(np.diff(off)*ok).cumsum()].astype('i4');row=row[drop]
 start=time.monotonic();log('scoring',len(row),host())
 y=evaluate(d,a,x,perms,off,row)
 timing=time.monotonic()-start;log('elapsed',timing,'seconds, RAM',host())
 checks=tests(d,v,a,x,perms,off,row,y,test)
 print(checks)
 if test:return
 del a,x;gc.collect()
 raw=np.empty_like(y,dtype='i2')
 for i in range(0,len(raw),8192):
  r=slice(i,i+8192);raw[r]=np.rint(y[r]*GRID).astype('i2')
  assert np.abs(raw[r].astype('f')/GRID-y[r]).max()<.000016
 del y;gc.collect()
 assert not ARCHIVE.exists()
 compressed(ARCHIVE,packed=np.ascontiguousarray(raw.T),ptr=off,queries=row,pairs=v['pair'])
 scorecards('profiles',[ARCHIVE],operation=sha(Path(__file__)),addresses=sha(ZONE/'addresses.py'),native=binary0,inputs=proof,
           events=sha(BOOK),fingerprints=FP_SHA,controls=note,signal_names=SCHEMA,grid=GRID,elapsed=timing,check=checks,
           development_outcomes=0)
 print('private',nbytes(),'RAM',host());del raw
 load_scores()
if __name__=='__main__':main('--smoke'in sys.argv)
