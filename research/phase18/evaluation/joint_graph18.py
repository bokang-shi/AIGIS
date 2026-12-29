"""Unlabelled development libraries and exact nearest chemical neighbours.

The only private inputs to the graph are packed radius-two prints and groups.
No predictions, studies, assays, proteins, outcomes or fold labels are used.
"""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,shutil,subprocess,sys,time
import numpy as np
from scipy.sparse import csr_matrix
import score18 as sc

PANELS=('offaxis','offaxis_c34_clean','offaxis_natural','offaxis_bdb','prot0','family1')
ROOT=Path(os.environ.get('RUN',Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'))
DESIGNS=('singleton','random_12','random_96','scaffold_96','mixed_96','random_360','scaffold_360','random_1350','full')
K=16

def npout(f,**x):
 f.parent.mkdir(parents=True,exist_ok=True)
 temp=f.with_suffix('.part'+str(os.getpid()))
 with temp.open('wb')as stream:np.savez(stream,**x)
 os.replace(temp,f)
def jsonout(f,data):
 f.parent.mkdir(parents=True,exist_ok=True)
 temp=f.with_suffix('.part'+str(os.getpid()));temp.write_text(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+'\n',encoding='utf8')
 os.replace(temp,f)
def native_engine(tmp,threads,use):
 src=Path(__file__).with_name('joint_peers.cpp')
 if use=='never' or (use=='auto' and (os.name=='nt'or not shutil.which('g++'))):return None
 if not shutil.which('g++'):raise FileNotFoundError('g++ is required for --native always')
 tmp.mkdir(exist_ok=True,parents=True)
 f=tmp/('peers_'+sc._sha(src)[:12]+'_'+str(os.getpid())+'.so')
 subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-fPIC','-shared',str(src),'-o',str(f)],check=True)
 lib=ctypes.CDLL(str(f.resolve()));fn=lib.joint_peers
 i32=ctypes.c_int32
 def ptr(typecode):
  return np.ctypeslib.ndpointer(dtype=typecode,flags=('C_CONTIGUOUS','ALIGNED'))
 fn.argtypes=[ptr('u8'),i32,i32,ptr('i4'),ptr('i4'),ptr('i4'),ptr('i4'),ptr('f4'),i32];fn.restype=i32
 def engine(bits,library,k):
  n=len(bits);ind=np.argsort(library,kind='stable').astype('i4')
  offsets=np.r_[0,np.cumsum(np.bincount(library))].astype('i4')
  ids=np.full((n,k),-1,'i4');scores=np.zeros((n,k),'f4')
  a=np.require(bits.view('u8'),dtype='u8',requirements=['C','A'])
  assert a.shape==(n,32) and library.shape==(n,)and library.dtype==np.int32
  assert offsets[-1]==n and np.array_equal(np.unique(library),np.arange(len(offsets)-1))
  if fn(a,n,k,library,ind,offsets,ids,scores,threads):raise ValueError('native peer search failed')
  return ids,scores
 return engine

def scipy_engine(bits,library,k):
 n=len(bits);ids=np.full((n,k),-1,'i4');scores=np.zeros((n,k),'f4')
 x=csr_matrix(np.unpackbits(bits,axis=1).astype('f4'))
 counts=x.getnnz(axis=1).astype('f4')
 if np.bincount(library).max()==1:return ids,scores
 for index in sc._partition(library):
  size=len(index);keep=min(k,size-1)
  if keep<=0:continue
  ref=x[index].T.tocsr()
  for j in range(0,size,256):
   seg=index[j:j+256];inter=(x[seg]@ref).toarray()
   similarity=inter/(counts[seg,None]+counts[index][None,:]-inter).clip(min=1)
   similarity[np.arange(len(seg)),j+np.arange(len(seg))]=-1.
   chosen=np.argsort(-similarity,axis=1,kind='stable')[:,:keep]
   ids[seg,:keep]=index[chosen];scores[seg,:keep]=np.take_along_axis(similarity,chosen,axis=1)
 return ids,scores

def group_libraries(scaffold,design,seed):
 n=len(scaffold);rng=np.random.default_rng(seed)
 if design=='full':return np.zeros(n,'i4')
 if design=='singleton':return np.arange(n,dtype='i4')
 mode,width=design.split('_');width=int(width)
 if mode=='random':order=rng.permutation(n)
 else:
  # An empty scaffold never links two otherwise unrelated representatives.
  key=np.where(scaffold<0,scaffold.max(initial=-1)+1+np.arange(n),scaffold)
  _,keys=np.unique(key,return_inverse=True);keys=keys.ravel()
  order=np.lexsort((rng.random(n),rng.random(keys.max()+1)[keys]))
  if mode=='mixed':
   # Half the slots are random guests, the other half preserve scaffold ordering.
   guests=rng.choice(n,size=n//2,replace=False);background=np.zeros(n,bool);background[guests]=True
   mixed=np.empty(n,int);mixed[::2]=order[~background[order]];mixed[1::2]=guests;order=mixed
  elif mode!='scaffold':raise ValueError(mode)
 pool=np.empty(n,'i4');pool[order]=np.arange(n)//width
 return pool

def scrambled(library,k,seed):
 # A random cycle gives an ordered uniform sample of other members, without replacement.
 out=np.full((len(library),k),-1,'i4');rng=np.random.default_rng(seed)
 if np.bincount(library).max()==1:return out
 for g in sc._partition(library):
  ix=rng.permutation(g);m=min(len(g)-1,k)
  if m>0:out[ix,:m]=ix[(np.arange(len(g))[:,None]+np.arange(1,m+1))%len(g)]
 return out
def audit(pool,peers,sim,null):
 n,k=peers.shape;pop=np.bincount(pool)
 assert np.isfinite(sim).all()and (sim>=0).all()and (sim<=1).all()
 assert (sim[:,1:]<=sim[:,:-1]).all()
 equal=np.arange(n)[:,None]
 for p in (peers,null):
  v=p>=0;assert np.array_equal(v.sum(1),np.minimum(pop[pool]-1,k))
  assert not (v&(p==equal)).any()and not (v&(pool[p]!=pool[:,None])).any()
  a=np.sort(p,axis=1);assert not ((a[:,:-1]==a[:,1:])&(a[:,1:]>=0)).any()
  assert not ((p[:,:-1]<0)&(p[:,1:]>=0)).any()
 assert np.array_equal(peers>=0,null>=0) and (sim[peers<0]==0).all()
def build(panel,chem,folder,designs,engine,seed,repeat):
 src=sc._sha(chem);z=sc._read(chem,'panel','representative','scaffold','rep_r2','five_sha256','duplicate')
 assert str(z['panel'])==panel
 rep=z['representative'];group=z['duplicate'];bits=z['rep_r2'];n=len(rep)
 assert np.array_equal(group[rep],np.arange(n))
 assert bits.shape==(n,256)and np.unique(bits.view('V256').ravel()).size==n
 if engine:
  count=min(n,117)
  pool=(np.arange(count)//31).astype('i4')
  fast=engine(bits[:count],pool,K);slow=scipy_engine(bits[:count],pool,K)
  assert all(np.array_equal(x,y)for x,y in zip(fast,slow))
 algo=engine or scipy_engine;rows=[]
 cfg=dict(protocol='joint-chemical-library-v1',panel=panel,k=K,seed=seed,
      chemistry_sha=src,graph_sha=sc._sha(Path(__file__)),native_source=sc._sha(Path(__file__).with_name('joint_peers.cpp')))
 for design in designs:
  tic=time.perf_counter();i=DESIGNS.index(design)
  file=folder/(design+'.npz');meta=folder/(design+'.json')
  identity=dict(**cfg,design=design)
  if repeat and meta.is_file()and file.is_file():
   data=json.loads(meta.read_text(encoding='utf8'))
   if data.get('inputs')==identity and data['output_sha256']==sc._sha(file):
    rows.append(data['stats']);print(panel,design,'graphs verified',flush=True);continue
  library=group_libraries(z['scaffold'][rep],design,seed)
  idx,sims=algo(bits,library,K)
  null=scrambled(library,K,seed+1237+i)
  audit(library,idx,sims,null)
  pop=np.bincount(library);first=idx[:,0];exists=first>=0
  cores=z['scaffold'][rep]
  match=exists&(cores>=0)&(cores==cores[first])
  row=dict(panel=panel,design=design,libraries=len(pop),groups=n,queries=len(group),median_size=float(np.median(pop)),
      min_size=int(pop.min()),max_size=int(pop.max()),singleton_groups=int((pop==1).sum()),
      median_query_nearest=float(np.median(sims[group,0])),fraction_nearest_ge_050=float((sims[group,0]>=.50).mean()),
      same_scaffold_nearest=float(match[group].mean()),seconds=round(time.perf_counter()-tic,3))
  npout(file,library=library,neighbors=idx,similarity=sims,scrambled=null,
        chemistry_sha=np.array(src),panel=np.array(panel),design=np.array(design))
  jsonout(meta,dict(inputs=identity,output_sha256=sc._sha(file),native=bool(engine),stats=row))
  rows.append(row);print(panel,design,row['libraries'],'libraries',row['median_query_nearest'],'median',row['seconds'],'s',flush=True)
 sc._save(folder/'designs.tsv',rows)

def args(ap):
 ap.add_argument('--runtime',type=Path,default=ROOT);ap.add_argument('--inputs',type=Path)
 ap.add_argument('--panel',choices=PANELS,required=True);ap.add_argument('--design',action='append',choices=DESIGNS)
 ap.add_argument('--out',type=Path);ap.add_argument('--resume',action='store_true')
def paths(opt):
 root=opt.runtime;out=opt.out or root/'joint'
 base=opt.inputs or (root/'inputs'if(root/'inputs/evaluation').is_dir()else root)
 return root,base/'evaluation',out
def main():
 ap=argparse.ArgumentParser(description=__doc__);args(ap)
 ap.add_argument('--native',choices=['auto','always','never'],default='auto');ap.add_argument('--threads',type=int,default=2)
 ap.add_argument('--seed',type=int,default=20261226)
 opt=ap.parse_args();root,data,out=paths(opt)
 if opt.threads<1:raise ValueError('thread count')
 folder=out/'graphs'/opt.panel
 scratch=Path(os.environ.get('TMPDIR',str(folder/'native')))
 f=native_engine(scratch,opt.threads,opt.native)
 build(opt.panel,data/('joint_groups_'+opt.panel+'.npz'),folder,opt.design or DESIGNS,f,opt.seed,opt.resume)
if __name__=='__main__':main()
