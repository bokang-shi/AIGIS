"""Generate independent 3D ligand views for one historical development task.

ETKDGv3 with explicit hydrogens is used only as a ligand-side representation.
Conformers are neither receptor poses nor energy-minimised ensembles. All
views, including bond graph, use exactly the same retained heavy atoms.
"""
from spatial_pilot18 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from threadpoolctl import threadpool_limits
import gc
PARTS=12
LIMIT=68
BLOCK=128
FULL=OUT/'spatial'
CACHE=(Path(os.environ['SCR'])/'fixed/spatial'if ON_CX3 else FULL/'test')
WIDTH=LIMIT*(LIMIT-1)//2
SCHEMA=dict(status=('i1',()),atoms=('u2',()),count=('u1',()),components=('u1',()),seed=('i4',()),
   xyz=('i2',(K,LIMIT,3)),distance=('u1',(WIDTH,)),feature=('u1',(LIMIT,)),atom=('u1',(LIMIT,)),
   degree=('u1',(LIMIT,)),summary=('f',(5,)))
STATES={1:'ok',-1:'invalid_or_single',-2:'beyond_atom_or_rotor_limit',-3:'embedding_failed',
        -4:'unsupported_distance',-5:'coordinate_range',-6:'native_exception'}
def plan():
 rng=np.random.default_rng(SEED+66)
 # The first completed shard alone gives a deterministic 1/12 pilot with
 # both training molecules and query structures. No assays enter this map.
 x=rng.permutation(H)
 y=H+rng.permutation(N)
 return [np.sort(np.r_[x[i::PARTS],y[i::PARTS]]).astype('i4')for i in range(PARTS)]
def registration(slot):
 config=dict(worker=sha(Path(__file__)),loader=sha(HERE/'spatial_pilot18.py'),archive=SOURCES,
   algorithm='ETKDGv3, explicit hydrogens, max 15 iterations, 0.38A RMS pruning, seed per exact training string',
   rdkit=rdBase.rdkitVersion,version=1,parts=PARTS,slot=slot,conformers=K,maximum=LIMIT,rotor_cap=19,scale=.01)
 key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 return config,key
def allocate(n):
 return {k:np.zeros((n,)+dims,dt)for k,(dt,dims)in SCHEMA.items()}
def encode(s,z,i):
 m,state=model(s)
 if m is None:return -1
 z['atoms'][i]=m.GetNumAtoms()
 if state!=1:return state
 n=m.GetNumAtoms()
 original=Chem.MolFromSmiles(s)
 z['components'][i]=min(255,len(Chem.GetMolFrags(original)))
 seed=seed_for(s)
 z['seed'][i]=seed
 xyz=sample(m,seed,True)
 if xyz is None:return -3
 xyz-=xyz.mean(1,keepdims=True)
 integer=np.rint(xyz*100.)
 if not np.isfinite(xyz).all()or abs(integer).max()>32000:return -5
 x,y=np.triu_indices(n,1)
 graph=Chem.GetDistanceMatrix(m)[x,y]
 if not np.all((graph>0)&(graph<LIMIT)&(graph==np.rint(graph))):return -4
 features=rdMolDescriptors.GetFeatureInvariants(m)
 assert len(features)==n and max(features)<64
 atoms=np.array([a.GetAtomicNum()for a in m.GetAtoms()],'i4')
 labels=np.where(np.asarray(features)>0,features,np.where(atoms==6,64,128))
 assert (labels>0).all()
 sizes=np.stack([pdist(conf)for conf in xyz])
 if not np.isfinite(sizes).all()or sizes.min()<.3:return -4
 z['atom'][i,:n]=atoms
 z['feature'][i,:n]=labels
 z['degree'][i,:n]=[a.GetDegree()for a in m.GetAtoms()]
 z['xyz'][i,:len(xyz),:n]=integer.astype('i2')
 z['distance'][i,:len(graph)]=graph
 z['count'][i]=len(xyz)
 rg=np.sqrt(np.mean((xyz*xyz).sum(2),axis=1))
 mad=np.mean(abs(sizes-sizes.mean(0)))
 sel=graph>3
 scale=np.median(sizes[:,sel]/graph[sel])if sel.any()else 0.
 z['summary'][i]=np.asarray([rg.mean(),rg.std(),mad,scale,sizes.max()],'f')
 return 1
def validate_block(z):
 state=z['status'];ok=state==1
 assert set(np.unique(state)).issubset(STATES)
 assert np.isfinite(z['summary']).all()and np.all((z['count']>0)==ok)
 assert np.all(z['count']<=K)and np.all(z['atoms'][ok]<=LIMIT)
 n=z['atoms'][ok].astype('i4')
 for name in ('atom','feature','degree'):assert np.array_equal((z[name][ok]>0).sum(1),n)
 assert np.array_equal((z['distance'][ok]>0).sum(1),n*(n-1)//2)
 assert not np.any(z['xyz'][np.arange(K)[None,:]>=z['count'][:,None]])
 assert (z['summary'][ok,0]>0).all()
def build(lines):
 z=allocate(len(lines))
 with rdBase.BlockLogs():
  for i,s in enumerate(lines):
   try:state=encode(s,z,i)
   except (RuntimeError,ValueError,OverflowError)as e:
    state=-6
    for k in SCHEMA:
     if k not in ('atoms','components','seed'):z[k][i]=0
   z['status'][i]=state
 validate_block(z)
 return z
def work(task):
 folder,start,idx,lines,signature=task
 path=folder/(str(start)+'.npz');meta=path.with_suffix('.json')
 if path.exists()and meta.exists():
  old=json.loads(meta.read_text())
  if old==dict(signature=signature,sha=sha(path),molecules=digest(idx)):
   z=read(path);validate_block(z);return path
 z=build(lines)
 compressed(path,address=idx,**z)
 jwrite(meta,dict(signature=signature,sha=sha(path),molecules=digest(idx)))
 return path
def tasks(data,idx,folder,key):
 for b in range(0,len(idx),BLOCK):
  region=idx[b:b+BLOCK]
  yield folder,b,region,[line(data,int(i))for i in region],key
def run(slot):
 assert ON_CX3 and 0<=slot<PARTS
 t=time.time()
 config,key=registration(slot)
 index=plan()[slot]
 files=records()
 out=FULL/f'structures_{slot}.npz';label=f'spatial_build_{slot}'
 receipt=REPORT/(label+'.json')
 if out.is_file()and receipt.is_file():
  prior=json.loads(receipt.read_text())
  if prior['key']==key and prior['files'][out.name]==sha(out):
   log('reused registered geometry',slot,len(index));return
 folder=CACHE/'build'/key[:18]
 folder.mkdir(exist_ok=True,parents=True)
 log('start geometry',slot,len(index),THREADS,config)
 fields=allocate(len(index))
 loc=0
 with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=THREADS)as pool:
  for step,path in enumerate(pool.map(work,tasks(files,index,folder,key))):
   z=read(path);q=z.pop('address');s=slice(loc,loc+len(q))
   np.testing.assert_array_equal(q,index[s])
   for k,v in z.items():fields[k][s]=v
   loc+=len(q)
   if step%12==0:log('encoded',loc,'ready',int((fields['status'][:loc]==1).sum()),'elapsed',round(time.time()-t,1))
 assert loc==len(index)
 ok=fields['status']==1
 for first in range(0,len(index),2000):validate_block({k:v[first:first+2000]for k,v in fields.items()})
 probe=np.flatnonzero(ok)[[0,1,-2,-1]]
 check=build([line(files,int(i))for i in index[probe]])
 for k in fields:np.testing.assert_array_equal(check[k],fields[k][probe])
 path=compressed(out,address=index,**fields)
 summaries=[]
 for name,ids in [('donor',index<H),('query',index>=H)]:
  eligible=ok&ids
  details={name0:int(np.count_nonzero((fields['status']==value)&ids))for value,name0 in STATES.items()}
  summaries.append(dict(source=name,records=int(ids.sum()),successful=int(eligible.sum()),outcomes=details,
   multiple_components=int((fields['components'][ids]>1).sum()),
   conformers=np.bincount(fields['count'][ids],minlength=4).tolist(),
   summary=np.median(fields['summary'][eligible],axis=0).tolist()))
 done(label,[path],configuration=config,key=key,seconds=time.time()-t,rows=len(index),labels=0,threads=THREADS,
   index=digest(index),bytes=path.stat().st_size,verified_rows=len(probe),sources=summaries,
   summary_labels=['radius mean','radius sd','within-ensemble distance MAD','long-range distance/graph','diameter'])
 log('sealed geometry',slot,len(index),round(time.time()-t,1),summaries)
def test():
 assert not ON_CX3
 config,key=registration(0);a=plan()
 np.testing.assert_array_equal(np.sort(np.concatenate(a)),np.arange(SIZE))
 d=records();idx=np.r_[a[0][:12],a[0][-8:]]
 folder=CACHE/key[:16]
 batch=next(tasks(d,idx,folder,key))
 path=work(batch);assert work(batch)==path
 z=read(path);validate_block(z)
 test=np.flatnonzero(z['status']==1)[[0,1,-1,0]]
 x=build([line(d,int(i))for i in idx[test]])
 for k in x:np.testing.assert_array_equal(z[k][test],x[k])
 failures=build(['C','not a molecule','C'*72])
 np.testing.assert_array_equal(failures['status'],[-1,-1,-2])
 print('geometry observed',np.bincount(z['count']),len(idx),path.stat().st_size,config)
if __name__=='__main__':test()if '--fixture'in sys.argv else run(SLOT-1)
