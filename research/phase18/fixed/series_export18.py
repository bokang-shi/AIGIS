"""Pack only the registered historical part of the temporal model.

The index source also stores sparse projections of development structures.
This script copies only its training prefixes and statistics of those prefixes.
No evaluation query encodings, order cache or outcome table goes in the pack.
"""
from series_locations18 import *
import series_functions_build18 as names
import series_service18 as rt
import series_basis18 as basis
import series_search18 as search
import series_windows18 as windows
import series_worker18 as worker
from scipy.sparse import csr_matrix,isspmatrix_csr
import gc,shutil,sys
STORE=PERSIST/'service'
H=HISTORICAL
MANIFEST=STORE/'service.json'
DONOR=(RUN/'inputs/evaluation'if ON_CX3 else OUT.parent/'evaluation')/'donor_keys.npz'
GUARD=(RUN/'inputs/evaluation'if ON_CX3 else OUT.parent/'evaluation')/'publication_guard18.npz'
TABLES=('active','conditional','observed')
RECEIPTS={
 'series_index':'ab1900d3ae86b1c04a8d289fc3dce634332b61e51b6f01e5e2e00883006cbbfb',
 'series_registered_roles_5':'6bf38605604017d98c4f7b3f2823e09f75a1eaba7468fec813bc3647c4760df7',
 'series_registered_sequence_panel':'d4efa2e452c29f9f3ddeb9168486277bec2c20c6ea6328be4f1a997f58664d22',
 'series_registered_prior_active':'4b2fef9b904bd2921c5afc4274389efd86bf8304d05702eceb092e14032c9815',
 'series_registered_prior_conditional':'96e4f5e6e9aea1861e9bde18751c39bc2c2feba5f1883945d22db96183fc7390',
 'series_registered_prior_observed':'8d0e9adbccc3111fcecd2839650feed886aecbb50959dc0c3e1a239676cd55f8'}
def status(name):
 report=(REPORT if ON_CX3 else OUT.parent/'remote/reports/fixed')/(name+'.json')
 assert sha(report)==RECEIPTS[name],name
 return json.loads(report.read_text())
def compact(path,tree):
 store={}
 def add(value):
  name='k'+str(len(store))
  assert isinstance(value,np.ndarray)and not value.dtype.hasobject
  store[name]=value
  return name
 def register(x):
  if isinstance(x,np.ndarray):return ('item',add(x))
  if isspmatrix_csr(x):return ('csr',(list(x.shape),[add(v)for v in (x.data,x.indices,x.indptr)]))
  if isinstance(x,dict):return ('dict',[(k,register(v))for k,v in x.items()])
  if isinstance(x,(tuple,list)):return (type(x).__name__,[register(t)for t in x])
  if isinstance(x,np.generic):x=x.item()
  if isinstance(x,(str,int,float,bool)):return ('scalar',x)
  raise TypeError((type(x),str(x)[:48]))
 structure=register(tree)
 atomic(path,lambda f:np.savez_compressed(f,_index=np.array(json.dumps(structure,allow_nan=False)),**store))
 # Check each byte and nested dictionary layout after restoration.
 def equal(x,y):
  if isinstance(x,np.ndarray):
   assert x.dtype==y.dtype and x.shape==y.shape and digest(x)==digest(y)
  elif isspmatrix_csr(x):
   assert isspmatrix_csr(y)and x.shape==y.shape
   for field in ('indptr','indices','data'):equal(getattr(x,field),getattr(y,field))
  elif isinstance(x,dict):
   assert list(x)==list(y)
   for k in x:equal(x[k],y[k])
  elif isinstance(x,(tuple,list)):
   assert len(x)==len(y)and type(x)==type(y)
   for a,b in zip(x,y):equal(a,b)
  else:assert x==y
 equal(tree,rt.repository(path))
 log('round-trip',path.name,path.stat().st_size,'peak',worker.memory())
 return path
def reduced(z,n):
 # Enumerate only historical terms. The vocabulary is fitted on the first
 # H rows, and therefore admits no terms found exclusively in the future.
 bins=z['vocabulary'];ptr=z['offset'][:n+1].copy();outside=ptr[-1]
 index=z['indices'][:outside].copy();values=z['values'][:outside].copy()
 d=csr_matrix((values,index,ptr),shape=(n,len(bins)))
 d.sort_indices()
 assert d.has_canonical_format and np.all(np.bincount(d.indices,minlength=d.shape[1])>0)
 return d
def summarize(name,donors,registry,stats):
 z=read(MODEL/(name+'.npz'),'vocabulary','indices','values','offset')
 d=reduced(z,H);df=np.bincount(d.indices,minlength=d.shape[1])
 cap=H if name=='core'else min(12000,int(H*.1))
 cols=np.flatnonzero((df>0)&(df<=cap));assert len(cols)
 d=d[:,cols];d.sort_indices()
 df=df[cols];vocab=z['vocabulary'][cols]
 del z;gc.collect()
 assert d.nnz==np.sum(df)
 spec=dict(vocabulary=len(cols),columns=digest(cols.astype('i4')),donor_entries=d.nnz,df_cap=cap)
 # Match the training representation's exact float32 frequency transform.
 refs,_=windows.frequency_weights(d,d[:1],df)
 inv=refs.T.tocsr();inv.eliminate_zeros();inv.sort_indices()
 mass=np.ascontiguousarray(refs.sum(1).A1,'f')
 material=dict(inverse=inv,mass=mass,df=df,vocab=vocab)
 if name!='core':
  expected=stats['marginals'][name]
  for k,v in spec.items():assert expected[k]==v,(k,v,expected[k])
  eligible=df>=basis.CUTOFF;keep=d[:,eligible].astype('f')
  assert expected['columns_kept']==eligible.sum()
  keep.data=1.+.25*np.log(keep.data)
  m=basis.marginal.moments(keep.T.tocsr(),registry)
  details=basis.marginal.profiles(m,registry)
  assert {k:int(v.nnz)for k,v in details.items()}==expected['stored']
  material['marginal']=details
 assert inv.shape==(len(vocab),H)
 return compact(STORE/(name+'.npz'),material),spec
def verification():
 numerical=names.build()
 assert sha(SOURCE)==PINS[SOURCE.name]and sha(FP)==PINS['fingerprints']
 signed=status('series_registered_roles_5');state=status('series_index')
 for k,v in signed['specification']['source'].items():assert sha(HERE/k)==v,k
 assert state['source']==sha(HERE/'series_prepare18.py')and state['paths_source']==sha(HERE/'series_paths18.py')
 assert state['engine']==rt.rdBase.rdkitVersion and H==state['historical']
 p=status('series_registered_sequence_panel')
 for k,v in p['configuration']['source'].items():assert sha(HERE/k)==v,k
 for task in TABLES:
  cfg=status('series_registered_prior_'+task)['registration']
  assert cfg['task']==task and cfg['training']==[1,2,3,4] and cfg['role']=='registered'
  assert cfg['worker']==sha(HERE/'series_trees18.py')
 assert set(p['configuration']['history'])=={'1','2','3','4'}
 assert p['configuration']['anchors']==rt.fn.ANCHOR.tolist()
 assert rt.fn.selection(signed['layout'],'active')[2]==p['features']
 return signed,numerical,state
def registered(signed):
 z=read(SOURCE,'axis','row','eligible','metadata','row17','t','broad_index','compound_index','fingerprint_digest')
 spec=json.loads(str(z['metadata']))
 for f in (GUARD,DONOR):assert sha(f)==spec['inputs'][f.name]
 allowed=read(GUARD,'conservative_keep17','conservative_veto_chem17')
 for mask in allowed.values():assert mask[z['row17']].all()
 assert len(z['broad_index'])==len(z['compound_index'])==H
 ids=z['row'];keep=np.zeros(rt.SHAPE,bool)
 rows=ids[z['t']]
 assert (rows>=0).all()
 keep[rows]=True;assert keep.sum()==1593
 compatible=np.zeros_like(keep)
 compatible[ids[(ids>=0)&z['eligible']]]=True;compatible&=keep
 assert compatible.sum()==1353
 d=read(DONOR,'conn','neutral','hfp')
 d={k:v[z['compound_index']]for k,v in d.items()}
 assert digest(d['hfp'])==str(z['fingerprint_digest'])
 guard=dict(key=np.unique(np.r_[d['conn'],d['neutral']]),fingerprint=np.unique(d['hfp']))
 assert not np.any(guard['key']==b'')
 x=np.load(FP,mmap_mode='r')[z['broad_index']]
 assert np.array_equal(d['hfp'],np.asarray([hashlib.sha256(a).hexdigest()for a in x[:,0]],dtype='S64'))
 pop=read(MODEL/'descriptors.npz','population')['population'][:H].copy()
 cnt=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 for j in range(0,H,1024):
  sl=slice(j,j+1024)
  np.testing.assert_array_equal(cnt[x[sl]].sum(2),pop[sl])
 assert x.flags.c_contiguous and pop.flags.c_contiguous
 return dict(axis=ids,known=keep,compatible=compatible,fp=x,population=pop,guard=guard),spec
def weights():
 _,models,_=score_dirs(False);files=[]
 for task in TABLES:
  key='prior_'+task;source=models/(key+'.txt');report=status('series_registered_'+key)
  assert sha(source)==report['files'][source.name]
  target=STORE/source.name
  atomic(target,lambda output:output.write(source.read_bytes()))
  assert sha(target)==report['files'][source.name];files.append(target)
 sequence=status('series_registered_sequence_panel');path=models/'sequence_panel.pt'
 assert sha(path)==sequence['files'][path.name]
 record=rt.torch.load(path,map_location='cpu',weights_only=True)
 assert record['epoch']==sequence['configuration']['fit']['epochs']
 assert record['proof']==sequence['key']
 assert len(record['trace'])==record['epoch']
 for entry in record['trace']:assert entry['visits']==186373
 assert record['config']==sequence['configuration']['model']
 filtered={k:record[k]for k in ('model','stats','proof','epoch','config')}
 file=STORE/'panel.pt'
 atomic(file,lambda f:rt.torch.save(filtered,f))
 files.append(file)
 return files,record['proof'],record['epoch']
def build():
 assert ON_CX3
 start=time.time()
 signed,numerical,state=verification()
 if MANIFEST.exists():
  prior=rt.members(STORE,sha(MANIFEST))
  assert prior['receipts']==RECEIPTS and prior['export']==sha(Path(__file__))
  log('verified packed history',sha(MANIFEST));return
 for key,value in state['files'].items():assert sha(MODEL/key)==value
 split=windows.roster(5)
 assert split['meta']==signed['band']
 np.testing.assert_array_equal(split['donors'],np.arange(H))
 db=basis.programs(split);maps,meta=basis.receiver(split,db['slots']['mass'])
 assert db['stats']==signed['summary']['programs']and meta==signed['summary']['transfer']
 reg=db.pop('raw')
 assert db['stats']['latest']==2023
 payload,source=registered(signed)
 payload.update(db=db,graphs=maps)
 files,proof,epochs=weights()
 files.append(compact(STORE/'history.npz',payload))
 log('signed roster',source['counts'])
 del payload;gc.collect()
 shapes={}
 for name in rt.CHANNELS:
  path,shapes[name]=summarize(name,split,reg,signed['summary'])
  files.append(path);gc.collect()
 card=dict(role=rt.ROLE,training=H,chronology=db['stats'],studies=db['stats']['studies'],receipts=RECEIPTS,
  engine=rt.rdBase.rdkitVersion,numerics=numerical,policy=sha(HERE/'series_reception18.py'),panel_key=proof,epochs=epochs,
  axis=str(read(SOURCE,'axis')['axis']),export=sha(Path(__file__)),files={p.name:sha(p)for p in files},
  layout=signed['layout'],terms=shapes,models=('historical prior','latent panel'),inputs=source['inputs'],
  kernel=sha(HERE/'series_neighbors.cpp'))
 jwrite(MANIFEST,card)
 log('prepared service',sum(p.stat().st_size for p in files),sha(MANIFEST),round(time.time()-start,1),worker.memory())
if __name__=='__main__':build()

