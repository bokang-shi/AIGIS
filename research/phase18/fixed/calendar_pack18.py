"""Build original-benchmark C/P23 support without query records or test labels."""
from series_locations18 import *
from calendar_receipts18 import RECEIPTS
import calendar_service18 as service
import calendar_extract18 as extract
import series_basis18 as basis
import series_export18 as export
import series_search18 as search
import series_windows18 as windows
import series_worker18 as worker
from features import nested_source
import gc,shutil
STORE=PERSIST/'original/service'
MANIFEST=STORE/'service.json'
GUARD=(RUN/'inputs/evaluation'if ON_CX3 else OUT.parent/'evaluation')/'donor_keys.npz'
GUARD_SHA='abdc1b8cc8df3279c381382e66b405ed8314431e90128822511f342918078811'
REMOTE=REPORT if ON_CX3 else OUT.parent/'remote/reports/fixed'
def status(label):
 file=REMOTE/(label+'.json')
 assert sha(file)==RECEIPTS[label],label
 return json.loads(file.read_text())
def registration():
 assert M==service.H==service.numeric.N and service.rt.N==237348
 assert extract.verified()==sha(HERE/'calendar_numeric18.py')
 state=status('series_wide_index');cases=status('series_original_roles_6')
 assert cases['band']['spec']=='original_cp'and cases['band']['slot']==6 and not cases['band']['dates_enforced']
 assert cases['band']['undated']==5197 and cases['band']['train_rows']==850278
 assert state['historical']==M and state['engine']==service.rt.rdBase.rdkitVersion
 assert state['source']=={name:sha(HERE/name)for name in state['source']}
 assert cases['specification']['source']==worker.source_code()
 assert state['inputs']==FULL_PINS and state['declaration']==sha(HERE/'series_full18.py')
 assert status('series_wide_neighbors_6')['configuration']['band']==cases['band']
 assert cases['specification']['input_receipt']==RECEIPTS['series_wide_neighbors_6']
 stack=status('calendar_spatial_stack')
 assert stack['orders']=='7af31e4bf274501523b64be081671ef2ddcc664a60bd1257db9e8bd165a33570'
 for k in range(4):
  name=f'series_bridge_calendar_{k}';c=status(name)
  cfg=c['configuration']
  assert c['signature']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
  assert stack['folds'][str(k)][1]==RECEIPTS[name]and cfg['model']==service.ROLE
  assert cfg['outer']==k and cfg['held_labels']==0 and not cfg['sequence']
  assert cfg['source']=={n:sha(HERE/n)for n in cfg['source']}
  assert cfg['inputs']['inputs']==RECEIPTS['series_original_roles_6']and cfg['inputs']['inner']==RECEIPTS['series_inner_original']
  for task in service.TASKS:
   t='series_original_prior_'+task
   assert RECEIPTS[t]==cfg['inputs']['prior_'+task]
   rec=status(t);control=rec['registration']
   assert rec['signature']==hashlib.sha256(json.dumps(control,sort_keys=True).encode()).hexdigest()
   assert control['role']=='original'and control['training']==[1,2,3,4]and control['score']==[6]and control['task']==task
   assert control['worker']==sha(HERE/'series_trees18.py')and control['labels']==sha(HERE/'series_targets18.py')
 return state,cases
def chemistry():
 z=read(WIDE,'broad_index','fingerprint_digest')
 x=np.load(FP,mmap_mode='r')[z['broad_index']]
 assert x.shape==(M,5,256)and x.flags.c_contiguous
 assert sha(GUARD)==GUARD_SHA
 keys=read(GUARD,'conn','neutral','hfp')
 assert digest(keys['hfp'])==str(z['fingerprint_digest'])
 np.testing.assert_array_equal(keys['hfp'],np.asarray([hashlib.sha256(a).hexdigest()for a in x[:,0]],'S64'))
 guard=dict(key=np.unique(np.r_[keys['conn'],keys['neutral']]),fingerprint=np.unique(keys['hfp']))
 assert not np.any(guard['key']==b'')
 pop=read(F_MODEL/'descriptors.npz','population')['population'][:M].copy()
 cnt=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 for j in range(0,M,3072):
  sl=slice(j,j+3072);np.testing.assert_array_equal(cnt[x[sl]].sum(2),pop[sl])
 return dict(fp=x,population=pop,guard=guard)
def terms(name,raw,reference):
 z=read(F_MODEL/(name+'.npz'),'vocabulary','indices','values','offset')
 d=export.reduced(z,M)
 df=np.bincount(d.indices,minlength=d.shape[1])
 cap=M if name=='core'else min(12000,int(M*.10))
 ix=np.flatnonzero((df>0)&(df<=cap));d=d[:,ix];d.sort_indices()
 df=df[ix];vocab=z['vocabulary'][ix]
 del z;gc.collect()
 assert d.nnz==df.sum()and len(ix)>0
 spec=dict(vocabulary=len(ix),df_cap=cap,donor_entries=d.nnz,columns=digest(ix.astype('i4')))
 refs,_=windows.frequency_weights(d,d[:1],df)
 inv=refs.T.tocsr();inv.eliminate_zeros();inv.sort_indices()
 data=dict(inverse=inv,mass=np.ascontiguousarray(refs.sum(1).A1,'f'),df=df,vocab=vocab)
 del refs;gc.collect()
 if name!='core':
  meta=reference[name]
  for k,v in spec.items():assert meta[k]==v,(name,k,v,meta[k])
  eligible=df>=basis.CUTOFF;keep=d[:,eligible].astype('f')
  assert meta['columns_kept']==eligible.sum()
  keep.data=1.+.25*np.log(keep.data)
  t=basis.marginal.moments(keep.T.tocsr(),raw)
  profile=basis.marginal.profiles(t,raw)
  assert meta['stored']=={k:int(v.nnz)for k,v in profile.items()}
  data['marginal']=profile
 del d;gc.collect()
 assert inv.shape==(len(vocab),M)
 return export.compact(STORE/(name+'.npz'),data),spec
def package_models(view):
 _,models,_=score_dirs(True);packet={}
 def add(key,path,card,columns,iterations):
  assert sha(path)==card['files'][path.name]
  assert sha(path.with_suffix('.json'))==card['files'][path.with_suffix('.json').name]
  packet[key]=np.frombuffer(path.read_bytes(),dtype='u1')
  packet[key+'_columns']=np.array(columns)
  tree=service.booster(packet,key,columns)
  assert tree.current_iteration()==iterations
 for task in service.TASKS:
  name='prior_'+task;card=status('series_original_'+name)
  path=models/(name+'.txt');state=json.loads(path.with_suffix('.json').read_text())
  assert state['key']==card['signature']and state['configuration']==card['registration']
  fields=service.fn.selection(view['layout'],task)[2]
  assert state['fit']['feature_names']==fields
  add(name,path,card,fields,state['fit']['iterations'])
 native=None;extra=None
 for k in range(4):
  card=status(f'series_bridge_calendar_{k}');cfg=card['configuration']
  names0=candidate_names(k,cfg)
  if native is None:native=names0
  assert len(native)==204 and names0==native
  for arm in service.ARMS:
   for task in service.ROLES:
    path=models/'bridge'/f'calendar_{k}'/(arm+'_'+task+'.txt')
    state=json.loads(path.with_suffix('.json').read_text())
    assert state['signature']==card['signature']and state['task']==task and state['mode']==arm
    cols=state['columns']
    assert cols[:204]==['native/'+n for n in native]
    if arm=='distilled':
     if extra is None:extra=[s.removeprefix('distilled/')for s in cols[204:]]
     assert cols[204:]==['distilled/'+s for s in extra]
    else:assert len(cols)==204
    add(f'f{k}_{arm}_{task}',path,card,cols,state['iterations'])
 assert len(extra)>1 and len(packet)==2*(len(service.TASKS)+4*len(service.ROLES)*len(service.ARMS))
 return compressed(STORE/'trees.npz',**packet),native,extra
def candidate_names(k,cfg):
 file=nested_source(6+k,k)
 stamp=next(v for v in cfg['native']if v['receiver']==k)
 assert stamp['index']==6+k and stamp['exclusions']==[k] and stamp['sha']==sha(file)
 return read(file,'names')['names'].tolist()
def build():
 assert ON_CX3
 start=time.time();state,cases=registration()
 if MANIFEST.exists():
  current=service.members(STORE,sha(MANIFEST))
  assert current['export']==sha(Path(__file__))and current['reports']==RECEIPTS
  log('verified historical package',sha(MANIFEST));return
 verify_full()
 for name,pin in state['files'].items():assert sha(F_MODEL/name)==pin
 split=roster_full(6)
 assert split['meta']==cases['band']
 np.testing.assert_array_equal(split['donors'],np.arange(M))
 db=basis.programs(split);maps,stats=basis.receiver(split,db['slots']['mass'])
 summary=cases['summary'];assert db['stats']==summary['programs']and stats==summary['transfer']
 raw=db.pop('raw')
 assert db['stats']['latest']==2023 and db['stats']['studies']==22361
 log('registered historical studies',db['stats'])
 payload=chemistry();payload.update(db=db,graphs=maps)
 files=[export.compact(STORE/'historical.npz',payload)]
 del payload,db,maps;gc.collect()
 layout={}
 for name in service.rt.CHANNELS:
  path,layout[name]=terms(name,raw,summary['marginals']);files.append(path);gc.collect()
 del raw;gc.collect()
 trees,native,extra=package_models(cases);files.append(trees)
 dll,config=search.native();kernel=STORE/'series.so'
 atomic(kernel,lambda f:f.write(Path(dll._name).read_bytes()))
 assert sha(kernel)==config['runtime'];files.append(kernel)
 size=sum(f.stat().st_size for f in files)
 jwrite(MANIFEST,dict(historical=M,role=service.ROLE,temporal=False,eligible=2117,queries_in_service=0,
   reports=RECEIPTS,engine=service.rt.rdBase.rdkitVersion,source=service.source(),export=sha(Path(__file__)),
   kernel=config,files={p.name:sha(p)for p in files},layout=cases['layout'],records=summary['programs'],
   vocabulary=layout,undated=cases['band']['undated'],cells=cases['band']['train_rows'],identity=GUARD_SHA,
   native=native,extra=extra,model='Eight rolling C/P23 tasks, four grouped rotations with matched native controls'))
 log('C/P23 package',sha(MANIFEST),size,worker.memory(),round(time.time()-start,2))
 done('calendar_service',[MANIFEST,*files],source=sha(Path(__file__)),size=size,records=summary['programs'],
     code=service.source(),reports=RECEIPTS,seconds=time.time()-start,peak=worker.memory(),
     model_count=40,queries_in_package=0,roles=4,role='original_only')
if __name__=='__main__':build()

