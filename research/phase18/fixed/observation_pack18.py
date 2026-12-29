"""Isolate two trained response models per fold and historical support only."""
from bench import *
if not ON_CX3:sys.path.append(str(R/'phase11/2026-12-12/lib'))
from series_paths18 import compressed,digest
import observation_service18 as runtime
import observed_ap18 as inference
import observed_topology18 as graph
import project_panel18 as history
import tempfile,gc
BASE=MODELS/'observed'
HOME=BASE/'service'
CARD=REPORT/'observation_service.json'
PIN='86062d3663d504845d520ad240e19003e3f287bebc6c0e57028a63f5b763f5d9'
SOURCE=REPORT/'observed_replay.json'
def certificates(k,replay):
 note=REPORT/f'observed_sets_{k}.json'
 assert sha(note)==replay['folds'][str(k)][-1]
 r=json.loads(note.read_text())
 reg=r['registration']
 assert hashlib.sha256(json.dumps(reg,sort_keys=True).encode()).hexdigest()==r['signature']
 assert reg['outer']==k and reg['role']=='original_only'and reg['held_labels']==0
 assert reg['registration']==sha(history.NOTE)
 assert reg['code']=={name:sha(HERE/(name+'.py'))for name in reg['code']}
 assert all(f['exclusions']==sorted(set([k,f['receiver']]))for f in reg['native'])
 return r
def library():
 _,compiler=inference.library()
 program=hashlib.sha256((compiler['compiler']+compiler['code']).encode()).hexdigest()[:18]
 binary=inference.BASE/'observed/native'/program/('ap.dll'if os.name=='nt'else'ap.so')
 assert sha(binary)==compiler['runtime']
 return binary,compiler
def tree_fields(cols):
 assert all(x.startswith('native/')for x in cols[:204])
 tags=[s[len('native/'):]for s in cols[:204]]
 assert len(tags)==len(set(tags))==204 and 'order'in tags and 'mol_log'in tags
 return tags
def seal(root,models,graphs,support,eligible,proof):
 binary,compiler=library()
 link=root/'moments.so';archive=root/'historical.npz'
 atomic(link,lambda f:f.write(binary.read_bytes()))
 assert sha(link)==compiler['runtime']
 compressed(archive,eligible=eligible,support=support,**graphs)
 members=[link,archive]
 for k,tables in enumerate(models):members.append(compressed(root/f'pair_{k}.npz',**tables))
 assert len(models)==4 and all(len(m)==2+len(runtime.ARMS)*3 for m in models)
 record=root/'service.json'
 sig=dict(role=runtime.SIGNATURE,code=runtime.sources(),files={p.name:sha(p)for p in members},queries=0,models=8,
     rotations=4,classes=['reported_active','reported_weak'],source=proof,engine=compiler)
 jwrite(record,sig)
 identity=sha(record)
 runtime.open_model(root,identity)
 return identity,[record,*members],sig
def build():
 assert ON_CX3 and sha(SOURCE)==PIN
 assert not (HOME/'service.json').exists(),'existing response deployment preserved'
 started=time.time()
 replay=json.loads(SOURCE.read_text())
 assert replay['total']==117 and replay['code']['observed_ap18']==sha(HERE/'observed_ap18.py')
 data,_=history.verified()
 weights,support,_,definition=graph.graphs(data)
 spec=json.loads(json.dumps(definition,default=lambda x:x.item()))
 models=[];proof=[];names=None
 for k in range(4):
  r=certificates(k,replay);cfg=r['registration'];assert cfg['graphs']==spec
  proof.append(r['signature'])
  export={'counts':np.asarray(cfg['counts'],'i4')}
  for arm in runtime.ARMS:
   path=BASE/str(k)/(arm+'.txt');meta=path.with_suffix('.json')
   assert sha(path)==r['files'][path.name]and sha(meta)==r['files'][meta.name]
   rec=json.loads(meta.read_text())
   assert rec['stamp']==r['signature']and rec['sha']==sha(path)
   assert rec['objective']=='unconditional'and rec['iterations']==132 and not rec['group_rebalanced']
   cols=rec['columns'];tags=tree_fields(cols)
   if names is None:names=tags
   assert names==tags and cols[204:]==graph.names(graph.ALL_REL if arm=='point_graph'else ())
   export[arm]=np.frombuffer(path.read_bytes(),dtype='u1')
   export[arm+'_columns']=np.array(cols);export[arm+'_intercept']=np.array(rec['intercept'],'d')
  export['fields']=np.array(names)
  models.append(export)
 identity,files,cfg=seal(HOME,models,weights,support,data['eligible'],proof)
 assert cfg['engine']['code']==replay['compiler']['code']
 del weights,support,data,models;gc.collect()
 for k in range(4):
  model=runtime.Response(HOME,receipt=identity,fold=k,threads=THREADS)
  assert model.native==names and model.identity==identity
  del model;gc.collect()
 done(CARD.stem,files,role=runtime.SIGNATURE,models=8,queries=0,source=sha(Path(__file__)),code=runtime.sources(),
      runtime=cfg['engine'],reference=PIN,seconds=time.time()-started,proof=proof,bytes=sum(p.stat().st_size for p in files))
 log('response package',identity,sha(CARD))
def fixture():
 assert not ON_CX3
 import lightgbm as lgb
 rng=np.random.default_rng(8199);n=23
 ids=np.stack([rng.choice(2117,72,replace=False)for _ in range(n)]).astype('i2')
 ids[::2,-2:]=-1
 eligible=np.arange(TGT)<2117
 fields=['order','mol_log']+['term_'+str(j)for j in range(202)]
 x=rng.normal(size=(*ids.shape,204)).astype('f2')
 support=np.ones((TGT,3),'i4');support[:,0]=3
 empty=np.zeros((TGT,TGT),'f');empty[np.arange(TGT),(np.arange(TGT)+1)%TGT]=.28
 weights={s:empty for s in graph.ALL_REL}
 table=dict(counts=np.array([[0,1,140],[1,0,540],[1,1,294],[3,1,74],[8,2,2],[1,6,8]],dtype='i4'),fields=np.array(fields))
 for arm in runtime.ARMS:
  cols=['native/'+k for k in fields]+graph.names(graph.ALL_REL if arm=='point_graph'else ())
  t=rng.normal(size=(340,len(cols))).astype('f')
  ds=lgb.Dataset(t,label=(t[:,0]+t[:,204]>.3).astype('i4'))
  model=lgb.train(dict(objective='multiclass',num_class=2,num_threads=1,num_leaves=4,min_data_in_leaf=7,
   max_bin=9,verbosity=-1,learning_rate=.03),ds,num_boost_round=132)
  table[arm]=np.frombuffer(model.model_to_string().encode('utf8'),dtype='u1')
  table[arm+'_columns']=np.array(cols);table[arm+'_intercept']=np.array([-2.1,-1.63])
 with tempfile.TemporaryDirectory(dir=OUT)as w:
  # Validate loading an independently hashed deployment binary.
  root=Path(w)
  receipt,files,signature=seal(root,[table]*4,weights,support,eligible,['fixture']*4)
  try:runtime.open_model(root,'0'*64)
  except ValueError:pass
  else:raise RuntimeError('accepted changed manifest')
  model=runtime.Response(root,receipt=receipt,fold=0,threads=1)
  block=model.scored(ids,x)
  for pos in (np.array([3,1,0,21,3]),np.array([2])):
   vals=model.scored(ids[pos],x[pos])
   for name in runtime.ARMS:
    np.testing.assert_array_equal(block.logits[name][pos],vals.logits[name])
    np.testing.assert_array_equal(block.marginals[name][pos],vals.marginals[name])
   np.testing.assert_array_equal(block.signal[pos],vals.signal)
  for name in runtime.ARMS:
   golden=inference.moments(block.logits[name],ids,table['counts'])['post']
   np.testing.assert_array_equal(golden,block.marginals[name])
  log('response package and count prior verified',int(np.count_nonzero(block.signal)),receipt)
  if os.name=='nt':
   import _ctypes
   _ctypes.FreeLibrary(model.infer._library._handle)
  del model;gc.collect()
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:build()
