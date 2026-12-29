"""Matched pair-classifier controls without the final displayed order or its scores."""
import duels18 as d
from duels18 import *
STANDARDS=('chemical','local_joint','registered','panel_no_rank','relation_only')
PARTS=('exposure','conditional','any_response')
VIEWS=STANDARDS+PARTS+('factored','marginal',)
def view(raw,src,tag):
 z=raw.fields
 # Exclude directly rank-derived features, graph-conditioned native signals and
 # fitted molecular heads for the plain neighbourhood comparator.
 def chemistry(k):
  return k in ('support','weak_support','source_probability')or k.startswith(('ref_','n_local_','n_count_','n_morgan_','n_distant_','n_nearest','n_sim'))
 def relation(k):return k.startswith(('n_bio_','n_graph_','n_contrast_'))
 if tag in ('chemical','local_joint'):
  include=chemistry
 elif tag=='registered':
  include=lambda k:chemistry(k)or relation(k)
 elif tag=='panel_no_rank':
  exclude=('n_anchor','n_order','n_prior_gap','n_leader_gap','n_new')
  include=lambda k:k.startswith('n_')and k not in exclude or chemistry(k)
 elif tag=='relation_only':include=lambda k:k in ('support','weak_support')
 else:raise ValueError(tag)
 fields={k:v for k,v in z.items()if include(k)}
 assert not set(fields).intersection({'n_anchor','n_order','n_prior_gap','n_leader_gap'})
 # The constant in relation_only requests the graph edge block without any
 # query-specific ligand pair counts. It does not separate labels.
 if tag=='chemical':pairs={}
 elif tag=='relation_only':pairs={'fixed':np.zeros_like(next(iter(raw.pair.values())))}
 else:pairs=raw.pair
 inputs={**src,'edges':({}if tag in ('local_joint','chemical')else src['edges'])}
 return SlateData(raw.ids,fields,pairs,raw.rows),inputs
def fit_subtask(panel,dev,src,tag,seed,path):
 y=take(dev['signed'][panel.rows],panel.ids)
 i,j=np.triu_indices(panel.ids.shape[1],1)
 tested=(y[:,i]!=0)&(y[:,j]!=0)
 active=(y[:,i]>0)|(y[:,j]>0)
 q=z=None
 if tag=='exposure':
  q,z=np.nonzero(active);goal=tested[q,z]
 elif tag=='any_response':
  keep=active|(np.random.default_rng(seed+917).random(active.shape)<.15)
  q,z=np.nonzero(keep);goal=active[q,z]
 elif tag=='conditional':
  q,z=np.nonzero(active&tested);goal=(y[q,i[z]]>0)&(y[q,j[z]]>0)
 else:raise KeyError(tag)
 weight=1/np.sqrt(np.bincount(q)[q].clip(1))
 if tag=='any_response':weight=np.where(goal,1.,1/.15)
 x,names=panel.transform(q,i[z],j[z],'joint',src['edges'])
 params=dict(objective='binary',learning_rate=.046,num_threads=THREADS,feature_fraction=.76,
  bagging_fraction=.88,bagging_freq=1,seed=seed,extra_trees=seed!=SEEDS[0],
  num_leaves=18 if tag=='exposure'else 13,min_data_in_leaf=28,lambda_l2=3.4,verbosity=-1,force_col_wise=True,deterministic=True)
 dataset=lgb.Dataset(x,label=goal.astype('f'),weight=weight/weight.mean(),feature_name=names)
 model=lgb.train(params,dataset,num_boost_round=147 if tag=='exposure'else 114)
 atomic(path,lambda f:f.write(model.model_to_string().encode('utf8')))
 reloaded=lgb.Booster(model_file=str(path))
 np.testing.assert_allclose(reloaded.predict(x[:512],num_threads=THREADS),model.predict(x[:512],num_threads=THREADS),atol=1.e-8)
 log('fit',tag,len(q),goal.sum())
 return reloaded,dict(samples=len(goal),positive=int(goal.sum()),features=len(names),params=params)
def run(seed):
 dev=bank();src=library(False);held_order=read(OUT/'capture_orders.npz','capture_all_raw')['capture_all_raw']
 for k in range(4):
  tr=np.flatnonzero(dev['fold']!=k);te=np.flatnonzero(dev['fold']==k)
  assert len(np.intersect1d(dev['groups'][tr],dev['groups'][te]))==0
  meta=read(OUT/f'base_{k}.npz')
  assert np.array_equal(dev['fold'],meta['fold'])and np.array_equal(meta['group'],dev['groups'])
  file=OUT/f'cache/base_{k}.npy'
  proof=json.loads((REPORT/f'base_{k}.json').read_text())
  assert sha(file)==proof['files'][file.name]
  data=np.load(file,mmap_mode='r',allow_pickle=False)
  key=f'controlpair_{k}_{seed}'
  target=OUT/'duels'/(key+'.npz');certificate=REPORT/(key+'.json')
  signature={'source':sha(HERE/'coactive_controls18.py'),'duels':sha(HERE/'duels18.py'),'fold_inputs':proof['files'],'seed':seed}
  if certificate.exists()and target.exists():
   b=json.loads(certificate.read_text('utf8'))
   if b['signature']==signature and b['files'][target.name]==sha(target):
    log('verified',key);continue
  start=time.time();inner=slate(tr,meta,data,src,'base')
  paths=[];details={};models={}
  for tag in STANDARDS:
   x,inputs=view(inner,src,tag)
   model=MODELS/'duel'/(key+'_'+tag+'.lgb');paths.append(model)
   models[tag],details[tag]=fit(x,dev,inputs,'joint',seed,model,False)
  for tag in PARTS:
   model=MODELS/'duel'/(key+'_'+tag+'.lgb');paths.append(model)
   models[tag],details[tag]=fit_subtask(inner,dev,src,tag,seed,model)
  del inner,x;gc.collect()
  # Only after the entire matched set is fitted, load candidates in capture order.
  test=slate(te,meta,data,src,'base',held_order[te])
  response={}
  for tag in STANDARDS:
   panel,inputs=view(test,src,tag)
   response[tag]=apply(panel,inputs,{'joint':models[tag]},True)['joint']
  for tag in PARTS:response[tag]=apply(test,src,{'joint':models[tag]},True)['joint']
  response['factored']=log_expit(response['exposure'])+log_expit(response['conditional'])
  response['marginal']=log_expit(response['any_response'])+response['factored']
  put(target,q=te,ids=held_order[te],**response)
  done(key,[*paths,target],signature=signature,train=len(tr),held=len(te),models=details,seconds=round(time.time()-start,2))
  log('calibrated',key,'held queries',len(te),round(time.time()-start,1),'s')
if __name__=='__main__':
 for seed in (SEEDS if '--both'in sys.argv else [SEEDS[0]]):run(seed)

