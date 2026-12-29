"""Grouped training of a fixed-cardinality disjoint report likelihood.

The fit receives all valid 72-slot entries. No negative subsampling is used.
Count information enters only the training partition function. Output logits
are unconditioned on the evaluation query's outcomes or number of assays.
"""
from bench import *
from series_paths18 import digest,compressed
import project_panel18 as panel
import observed_topology18 as topo
import observed_sets18 as likelihood
import series_bridge18 as baseline
import gc
lgb=baseline.lgb
MODEL=MODELS/'observed'
RESULT=OUT/'observed'
SEED=325288
STEM='observed_sets_'
CODE=('observed_train18','observed_topology18','observed_sets18','project_panel18','bench','series_bridge18','series_trees18','series_locations18','series_paths18','features')
# Context, C/P23 pretrained columns, objective, group reweighting
ARMS={
 'point':('plain',False,'unconditional',False),
 'active':('plain',False,'active',False),
 'plain':('plain',False,'conditional',False),
 'history':('history',False,'conditional',False),
 'protein':('protein',False,'conditional',False),
 'shuffle':('shuffle',False,'conditional',False),
 'topology':('full',False,'conditional',False),
 'parallel':('full',False,'independent',False),
 'point_graph':('full',False,'unconditional',False),
 'group':('full',False,'conditional',True),
 'distilled':('plain',True,'conditional',False),
 'distill_null':('shuffle',True,'conditional',False),
 'distill_graph':('full',True,'conditional',False)}
TESTS=[('plain','point'),('plain','active'),('history','plain'),('protein','plain'),('topology','history'),
    ('topology','protein'),('topology','shuffle'),('topology','plain'),('topology','parallel'),
    ('topology','point_graph'),('point_graph','point'),('group','topology'),('distilled','plain'),
    ('distill_graph','distilled'),('distill_graph','distill_null'),('distill_graph','topology')]
def prior_values(k,data):
 # Use only sealed pretraining outputs, without loading the large scratch
 # feature tensors. This is the same address filter as align_history.
 stem=REPORT/f'series_bridge_calendar_{k}.json'
 item=json.loads(stem.read_text());cfg=item['configuration']
 assert item['signature']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 assert cfg['native']==data['sources']and cfg['model']=='original_only'and not cfg['held_labels']
 assert cfg['source']=={n:sha(HERE/n)for n in cfg['source']}
 assert cfg['grouping']==sha(BANK/'bank_later.npz')and cfg['outer']==k and not cfg['sequence']
 pins=cfg['inputs']
 packet=baseline.paths(True,6);summ=REPORT/'series_original_roles_6.json';inner=REPORT/'series_inner_original.json'
 assert sha(inner)==pins['inner']and sha(summ)==pins['inputs']
 def checked(s,p,*keys):
  assert sha(p)==json.loads(s.read_text())['files'][p.name]
  return read(p,*keys)
 outer=checked(summ,packet/'slates.npz','ids')
 extra=checked(inner,packet/'inner.npz','ids','reverse')
 ids=data['ids'];rev=extra['reverse'][:,k];valid=ids>=0;ii=np.arange(len(ids))[:,None]
 np.testing.assert_array_equal(rev>=0,valid)
 np.testing.assert_array_equal(np.where(valid,extra['ids'][ii,rev],-1),ids)
 folders=baseline.score_dirs(True);values={}
 for name in baseline.TASKS:
  label='prior_'+name
  f=folders[0]/(label+'_6.npz');card=REPORT/('series_original_'+label+'.json')
  assert pins[label]==sha(card)
  meta=json.loads(card.read_text())['registration']
  assert meta['role']=='original'and meta['training']==[1,2,3,4]and meta['score']==[6]
  x=checked(card,f,'inner','receipt','inner_receipt','ids_digest')
  assert x['inner_receipt'].item()==pins['inner']and x['receipt'].item()==pins['inputs']
  assert x['ids_digest'].item()==digest(outer['ids'])and x['inner'].shape==extra['ids'].shape
  values[name]=np.where(valid,x['inner'][ii,rev],0.).astype('f')
 return dict(value=values),sha(stem)
def sampling(d):
 y=d['y'];rows=d['tr'];te=d['te'];groups=d['groups'];ids=d['ids']
 assert not y[te].any()and not y[ids<0].any()
 use=rows[(y[rows]!=0).any(1)]
 i,j=np.where(ids[use]>=0)
 q=use[i];assert not np.intersect1d(groups[q],groups[te]).size
 label=y[q,j]
 sizes=np.bincount(i);ptr=np.r_[0,np.cumsum(sizes)].astype('i4')
 assert np.all((sizes>=2)&(sizes<=72))
 counts=np.stack([np.add.reduceat((label==v).astype('i4'),ptr[:-1])for v in [1,-1]],axis=1)
 assert 1<=counts.sum(1).min()<=counts.sum(1).max()<=12
 assert np.array_equal(q,np.repeat(use,sizes))
 # For one reweighting control reduce the influence of large chemistry
 # clusters, keeping every label and every choice set.
 _,idx,size=np.unique(groups[use],return_inverse=True,return_counts=True)
 w=1./np.sqrt(size[idx.ravel()].astype('d'))
 w=w/w.mean()
 mixture,tally=np.unique(counts,axis=0,return_counts=True)
 count_mass=np.column_stack((mixture,tally)).astype('i4')
 return dict(q=q,j=j,label=label,start=ptr,train=use,weight=w[i],mixture=count_mass)
def contexts(d,table,support,rotation):
 for name,p in [('real',None),('shuffle',rotation)]:
  value,tags=topo.blocks(d,support,table,topo.ALL_REL,p)
  yield name,value,tags
def groups(data,z,distilled,recipe):
 mode,pretrained,objective,balanced=recipe
 v,cols=z['shuffle'if mode=='shuffle'else'real']
 assert cols==topo.names(topo.ALL_REL)
 n=len(topo.BASIC);h=n+len(topo.CTX)*len(topo.HIST)
 sections=[(data['x'],['native/'+t for t in data['names']]),(v[:,:,:n],cols[:n])]
 if mode in ('full','shuffle','history'):sections.append((v[:,:,n:h],cols[n:h]))
 if mode in ('full','shuffle','protein'):sections.append((v[:,:,h:],cols[h:]))
 if pretrained:sections.append((distilled[0],['pretrained/'+t for t in distilled[1]]))
 names=sum([names for _,names in sections],[])
 assert len(names)==len(set(names))
 return sections,names
def flatten(parts,q,j):
 total=sum(m.shape[2]for m,_ in parts)
 out=np.empty((len(q),total),'f')
 pos=0
 for mat,cols in parts:
  assert mat.shape[2]==len(cols)
  for i in range(0,len(q),32000):
   s=slice(i,i+32000)
   out[s,pos:pos+len(cols)]=mat[q[s],j[s]]
  pos+=len(cols)
 assert np.isfinite(out).all()
 return out
def fit(mode,train,columns,selection,recipe,seed,folder,stamp,trial=False):
 path=folder/(mode+'.txt');receipt=path.with_suffix('.json')
 if not trial and path.exists()and receipt.exists():
  rec=json.loads(receipt.read_text())
  if rec['stamp']==stamp and rec['sha']==sha(path)and rec['columns']==columns:
   return lgb.Booster(model_file=str(path)),[path,receipt],rec
 y=selection['label'];weight=selection['weight']if recipe[3]else np.ones(len(y),'d')
 cost=likelihood.Objective(selection['start'],y,weight,recipe[2])
 # The unconditional null has nonzero intercepts. At 1–2 reports in
 # 72 choices, a uniform starting law can prevent any improving split.
 init=np.zeros(2,'d')
 if recipe[2]=='unconditional':
  init=np.log((np.array([(y==1).sum(),(y==-1).sum()])+.5)/((y==0).sum()+.5))
 def objective(scores,dataset):return cost(scores+init if recipe[2]=='unconditional'else scores,dataset)
 # All valid options retained for exact normalization in every iteration.
 p=dict(num_class=2,metric='None',num_threads=THREADS,learning_rate=.055,
   deterministic=True,force_col_wise=True,num_leaves=22,max_depth=7,max_bin=56,verbosity=-1,
   lambda_l2=4.,lambda_l1=.025,min_data_in_leaf=72,feature_fraction=.76,
   feature_fraction_seed=seed+23,seed=seed,max_delta_step=2.,bagging_fraction=1.,
   min_sum_hessian_in_leaf=.15)
 if trial:p.update(num_leaves=6,min_data_in_leaf=8,max_bin=16,lambda_l2=.8)
 ds=lgb.Dataset(train,label=(y==1).astype('i1'),params=p)
 rounds=9 if trial else 132
 model=lgb.train(dict(**p,objective=objective),ds,num_boost_round=rounds)
 assert len(cost.history)==rounds and np.isfinite(cost.history).all()and cost.history[-1]<cost.history[0]
 saved=model.model_to_string().encode('utf8')
 if trial:restored=lgb.Booster(model_str=saved.decode('utf8'))
 else:
  atomic(path,lambda f:f.write(saved))
  restored=lgb.Booster(model_file=str(path))
 take=np.linspace(0,len(y)-1,241,dtype='i4')
 np.testing.assert_array_equal(model.predict(train[take],raw_score=True,num_threads=THREADS),
    restored.predict(train[take],raw_score=True,num_threads=THREADS))
 rec=dict(columns=columns,settings=p,intercept=init.tolist(),recipe=recipe,iterations=restored.current_iteration(),stamp=stamp,
    exposure=int(len(y)),active=int(np.sum(y==1)),weak=int(np.sum(y==-1)),objective=recipe[2],
    sha=hashlib.sha256(saved).hexdigest(),gain=model.feature_importance(importance_type='gain').tolist(),
    loss=cost.history,group_rebalanced=bool(recipe[3]))
 if not trial:jwrite(receipt,rec)
 return restored,[path,receipt],rec
def score(d,context,distill,sample,seed,folder,stamp,trial=False):
 te=d['te'];ii,jj=np.where(d['ids'][te]>=0)
 q,j=sample['q'],sample['j'];files=[];answers={};loss={}
 for name,recipe in ARMS.items():
  start=time.time();parts,features=groups(d,context,distill,recipe)
  x=flatten(parts,q,j);test=flatten(parts,te[ii],jj)
  log('fitting',name,x.shape,recipe)
  model,outputs,meta=fit(name,x,features,sample,recipe,seed,folder,stamp,trial)
  files.extend(outputs);del x;gc.collect()
  raw=model.predict(test,num_threads=THREADS,raw_score=True)
  assert raw.shape==(len(ii),2)and np.isfinite(raw).all()
  probe=np.array([0,len(ii)-2,1,7,1])
  mini=flatten(parts,te[ii[probe]],jj[probe])
  np.testing.assert_array_equal(mini,test[probe])
  np.testing.assert_array_equal(model.predict(mini,num_threads=THREADS,raw_score=True),raw[probe])
  np.testing.assert_array_equal(model.predict(mini[1:2],num_threads=THREADS,raw_score=True),raw[probe[1:2]])
  raw+=np.asarray(meta['intercept'])
  out=np.zeros((len(te),72,2),'f');out[ii,jj]=raw
  answers[name]=out
  loss[name]=dict(initial=meta['loss'][0],terminal=meta['loss'][-1],trees=meta['iterations'],
     max_abs=float(np.max(np.abs(raw))),features=len(features),seconds=time.time()-start)
  del test,raw,model;gc.collect()
  log('sealed',name,loss[name])
 return answers,files,loss

def run(k):
 assert ON_CX3 and 0<=k<4
 start=time.time()
 tests=likelihood.checks();api,compiler=likelihood.library()
 log('verified partition',compiler,tests)
 data=baseline.load_native(k);te=data['te'];sample=sampling(data)
 assert np.min(np.sum(data['ids']>=0,axis=1))>=12
 prior,prior_hash=prior_values(k,data)
 distill=baseline.construct(data['x'],data['ids'],data['names'],prior);del prior;gc.collect()
 log('verified observation inputs',k,len(sample['train']),len(sample['q']))
 events,record=panel.verified()
 np.testing.assert_array_equal(read(BANK/'bank_later.npz','ok')['ok'],events['eligible'])
 table,support,rotation,graph=topo.graphs(events)
 assert graph['episodes']==524021 and graph['observations']==795092 and graph['papers']==22219
 assert graph['shuffle']['moved']==2111 and graph['multi_target']==134479
 del events;gc.collect()
 context={name:(values,tags)for name,values,tags in contexts(data,table,support,rotation)}
 del table;gc.collect()
 np.testing.assert_array_equal(context['real'][0][:,:,:len(topo.BASIC)],context['shuffle'][0][:,:,:len(topo.BASIC)])
 seed=SEED+8011*k
 spec=dict(outer=k,role='original_only',prediction_queries=len(te),held_labels=0,conditional_labels=False,
   bank=sha(BANK/'bank_later.npz'),native=data['sources'],registration=sha(panel.NOTE),prior=prior_hash,
   graphs=graph,recipes=ARMS,order=list(ARMS),features={key:digest(v[0])for key,v in context.items()},
   code={key:sha(HERE/(key+'.py'))for key in CODE},seed=seed,compiler=compiler,tests=tests,
   training_queries=len(sample['train']),omitted_no_record=len(data['tr'])-len(sample['train']),
   ids=digest(data['ids']),training=digest(sample['train']),observations=digest(sample['label']),
   donor_groups=digest(np.unique(data['groups'][data['tr']])),held_groups=digest(np.unique(data['groups'][te])),
   rows=len(sample['label']),counts=sample['mixture'].tolist(),lightgbm=str(lgb.__version__))
 stamp=hashlib.sha256(json.dumps(spec,sort_keys=True,default=lambda x:x.item()).encode()).hexdigest()
 folder=MODEL/str(k);log('fit start',k,stamp)
 answers,files,summary=score(data,context,distill,sample,seed,folder,stamp)
 path=compressed(RESULT/f'fit_{k}.npz',q=te,ids=data['ids'][te],counts=sample['mixture'],**answers)
 done(STEM+str(k),[path,*files],registration=spec,signature=stamp,fit=summary,seconds=time.time()-start)
 log('observed complete',k,sha(path),time.time()-start)
def trial():
 assert not ON_CX3
 rng=np.random.default_rng(14167)
 n=128;t=23
 names=['order','anchor','record','mol_log','adjust_log','prior']
 x=rng.normal(size=(n,72,len(names))).astype('f2')
 ids=np.tile(np.arange(72,dtype='i2'),(n,1));ids[::2,-1]=-1
 y=np.zeros(ids.shape,'i1')
 y[::2,:2]=1;y[1::3,2]=-1;y[3::5,4:6]=-1;y[-t:]=0
 x[:,:,0]+=(y==1).astype('f2')*1.8;x[:,:,2]+=(y==-1).astype('f2')*1.6
 d=dict(x=x,ids=ids,names=names,y=y,tr=np.arange(n-t),te=np.arange(n-t,n),groups=np.arange(n))
 prior=dict(value={name:rng.normal(size=ids.shape).astype('f')for name in baseline.TASKS})
 distill=baseline.construct(x,ids,names,prior)
 support=np.column_stack([np.full(72,90),np.full(72,61),np.full(72,29)]).astype('f')
 table0={name:rng.random((72,72),dtype=np.float32)for name in topo.ALL_REL}
 for mat in table0.values():np.fill_diagonal(mat,0.)
 rotation,_=topo.rotate(support,np.ones(72,bool))
 context={name:(values,tags)for name,values,tags in contexts(d,table0,support,rotation)}
 sample=sampling(d)
 output,_,history=score(d,context,distill,sample,SEED,OUT,'fixture',True)
 assert set(output)==set(ARMS)and all(np.isfinite(v).all()for v in output.values())
 assert all(v['terminal']<v['initial']for v in history.values())
 print('verified',len(output),'objectives and contexts')
if __name__=='__main__':trial()if '--fixture'in sys.argv else run(SLOT-1)

