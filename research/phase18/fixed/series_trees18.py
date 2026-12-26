"""Chronological historical pretraining. Never fits to either later development cohort.

The full model estimates the probability of a reported active. Two orthogonal
heads estimate measurement and conditional sign. The latter only sees signed
measurements. Matched controls keep the same candidate mask and samples.
"""
from series_targets18 import *
if not ON_CX3:sys.path.append(str(R/'phase11/2026-12-12/lib'))
import lightgbm as lgb
import gc
K=128;REPLAY=72
COMPONENTS=('direct','study','fragments','biochem','protein','assay')
TASKS=('active','observed','conditional','direct','pooled','neighbor_null','response_null','ranking')
SUBSETS={
 'direct':('direct',),'pooled':('direct','study','fragments'),
 'neighbor_null':tuple('scrambled'if k=='protein'else k for k in COMPONENTS),
 'response_null':tuple('permuted'if k=='biochem'else k for k in COMPONENTS)}
SEED=731073
def selection(layout,task):
 groups=SUBSETS.get(task,COMPONENTS)
 def category(k):
  if k.startswith(('fragments_','study_','scrambled_','protein_','direct_')):return k.split('_')[0]
  if k=='document_concentration':return 'study'
  if k.endswith('_coverage'):return 'fragments'
  return 'direct'
 used=[i for i,k in enumerate(layout['features'])if k.split('/')[0]in groups]
 selected=[i for i,k in enumerate(layout['context'])if category(k)in groups]
 labels=[layout['features'][i]for i in used]+['molecule/'+layout['context'][i]for i in selected]+['structure/'+str(i)for i in range(17)]
 assert len(set(labels))==len(labels)
 return np.array(used),np.array(selected),labels
def history_samples(lookup,ids,task,slot):
 n=len(ids);labels=signs(lookup,ids)
 if task=='conditional':
  valid=(np.abs(labels)==1)
  q,j=np.where(valid);weight=np.ones(len(q),'f');y=(labels[q,j]==1)
  probability=1.
 else:
  # The directional and shuffled models see the same symmetric ligand,
  # study, fragment and receptor slate. Nonreports are sampled by a
  # fixed, outcome-independent function of position in that shared slate.
  hard=np.zeros(K,bool);hard[:7]=True
  for i in (64,80,96):hard[i:i+2]=True
  fixed=hard[None,:]|(labels!=0)
  rng=np.random.default_rng(SEED+slot)
  probability=.027
  extra=rng.random(labels.shape,dtype='f')<probability
  valid=fixed|extra
  if task!='observed':valid&=labels!=2
  if task=='ranking':valid&=(labels==1).any(1)[:,None]
  q,j=np.where(valid)
  weight=np.where(fixed[q,j],1.,1./probability).astype('f')
  y=labels[q,j]!=0 if task=='observed'else labels[q,j]==1
  if task=='ranking':weight.fill(1.)
 group=None
 if task=='ranking':
  group=np.unique(q,return_counts=True)[1].astype('i4')
  assert group.sum()==len(q)
 assert len(np.unique(y))==2
 assert np.all(ids[q,j]>=0)
 # Single reports, multi-target panels and highly repeated compounds are
 # all counted once per distinct signed molecule/target when appropriate.
 summary={**lookup['summary'], 'nominated_active':int((labels==1).sum()),'nominated_weak':int((labels==-1).sum()),
   'nominated_conflict':int((labels==2).sum()),'sample':len(q),'positive':int(y.sum()),'p':probability,
   'selection':digest(q.astype('i8')*K+j)}
 return dict(q=q.astype('i4'),j=j.astype('i2'),target=y.astype('i1'),weight=weight,group=group,summary=summary)
def project(x,meta,sel,q,j,out):
 ix,context,names=sel
 assert out.shape==(len(q),len(names))
 out[:,:len(ix)]=x[q,j][:,ix]
 out[:,len(ix):len(ix)+len(context)]=meta['context'][q][:,context]
 out[:,-17:]=meta['descriptors'][q]
def design(studies,sel,task):
 # Allocate once and stream the selected columns from contiguous scratch.
 n=sum(len(info['q'])for _,_,info in studies)
 mat=np.empty((n,len(sel[2])),'f')
 target=np.empty(n,'i1');weights=np.empty(n,'f')
 groups=[];first=0
 for x,meta,info in studies:
  m=len(info['q'])
  for b in range(0,m,65536):
   sl=slice(b,min(b+65536,m))
   project(x,meta,sel,info['q'][sl],info['j'][sl],mat[first+b:first+sl.stop])
  target[first:first+m]=info['target']
  weights[first:first+m]=info['weight']
  if task=='ranking':groups.append(info['group'])
  first+=m
 weights/=weights.mean()
 assert first==n and weights.min()>0.
 group=np.concatenate(groups)if groups else None
 return mat,target,weights,group
def fit_model(studies,sel,task,path,quick=False):
 mat,target,weight,groups=design(studies,sel,task)
 log('prepared',task,mat.shape,int(target.sum()))
 isrank=task=='ranking';small=task=='conditional'
 params=dict(objective='lambdarank'if isrank else'binary',metric='None',num_threads=THREADS,
    num_leaves=39 if small else 61,max_depth=10,min_data_in_leaf=110 if small else 240,
    seed=SEED,lambda_l2=4.,lambda_l1=.04,learning_rate=.071,feature_fraction=.88,
    max_bin=127,deterministic=True,force_col_wise=True,verbosity=-1)
 if isrank:params.update(label_gain=[0,1],lambdarank_truncation_level=12,lambdarank_norm=True)
 else:params.update(bagging_freq=3,bagging_fraction=.86)
 if quick:params.update(num_leaves=7,min_data_in_leaf=3,max_depth=4)
 ds=lgb.Dataset(mat,label=target,weight=None if isrank else weight,group=groups,params=params)
 ds.construct()
 ref=mat[:180].copy()
 del mat;gc.collect()
 watch=time.monotonic()
 def progress(env):
  if (env.iteration+1)%40==0:log('iteration',env.iteration+1,round(time.monotonic()-watch,1))
 progress.order=12
 steps=12 if quick else 232 if small else 248 if isrank else 264
 model=lgb.train(params,ds,num_boost_round=steps,callbacks=[progress])
 atomic(path,lambda f:f.write(model.model_to_string().encode('utf8')))
 reloaded=lgb.Booster(model_file=str(path))
 regenerated=reloaded.predict(ref,raw_score=True,num_threads=THREADS)
 np.testing.assert_allclose(regenerated,model.predict(ref,raw_score=True,num_threads=THREADS),rtol=1.e-10,atol=1.e-10)
 summary=dict(parameters=params,iterations=reloaded.current_iteration(),feature_names=sel[2],round_trip=len(ref),
    importance={name:float(v)for name,v in zip(sel[2],reloaded.feature_importance(importance_type='gain'))})
 return reloaded,summary
def predict(model,x,meta,sel,ids):
 assert x.shape[:2]==ids.shape
 out=np.full(ids.shape,-30.,'f')
 for start in range(0,len(x),384):
  idx=np.arange(start,min(start+384,len(x)))
  ii,j=np.where(ids[idx]>=0);q=idx[ii]
  view=np.empty((len(q),len(sel[2])),'f')
  project(x,meta,sel,q,j,view)
  out[q,j]=model.predict(view,raw_score=True,num_threads=THREADS)
 assert np.isfinite(out).all()
 return out
def nested_inputs(z):
 stem=REPORT/'series_inner_original.json'
 info=json.loads(stem.read_text())
 assert info['registration']['spec']=='original'and info['layout']==z['layout']
 assert info['registration']['input_receipt']==z['specification']['input_receipt']
 file=paths(True,6)/'inner.npz'
 assert sha(file)==info['files'][file.name]
 inner=read(file)
 x=Path(info['matrix']);assert sha(x)==info['digest']
 tensor=np.memmap(x,mode='r',shape=tuple(info['shape']),dtype='f2')
 return tensor,inner,sha(stem)
def transfer(model,sel,layout,wide,slot,inner=False):
 assert not inner or (wide and slot==6)
 x,z,card,pin=slates(wide,slot)
 assert layout==card['layout']
 ids=z['ids']
 score=predict(model,x,z,sel,ids)
 if slot==6:
  assert ids.shape==(N,K+REPLAY)
  np.testing.assert_array_equal(ids[:,K:],read(BASE,'ids')['ids'])
 result=dict(scores=score,ids_digest=np.array(digest(ids)),receipt=np.array(pin))
 if inner:
  extra,t,stamp=nested_inputs(card)
  values=predict(model,extra,z,sel,t['ids'])
  result.update(inner=values,inner_receipt=np.array(stamp))
  q=np.arange(N);fold=read(ORIGINAL,'fold')['fold']
  loc=t['reverse'][q,fold];observed=values[q[:,None],loc]
  # The inner address bank includes every frozen outer request. It was
  # assembled independently and scored without native channel inputs.
  mask=loc>=0
  np.testing.assert_array_equal(mask,ids[:,K:]>=0)
  np.testing.assert_allclose(score[:,K:][mask],observed[mask],atol=1.e-6,rtol=1.e-6)
 return result
def train(wide,task,history_only=False):
 begin=time.time();results,models,_=score_dirs(wide)
 periods=[1,2,3]if history_only else[1,2,3,4]
 output=[4]if history_only else[6]if wide else[5,6]
 name=('rolling_'if history_only else'prior_')+task
 file=models/(name+'.txt')
 record=file.with_suffix('.json');refs={};studies=[];sources={};groups=[];docs=[]
 for i in periods:
  x,z,c,pin=slates(wide,i)
  labels=history(wide,i,z['query'])
  if groups:
   assert not np.intersect1d(np.concatenate(groups),labels['identity']).size
   assert not np.intersect1d(np.concatenate(docs),labels['report_doc']).size
  groups.append(labels['identity']);docs.append(labels['report_doc'])
  if studies:assert layout==c['layout']
  else:layout=c['layout']
  np.testing.assert_array_equal(z['eligible'],labels['eligible'])
  sample=history_samples(labels,z['ids'],task,i)
  studies.append((x,z,sample));refs[str(i)]=pin;sources[str(i)]=sample['summary']
  log('prepared temporal historical sample',role(wide),task,i,sample['summary']['sample'])
 config=dict(role=role(wide),parent=refs,worker=sha(HERE/'series_trees18.py'),labels=sha(HERE/'series_targets18.py'),
   directories=sha(HERE/'series_locations18.py'),training=periods,score=output,task=task,lightgbm=lgb.__version__)
 sel=selection(layout,task)
 key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 model=None
 if file.exists()and record.exists():
  rec=json.loads(record.read_text())
  if rec['key']==key and rec['sha']==sha(file):
   model=lgb.Booster(model_file=str(file));log('reused sealed head',name)
 if model is None:
  model,summary=fit_model(studies,sel,task,file)
  jwrite(record,dict(key=key,sha=sha(file),configuration=config,sources=sources,fit=summary))
  log('sealed historical head',file.name,sha(file))
 del x,z,studies;gc.collect()
 files=[file,record]
 for slot in output:
  payload=transfer(model,sel,layout,wide,slot,inner=bool(wide and slot==6))
  path=compressed(results/f'{name}_{slot}.npz',**payload)
  files.append(path)
  log('scored',role(wide),slot,payload['scores'].shape)
 done('series_'+role(wide)+'_'+name,files,registration=config,signature=key,
   scope='Historical fit only. A nonreport means unknown. Conditional sign fitting uses measured labels only.',
   seconds=round(time.time()-begin,2))
def fixture():
 assert not ON_CX3
 from series_verify18 import basis_fixture
 tables,record,z,layout=basis_fixture()
 z['descriptors']=np.ones((len(z['ids']),17),'f')
 q=np.arange(68);j=np.zeros(len(q),'i4');label=np.where(q%3>0,1,-1)
 labels=dict(n=len(q),q=q,t=z['ids'][q,j],sign=label,summary={})
 for task in TASKS:
  info=history_samples(labels,z['ids'],task,1)
  sel=selection(layout,task)
  studies=[(z['X'],z,info)]
  path=F_TEMP/'test'/('head_'+task+'.txt')
  model,_=fit_model(studies,sel,task,path,quick=True)
  value=predict(model,z['X'],z,sel,z['ids'])
  second=predict(model,z['X'][:,::-1],z,sel,z['ids'][:,::-1])
  np.testing.assert_array_equal(value[:,::-1],second)
 log('all chronological heads passed',len(TASKS))
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:
  assert ON_CX3 and 1<=SLOT<=len(TASKS)
  train('--wide'in sys.argv,TASKS[SLOT-1],'--rolling'in sys.argv)
