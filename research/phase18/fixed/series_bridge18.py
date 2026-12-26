"""Strictly nested transfer of historical programs to the original 72 positions.

Outer development labels are absent from all fits and sampling. Every outer
and inner native candidate address is verified against its donor exclusions.
Both replay and historical variants see identical recipients and fit samples.
"""
from series_trees18 import *
from features import nested_source,slices,PAIRS
from scipy.special import logsumexp
SEED0=702913
BRANCHES=('native','historical','distilled','combined')
OBJECTIVES=('active','observed','conditional','rank')
CLASSES=('native','causal','rates','program')
def load_native(k):
 c=read(BANK/'bank_later.npz','fold','groups','ok')
 a=read(ORIGINAL,'fold','group')
 assert sha(ORIGINAL)==OLD_PINS['series_original.npz']
 np.testing.assert_array_equal(c['fold'],a['fold']);np.testing.assert_array_equal(c['groups'],a['group'])
 f=a['fold'];g=a['group']
 tr=np.flatnonzero(f!=k);te=np.flatnonzero(f==k)
 assert not np.intersect1d(g[tr],g[te]).size
 counts=np.zeros(N,'i1');ids=np.full((N,72),-1,'i2')
 x=np.zeros((N,72,204),'f2')
 columns=None;files=[]
 if ON_CX3:
  catalog=json.loads((Path(os.environ['BIO'])/'inputs/native.json').read_text())
 else:original_units=json.loads((REPORT/f'base_{k}.json').read_text())['units']
 for group,h in slices(k):
  path=nested_source(group,h)
  if ON_CX3:signature=catalog[path.name]['sha']
  else:signature=next(v['sha']for v in original_units if v['group']==group and v['recipient_fold']==h)
  assert signature==sha(path)
  data=read(path,'query','ids','names','x')
  if columns is None:columns=data['names'].tolist()
  assert columns==data['names'].tolist()and len(columns)==204
  positions=data['query']
  np.testing.assert_array_equal(positions,np.flatnonzero(f==h))
  if h==k:assert group==6+k
  else:assert {h,k}==set(PAIRS[group])
  permitted=(f!=k)&(f!=h)
  assert not np.intersect1d(g[permitted],g[te]).size and not np.intersect1d(g[permitted],g[positions]).size
  files.append(dict(receiver=h,outer=k,index=group,sha=signature,exclusions=sorted(set([h,k]))))
  counts[positions]+=1
  x[positions]=data['x'].transpose(1,2,0)
  ids[positions]=data['ids']
  del data;gc.collect()
 assert np.all(counts==1)and np.isfinite(x).all()
 validate(ids,c['ok'],pad=True)
 assert sha(BASE)==BASE_SHA
 np.testing.assert_array_equal(ids[te],read(BASE,'ids')['ids'][te])
 # Filter to the approved internal training folds before placing labels.
 signed=np.zeros((N,72),'i1')
 valid=ids>=0;keys=np.where(valid,np.arange(N)[:,None].astype('i8')*TGT+ids,-1)
 for name,y in (('pos',1),('neg',-1)):
  z=read(BANK/'bank_later.npz',name)[name]
  z=np.sort(z[f[z//TGT]!=k])
  assert not np.intersect1d(z//TGT,te).size
  ix=np.searchsorted(z,keys).clip(max=len(z)-1)
  matched=z[ix]==keys
  assert not signed[matched].any()
  signed[matched]=y
 assert not signed[te].any()and not signed[~valid].any()
 return dict(x=x,names=columns,tr=tr,te=te,groups=g,ids=ids,y=signed,sources=files)
def align_history(k,data,with_sequence=False):
 ref,z,card,stamp=slates(True,6,validate_matrix=False)
 base,extra,receipt0=nested_inputs(card)
 idx=extra['reverse'][:,k]
 ids=data['ids'];valid=ids>=0
 np.testing.assert_array_equal(idx>=0,valid)
 candidates=extra['ids'];rows=np.arange(N)[:,None]
 np.testing.assert_array_equal(np.where(valid,candidates[rows,idx],-1),ids)
 sel=selection(card['layout'],'active')
 # Never expose the size, ordering or position of the pooled address cache.
 # All quantities below refer only to the exact outer-specific native slate.
 history=np.zeros((N,72,len(sel[0])),'f2')
 for j in range(0,N,256):
  q=np.arange(j,min(j+256,N));val=base[q[:,None],idx[q]]
  history[q]=val[:,:,sel[0]]
 history[~valid]=0
 dirs=score_dirs(True)
 values={};receipt_refs=dict(inputs=stamp,inner=receipt0)
 names=list(TASKS)
 if with_sequence:names+=['sequence_panel','sequence_bare']
 for arm in names:
  key=arm if arm.startswith('sequence_')else'prior_'+arm
  packet=dirs[0]/f'{key}_6.npz'
  summary=REPORT/f'series_original_{key}.json'
  info=json.loads(summary.read_text())
  if arm.startswith('sequence_'):
   cfg=info['configuration']
   assert cfg['role']=='original'and set(cfg['history'])==set('1234')
  else:
   cfg=info['registration']
   assert cfg['role']=='original'and cfg['training']==[1,2,3,4]and cfg['score']==[6]
  assert sha(packet)==info['files'][packet.name]
  receipt_refs[key]=sha(summary)
  p=read(packet,'inner','receipt','inner_receipt','ids_digest')
  assert p['inner_receipt'].item()==receipt0 and p['receipt'].item()==stamp and p['ids_digest'].item()==digest(z['ids'])
  assert p['inner'].shape[:2]==candidates.shape
  if p['inner'].ndim==2:
   values[arm]=np.where(valid,p['inner'][rows,idx],0.).astype('f')
  else:
   for j,tag in enumerate(read(packet,'heads')['heads']):
    values[arm+'_'+str(tag)]=np.where(valid,p['inner'][rows,idx,j],0.).astype('f')
  del p
 context=np.column_stack((z['context'][:,sel[1]],z['descriptors']))
 return dict(raw=history,tags=sel[2][:len(sel[0])],q=context,qtags=sel[2][len(sel[0]):],value=values,inputs=receipt_refs)
def construct(x,ids,names,history):
 valid=ids>=0
 y=history['value']
 out={}
 def raw(name):return x[:,:,names.index(name)].astype('f')
 def add(key,v):
  assert v.shape==valid.shape and np.isfinite(v).all()and key not in out
  out[key]=np.where(valid,v,0.).astype('f2')
 def evidence(v):
  score=np.where(valid,v,-1.e5)
  rank=np.argsort(np.argsort(-score,axis=1,kind='stable'),axis=1,kind='stable')
  gap=score-np.partition(score,-10,axis=1)[:,-10:-9]
  top=score-score.max(1,keepdims=True)
  pool=score-logsumexp(score,axis=1,keepdims=True)
  return dict(centred=gap.clip(-9.,12.),relative=top.clip(-16.,0.),log_rank=np.log1p(rank),share=pool.clip(-16.,0.))
 for name,v in y.items():
  add(name,v)
  if name in ('active','observed','ranking','direct','pooled','sequence_panel_priority','sequence_bare_priority'):
   for label,transformed in evidence(v).items():add(name+'_'+label,transformed)
 active=log_expit(y['active'])
 obs=log_expit(y['observed'])
 factor=obs+log_expit(y['conditional'])
 weak=obs+log_expit(-y['conditional'])
 split=.62*active+.38*factor
 for label,feature in [('factorised',factor),('weak',weak),('response_ratio',factor-active),
     ('neighbor_increment',y['active']-y['neighbor_null']),('within_increment',y['active']-y['response_null']),
     ('pooled_increment',y['pooled']-y['direct']),('post_increment',y['active']-y['pooled'])]:
  add(label,feature)
 for stream,v in (('split',split),('weak',weak)):
  transformed=evidence(v)
  for label,feature in transformed.items():add(stream+'_'+label,feature)
  for name in ('order','anchor','record','mol_log','adjust_log','prior'):
   b=evidence(raw(name))
   add(stream+'_'+name+'_gap',transformed['centred']-b['centred'])
   add(stream+'_'+name+'_vote',transformed['log_rank']-b['log_rank'])
   add(stream+'_'+name+'_dual',np.minimum(transformed['relative'],b['relative']))
 if 'sequence_panel_priority'in y:
  add('residual_latent',y['sequence_panel_reported']-active)
  add('residual_observed',y['sequence_panel_observed']-obs)
  add('residual_receptor',y['sequence_panel_priority']-y['sequence_bare_priority'])
 return np.stack(list(out.values()),axis=2),list(out)
def sample(data):
 tr=data['tr'];ids=data['ids'];y=data['y'];mask=ids>=0
 group=data['groups']
 seen=np.zeros(len(ids),bool);seen[tr]=True
 known=(y!=0)
 fixed=known.copy()
 for key in ('anchor','order','mol_log','adjust_log','record'):
  val=data['x'][:,:,data['names'].index(key)].astype('f')
  top=np.argsort(-np.where(mask,val,-1.e6),axis=1,kind='stable')[:,:12]
  fixed[np.arange(len(ids))[:,None],top]=True
 rng=np.random.default_rng(SEED0)
 take=mask&seen[:,None]&(fixed|(rng.random(mask.shape)<.17))
 q,j=np.where(take)
 assert not np.intersect1d(q,data['te']).size
 label=y[q,j]
 weight=np.where(fixed[q,j],1.,1./.17)
 sizes=np.bincount(group[tr])
 weight*=(1.+sizes[group[q]]/96.)**(-.19)
 weight/=weight.mean()
 return dict(q=q,j=j,target=label,weight=weight.astype('f'))
def columns(data,info,distilled,q,j):
 fields={}
 for source,mat,names in [('native',data['x'],data['names']),('raw',info['raw'],info['tags']),('distilled',distilled[0],distilled[1])]:
  out=np.empty((len(q),len(names)),'f')
  for start in range(0,len(q),65536):
   sl=slice(start,start+65536)
   out[sl]=mat[q[sl],j[sl]]
  fields[source]=(out,[source+'/'+s for s in names])
 fields['context']=(info['q'][q].astype('f'),['context/'+s for s in info['qtags']])
 return fields
def features(tags,mode):
 parts={'native':['native'],'historical':['native','raw','context'],'distilled':['native','distilled'],
  'combined':['native','raw','context','distilled']}[mode]
 return np.column_stack([tags[t][0]for t in parts]),sum((tags[t][1]for t in parts),[])
def fit_one(mode,task,mat,names,selected,seed,destination,signature,trial=False):
 y=selected['target'];weight=selected['weight'];q=selected['q']
 ranking=task=='rank';conditional=task=='conditional'
 if ranking:
  counts=np.bincount(q,weights=y==1)
  use=counts[q]>0;group=np.unique(q[use],return_counts=True)[1].astype('i4')
  weights=None
 elif conditional:
  use=y!=0;group=None;weights=np.ones(int(use.sum()),'f')
 else:use=np.ones(len(y),bool);group=None;weights=weight
 label=(y[use]!=0 if task=='observed'else y[use]==1).astype('i1')
 assert np.unique(label).size==2
 path=destination/(mode+'_'+task+'.txt')
 state=path.with_suffix('.json')
 if not trial and path.exists()and state.exists():
  current=json.loads(state.read_text())
  if current['signature']==signature and current['sha']==sha(path):
   return lgb.Booster(model_file=str(path)),(path,state)
 params=dict(objective='lambdarank'if ranking else'binary',metric='None',num_threads=THREADS,
   seed=seed,learning_rate=.051,deterministic=True,force_col_wise=True,num_leaves=18 if conditional else 30,
   max_depth=8,max_bin=88,verbosity=-1,lambda_l1=.04,lambda_l2=5.,min_data_in_leaf=38 if conditional else 96,
   feature_fraction=.78,feature_fraction_seed=seed+23,extra_trees=False)
 if ranking:params.update(lambdarank_truncation_level=12,lambdarank_norm=True,label_gain=[0,1])
 else:params.update(bagging_fraction=.87,bagging_freq=2)
 if trial:params.update(min_data_in_leaf=3,num_leaves=7)
 ds=lgb.Dataset(mat if use.all()else mat[use],label=label,weight=weights,group=group,params=params)
 net=lgb.train(params,ds,num_boost_round=8 if trial else 132 if conditional else 174)
 atomic(path,lambda f:f.write(net.model_to_string().encode('utf8')))
 reloaded=lgb.Booster(model_file=str(path))
 np.testing.assert_allclose(reloaded.predict(mat[:186],raw_score=True,num_threads=THREADS),net.predict(mat[:186],raw_score=True,num_threads=THREADS),atol=1.e-10)
 jwrite(state,dict(signature=signature,task=task,mode=mode,sha=sha(path),examples=len(label),positive=label.sum(),
  parameters=params,iterations=net.current_iteration(),columns=names,gain=net.feature_importance(importance_type='gain').tolist()))
 return reloaded,(path,state)
def train_fold(k,sequence=False):
 assert ON_CX3 and k in range(4)
 start=time.time();seed=SEED0+k*8011
 data=load_native(k);log('validated donor exclusions',k)
 info=align_history(k,data,sequence)
 dist=construct(data['x'],data['ids'],data['names'],info)
 subset=sample(data)
 q,j=subset['q'],subset['j']
 selected=columns(data,info,dist,q,j)
 test=data['te'];ii,jj=np.where(data['ids'][test]>=0)
 valid=columns(data,info,dist,test[ii],jj)
 assert not np.intersect1d(data['groups'][test],data['groups'][q]).size
 code={name:sha(HERE/name)for name in ('series_bridge18.py','series_trees18.py','series_locations18.py','features.py','bench.py')}
 tag=('calendar_set'if sequence else'calendar')+'_'+str(k)
 spec=dict(model='original_only',outer=k,seed=seed,inputs=info['inputs'],native=data['sources'],source=code,
   donor_groups=digest(np.unique(data['groups'][q])),held_groups=digest(np.unique(data['groups'][test])),
   selected=digest(np.column_stack((q,j))),label_digest=digest(subset['target']),grouping=sha(BANK/'bank_later.npz'),
   model_base=BASE_SHA,rows=len(q),test=len(test),held_labels=0,sequence=sequence)
 signature=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
 results,models,_=score_dirs(True)
 folder=models/'bridge'/tag;out=results/'bridge'/f'{tag}.npz'
 paths0=[];answers={}
 modes=('native','distilled','combined')if sequence else BRANCHES
 for mode in modes:
  x,tags=features(selected,mode);e,keys=features(valid,mode)
  assert tags==keys and len(tags)==len(set(tags))
  assert np.isfinite(x).all()and np.isfinite(e).all()
  outputs=np.zeros((len(test),72,len(OBJECTIVES)),'f')
  log('fit',mode,x.shape,'at seconds',round(time.time()-start,1))
  for index,task in enumerate(OBJECTIVES):
   model,paths1=fit_one(mode,task,x,tags,subset,seed,folder,signature)
   outputs[ii,jj,index]=model.predict(e,raw_score=True,num_threads=THREADS)
   paths0.extend(paths1);del model;gc.collect()
   log('verified transfer head',mode,task,round(time.time()-start,1))
  assert np.isfinite(outputs).all()
  answers[mode]=outputs
  del e,x;gc.collect()
 compressed(out,q=test,ids=data['ids'][test],heads=np.array(OBJECTIVES),**answers)
 paths0.append(out)
 done('series_bridge_'+tag,paths0,configuration=spec,signature=signature,
   source='Original development nested holdout. Conditional signs measured only. One training sample and one common outer address roster.',
   seconds=round(time.time()-start,2))
 log('verified original calibrated exposure',k,sha(out))
def fixture():
 assert not ON_CX3
 z=read(BASE,'ids');n=350
 ids=np.tile(np.arange(72,dtype='i2'),(n,1));ids[::5,-1]=-1
 rng=np.random.default_rng(51190)
 names=['order','anchor','record','mol_log','adjust_log','prior']
 x=rng.normal(size=(n,72,len(names))).astype('f2')
 label=np.zeros((n,72),'i1');label[:290,0]=1;label[:240,1]=-1
 data=dict(names=names,x=x,ids=ids,tr=np.arange(290),te=np.arange(290,n),groups=np.arange(n),y=label)
 y={key:rng.normal(size=(n,72)).astype('f')for key in TASKS}
 for arm in ('sequence_panel','sequence_bare'):
  for key in ('reported','observed','priority'):y[arm+'_'+key]=rng.normal(size=(n,72)).astype('f')
 info=dict(value=y,raw=x,tags=names,q=x[:,0],qtags=names)
 distilled=construct(x,ids,names,info)
 subset=sample(data);matrix=columns(data,info,distilled,subset['q'],subset['j'])
 for mode in BRANCHES:
  mat,tags=features(matrix,mode)
  for task in OBJECTIVES:
   net,_=fit_one(mode,task,mat,tags,subset,SEED0,F_TEMP/'test/bridge','fixture',True)
   assert np.isfinite(net.predict(mat[:50],raw_score=True,num_threads=THREADS)).all()
 log('verified original role assignment fixture',len(BRANCHES)*len(OBJECTIVES),len(distilled[1]))
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:train_fold(SLOT-1,'--sequence'in sys.argv)
