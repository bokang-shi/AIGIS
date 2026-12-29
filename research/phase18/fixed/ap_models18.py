"""Cross-fitted AP credit heads for singleton, joint and directional outcomes.

A row is either a within-query singleton or an unordered pair. The denominator
always comes from the complete training label set for that query. Held queries
only contribute candidate identities and scores to this script.
"""
from duels18 import *
from coactive_controls18 import PARTS
from role18 import HEADS
import duels18 as d
import argparse
AP_HEADS=('unit','any_credit','joint_given_any','coverage_given_any','both_given_coverage','direction')
def targets(panel,a,task,rng):
 ids=panel.ids;n,k=ids.shape
 y=take(a['signed'][panel.rows],ids);den=a['n'][panel.rows].clip(1).astype('f')
 if task=='unit':
  q=np.repeat(np.arange(n),k);i=np.tile(np.arange(k),n)
  return q,i,i,(y[q,i]>0)/den[q],np.ones(len(q),'f')
 left,right=np.triu_indices(k,1)
 ap=y[:,left]>0;bp=y[:,right]>0;one=ap^bp
 hit=ap|bp;joint=ap&bp;known=(y[:,left]!=0)&(y[:,right]!=0)
 if task=='any_credit':
  # All positive events, and a known probability sample of the null events.
  use=hit|(rng.random(hit.shape)<.18)
 elif task=='direction':use=one
 elif task in ('joint_given_any','coverage_given_any'):use=hit
 elif task=='both_given_coverage':use=hit&known
 else:raise KeyError(task)
 q,z=np.where(use);i=left[z];j=right[z]
 if task=='any_credit':
  goal=hit[q,z]/den[q]
  w=np.where(hit[q,z],1.,1/.18).astype('f')
 else:
  w=1/den[q]
  if task=='direction':
   swap=rng.random(len(q))<.5
   i,j=np.where(swap,j,i),np.where(swap,i,j)
   goal=y[q,i]>0
  elif task=='coverage_given_any':goal=known[q,z]
  else:goal=joint[q,z]
 return q,i,j,goal.astype('f'),w/w.mean()
def singleton(panel,q,i):
 names=list(panel.fields)
 x=np.stack([panel.fields[k][q,i]for k in names],axis=1).astype('f')
 return x,names
def train(panel,src,a,task,seed,file,smoke):
 q,i,j,y,w=targets(panel,a,task,np.random.default_rng(seed+121))
 if task=='unit':x,names=singleton(panel,q,i)
 else:x,names=panel.transform(q,i,j,'priority'if task=='direction'else'joint',src['edges'])
 assert y.max()>0 and y.min()>=0. and y.max()<=1.
 large=task in ('unit','any_credit','direction')
 obj='cross_entropy'if task in ('unit','any_credit')else'binary'
 params=dict(objective=obj,learning_rate=.048,num_threads=THREADS,feature_fraction=.70,bagging_fraction=.87,bagging_freq=1,
  seed=seed,extra_trees=seed!=SEEDS[0],max_bin=91,num_leaves=27 if large else 16,min_data_in_leaf=51 if large else 28,
  lambda_l2=2.8,verbosity=-1,force_col_wise=True,deterministic=True)
 ds=lgb.Dataset(x,label=y.astype('f'),weight=w.astype('f'),feature_name=names)
 iters=9 if smoke else (170 if large else 133)
 log('ap fit',task,x.shape,round(y.sum(),3))
 m=lgb.train(params,ds,num_boost_round=iters)
 if not smoke:
  atomic(file,lambda f:f.write(m.model_to_string().encode('utf8')))
  old=m.predict(x[:146],num_threads=THREADS)
  m=lgb.Booster(model_file=str(file))
  np.testing.assert_allclose(old,m.predict(x[:146],num_threads=THREADS),rtol=1.e-8,atol=1.e-8)
 assert m.feature_name()==names
 imp=m.feature_importance('gain')
 return m,dict(objective=obj,pairs=len(y),events=int((y>0).sum()),credit=float(y.sum()),columns=len(names),iterations=iters,
  params=params,features={names[i]:round(float(imp[i]),5)for i in np.argsort(-imp)[:12]})
def shortlist(a):
 z=read(OUT/'scores.npz','ids','priority','boost','entry','challenge')
 base=a['rank_review'];old=a['orig'];ids=z['ids']
 j,ok=inverse(ids,base);assert ok.all()
 used=np.zeros_like(ids,bool)
 r=np.arange(len(ids));used[r[:,None],j]=True
 # The two extra slots retain missing incumbents first. They then consider
 # chemistry, pharmacology and upstream admission jointly.
 old_idx,present=inverse(ids,old);assert present.all()
 clipped=np.zeros_like(used);clipped[r[:,None],old_idx]=True
 leader=.35*z['entry']+.30*(z['priority']+z['boost'])+.35*z['challenge']
 key=np.where(clipped,100.,leader.clip(-60.,60.))
 loc=np.argsort(-np.where(used|(ids<0),-np.inf,key),axis=1,kind='stable')[:,:2]
 out=np.column_stack((base,take(ids,loc)))
 validate(out,a['ok']);assert inverse(out,old)[1].all()
 return out
def extra_models(k,seed):
 out={};files={}
 for tag,names in [(f'controlpair_{k}_{seed}',PARTS),(f'duel_{k}_base_{seed}',('priority','joint','response'))]:
  stamp=json.loads((REPORT/(tag+'.json')).read_text())
  for head in names:
   p=MODELS/'duel'/(tag+'_'+head+'.lgb')
   digest=sha(p);assert digest==stamp['files'][p.name]
   files[p.name]=digest;out[head]=lgb.Booster(model_file=str(p))
 return out,files
def predict(panel,src,models):
 n,k=panel.ids.shape;left,right=np.triu_indices(k,1)
 pred={name:np.empty((n,k if name=='unit'else len(left)),'f')for name in models}
 def get(name,mat,names):
  m=models[name]
  assert m.feature_name()==names
  return m.predict(mat,num_threads=THREADS,raw_score=True)
 for lo in range(0,n,360):
  hi=min(n,lo+360);count=hi-lo;sl=slice(lo,hi)
  q=np.repeat(np.arange(lo,hi),k);i=np.tile(np.arange(k),count)
  pred['unit'][sl]=get('unit',*singleton(panel,q,i)).reshape(count,k)
  q=np.repeat(np.arange(lo,hi),len(left));i=np.tile(left,count);j=np.tile(right,count)
  sym,columns=panel.transform(q,i,j,'joint',src['edges'])
  direct=('priority','direction','response')
  for name in models:
   if name in direct or name=='unit':continue
   pred[name][sl]=get(name,sym,columns).reshape(count,-1)
  if lo==0:
   mirror,_=panel.transform(q,j,i,'joint',src['edges'])
   np.testing.assert_allclose(sym,mirror,atol=1.e-6)
  for part,(a,b)in enumerate([(i,j),(j,i)]):
   x,keys=panel.transform(q,a,b,'priority',src['edges'])
   for name in direct:
    if name not in pred:continue
    scores=.5*get(name,x,keys).reshape(count,-1)
    if part:pred[name][sl]-=scores
    else:pred[name][sl]=scores
 assert all(np.isfinite(v).all()for v in pred.values())
 return pred
def run(seed,smoke):
 src=library(False);a=bank()
 for k in range(1 if smoke else 4):
  train_ix=np.flatnonzero(a['fold']!=k);test=np.flatnonzero(a['fold']==k);start=time.time()
  if smoke:train_ix=train_ix[:1200];test=test[:90]
  assert not np.intersect1d(a['groups'][train_ix],a['groups'][test]).size
  meta=read(OUT/f'base_{k}.npz')
  assert np.array_equal(meta['fold'],a['fold'])and np.array_equal(meta['group'],a['groups'])
  folder=OUT/'roles';stem=f'apcredit_{k}_{seed}';p=folder/(stem+'.npz')
  model_paths={tag:MODELS/'roles'/(stem+'_'+tag+'.lgb')for tag in AP_HEADS}
  more,files=extra_models(k,seed)
  proof=json.loads((REPORT/f'base_{k}.json').read_text())
  backing=OUT/f'cache/base_{k}.npy';x=np.load(backing,mmap_mode='r')
  assert sha(backing)==proof['files'][backing.name]
  stamp=REPORT/(stem+'.json')
  signature=dict(seed=seed,reference=files,base=proof['files'],code=sha(HERE/'ap_models18.py'),feature_code=sha(HERE/'duels18.py'))
  if stamp.exists()and not smoke:
   record=json.loads(stamp.read_text('utf8'))
   if record['signature']==signature and all(f.is_file()and record['files'][f.name]==sha(f)for f in [p,*model_paths.values()]):
    log('verified',stem);continue
  inner=slate(train_ix,meta,x,src,'base')
  models={};stats={}
  for name,path in model_paths.items():models[name],stats[name]=train(inner,src,a,name,seed,path,smoke)
  del inner;gc.collect()
  # Actual frozen order appears only in scoring after every fit is sealed.
  ask=shortlist(a)[test]
  panel=slate(test,meta,x,src,'base',ask)
  results=predict(panel,src,{**models,**more})
  if not smoke:
   put(p,ids=ask,q=test,**results)
   done(stem,[p,*model_paths.values()],train=len(train_ix),held=len(test),models=stats,signature=signature,seconds=round(time.time()-start,2))
  log('ap-credit ready',stem,len(test),round(time.time()-start,1),'s')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--seed',type=int,default=0,choices=(0,1))
 parser.add_argument('--smoke',action='store_true')
 args=parser.parse_args()
 run(SEEDS[args.seed],args.smoke)

