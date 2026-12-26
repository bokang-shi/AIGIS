"""Fit assay-aware direct rankings only on checked historical episodes.

Primary question: does a library contribute information beyond the frozen
per-molecule offer fields? The field ablation holds the exact training
candidates, split, seed, budget and objective fixed. Calibration labels are
never used to construct features or to select peers. A missing assay is
a distractor for recorded retrieval and is excluded from sign learning.
"""
from joint_panel_bank18 import HERE,DEV,SPEC,directory,read,sha,stamp,jsonread,write,custody,offer,source,encode,ep,Path,np,gc,os,time,argparse
import sys
SIG='8bef39c1d0cfd736c874e3061f213d7b9f5fd4eb63b71c76858e6eed9caafab2'
TASKS=('credit','without','activity','isolated','observation','balanced','list','specific')
PAIR={'without':'credit','isolated':'activity'}
def library():
 if os.name=='nt':sys.path.append(str(Path.home()/'Documents/Ballester-runtime/aigis/phase11/2026-12-12/lib'))
 import lightgbm
 assert lightgbm.__version__.startswith('4.6.')
 return lightgbm
def columns(names,tag):
 mask=np.array([not u.startswith('peer_')or tag not in PAIR for u in names])
 assert int(mask.sum())==(35 if tag in PAIR else 68)
 return mask
def recipe(tag,threads):
 sign=tag in ('activity','isolated')
 steps=167 if sign else 195 if tag=='list'else 215
 p=dict(objective='lambdarank'if tag=='list'else'binary',learning_rate=.064,
    num_leaves=37 if sign else 48,min_data_in_leaf=82 if sign else 125,max_bin=95,
    num_threads=threads,metric='None',max_depth=10,feature_fraction=.88,bagging_fraction=.92,bagging_freq=2,
    lambda_l1=.2,lambda_l2=6.,min_gain_to_split=.02,deterministic=True,
    seed=78041,data_random_seed=78041,feature_fraction_seed=78041,bagging_seed=78041,
    force_col_wise=True,verbosity=-1)
 if tag=='list':p.update(lambdarank_truncation_level=10,label_gain=[0,1])
 return steps,p
def prepare(h,tag):
 x=h['x'];y=h['y'];names=h['columns'].tolist();sel=columns(names,tag)
 assert x.shape==(len(y),24,68)and y.ndim==2
 sign=tag in ('activity','isolated')
 target=(y>=0)if tag=='observation'else(y==1)
 acceptable=(y>=0)if sign else np.ones_like(y,bool)
 if tag=='list':acceptable&=target.any(1,keepdims=True)&~target.all(1,keepdims=True)
 # One-budget weighting limits the leverage of heavily measured ligands.
 base=np.sqrt((np.maximum(h['total_active'],1.)+1.)/2.).astype('f')
 sample=np.broadcast_to(1./base[:,None],y.shape).copy()
 if sign:sample=1./np.sqrt(np.maximum(1.,(y>=0).sum(1,keepdims=True)))+np.zeros_like(y,'f')
 if tag=='balanced':
  prevalence=x[:,:,names.index('support')].astype('f')
  sample*=np.clip(np.exp((5.-prevalence)*.28),.22,4.)
 if tag=='specific':sample*=np.where(y==0,4.,1.)
 return np.ascontiguousarray(x[acceptable][:,sel]),target[acceptable].astype('i1'),sample[acceptable].astype('f'),np.array(names)[sel].tolist()
def load_historical(tag,d,smoke=False):
 x=[];y=[];weights=[];markers=[];inputs={};columns0=None
 for j in ((0,)if smoke else range(8)):
  if smoke:
   p0=custody(('reference','partition','history','guard','study','axis','prints','training_0'),True)
   rows,fp,names,obs,_=source(p0,j)
   for k in ('origin','ids','features'):rows[k]=rows[k][:620]
   h,_=encode(rows,obs[:620],fp[:620],[k[:620]for k in names],2,True)
  else:
   p=d/'history'/(str(j)+'.npz');m=p.with_suffix('.json')
   a=jsonread(m)
   assert a['source']==SIG and a['fold']==j and not a['pilot']and sha(p)==a['data']
   inputs[str(j)]=sha(m)
   h=read(p,'x','y','columns','origin','total_active')
   assert stamp(h['origin'])==a['ids']and a['features']==list(h['x'].shape)
  f,t,w,names=prepare(h,tag)
  if columns0 is None:columns0=names
  else:assert columns0==names
  x.append(f);y.append(t);weights.append(w);markers.append(h['origin']);del h;gc.collect()
 if not smoke:assert len(np.unique(np.concatenate(markers)))==sum(map(len,markers))==213310
 return np.concatenate(x),np.concatenate(y),np.concatenate(weights),columns0,inputs
def fit(tag,threads,preview=False):
 assert tag in TASKS and sha(SPEC)==SIG
 tic=time.monotonic();d=directory()if not preview else None
 version=sha(HERE/'joint_panel_fit18.py')
 if not preview:
  path=d/'fit'/(tag+'.txt')
  path.parent.mkdir(exist_ok=True,parents=True)
  note=path.with_suffix('.json')
  if note.exists():
   ok=jsonread(note)
   assert sha(path)==ok['model']and ok['source']==SIG and ok['script']==version
   for j,h in ok['inputs'].items():assert sha(d/f'history/{j}.json')==h
   print('Verified',tag,ok['model']);return
 lgb=library()
 data,y,w,names,inputs=load_historical(tag,d,preview)
 print('Loaded',tag,data.shape,int(y.sum()),'examples',time.monotonic()-tic,flush=True)
 rounds,params=recipe(tag,threads)
 w/=w.mean()
 group=np.full(len(y)//24,24,'i4')if tag=='list'else None
 assert len(y)==len(w)==len(data) and 0<np.mean(y)<1
 train=lgb.Dataset(data,label=y,weight=w,feature_name=names,group=group)
 validate=data[:1024].copy();del data;gc.collect()
 def iteration(env):
  if (env.iteration+1)%40==0:print('fit',tag,env.iteration+1,round(time.monotonic()-tic,2),flush=True)
 tree=lgb.train(params,train,num_boost_round=4 if preview else rounds,callbacks=[iteration])
 assert tree.current_iteration()==(4 if preview else rounds)
 probe=tree.predict(validate,raw_score=True,num_threads=1)
 assert np.isfinite(probe).all()
 if not preview:
  t=path.with_suffix('.part.'+str(os.getpid()))
  tree.save_model(str(t))
  verify=lgb.Booster(model_file=str(t));assert verify.feature_name()==names
  np.testing.assert_array_equal(probe,verify.predict(validate,raw_score=True,num_threads=1))
  t.replace(path)
  meta=dict(source=SIG,script=version,job=os.environ['PBS_JOBID'],tag=tag,configuration=params,
     importance=dict(zip(names,map(int,tree.feature_importance()))),columns=names,rounds=rounds,rows=len(y),
     positive=int(y.sum()),inputs=inputs,model=sha(path),probe=stamp(probe),seconds=time.monotonic()-tic)
  write(note,meta)
  print('Saved',tag,meta['model'],sha(note),flush=True)
 else:print('smoke fit',tag,len(names),probe.min(),probe.max(),flush=True)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run with assertions enabled')
 a=argparse.ArgumentParser()
 a.add_argument('--slot',type=int,required=True,choices=range(1,len(TASKS)+1))
 a.add_argument('--threads',type=int,default=4)
 a.add_argument('--preview',action='store_true')
 c=a.parse_args()
 fit(TASKS[c.slot-1],c.threads,c.preview)
