"""Relearn with identical feature columns, controlling for study response frequencies."""
from fit18 import *
PINS=sha(H/'PAIRING.md')
ARMS=('exchange1','expected','exchange2','exchange3','exchange4')
def fields(s,k):
 if k=='exchange1':return s.past[:,:,9:11]
 if k=='expected':return np.stack((s.past[:,:,7]-s.past[:,:,8],np.zeros_like(s.past[:,:,8])),2)
 i=int(k[-1])-2
 return s.extra[:,:,2*i:2*i+2]
def counter(s,k):
 name='residual_pair_'+k
 if (J/(name+'.json')).exists():
  assert verified(name)['code']==sha(Path(__file__));return
 alt=s.past.copy();alt[:,:,7:9]=fields(s,k)
 q=NS(**{**vars(s),'past':alt})
 meta=verified('residual_trees_early')
 assert meta['inputs']==s.pins and meta['code']==sha(H/'fit18.py') and meta['features']==sha(Path(op.__file__))
 start=time.time();n=s.n
 a,names=features(q,'early',slice(None,n))
 assert list(names)==meta['schema']
 g=np.unique(s.groups,return_inverse=True)[1].ravel()
 base=1/np.maximum(1,np.bincount(g)[g]/120.)**.35
 active=s.y==1;freq=active.sum(1);observed=s.y!=0
 files=[];summary={};probs={}
 heads=op.HEADS if k in ('exchange1','expected')else ('response',)
 for h in heads:
  mask=(observed if h=='response'else np.ones_like(active))&~s.veto[:n,None]
  target=(s.y<0 if h=='weak'else active)[mask]
  weight=base/np.maximum(freq,1)**(.45 if h=='active'else .15)
  w=np.broadcast_to(weight[:,None],mask.shape)[mask];w/=w.mean()
  x=a[mask]
  data=lgb.Dataset(x,label=target.astype('i1'),weight=w,feature_name=list(names))
  config=dict(objective='binary',num_threads=2,learning_rate=.052,verbosity=-1,
     num_leaves=12 if h=='response'else 20,min_data_in_leaf=90 if h=='response'else 135,max_bin=127,
     max_depth=6,feature_fraction=.78,bagging_fraction=.82,bagging_freq=2,deterministic=True,force_col_wise=True,
     lambda_l2=16.,lambda_l1=.35,metric='binary_logloss',data_random_seed=1771)
  group=[]
  for seed in op.SEEDS:
   net=lgb.train(dict(config,seed=seed),data,num_boost_round=91 if h=='response'else 137)
   f=path('paired_'+k,h,seed);q0=tmp(f);net.save_model(str(q0));replay=lgb.Booster(model_file=str(q0))
   np.testing.assert_allclose(net.predict(x[:315],num_threads=2),replay.predict(x[:315],num_threads=2),atol=1e-13,rtol=0)
   q0.replace(f);files.append(f);group.append(replay);del net
  summary[h]=dict(kind=h,count=len(x),positive=target.sum())
  assert summary[h] in meta['counts']
  del data,x;gc.collect()
  chunks=[]
  for i in range(n,len(s.t),2500):
   z,_=features(q,'early',slice(i,i+2500))
   chunks.append(infer(z,group));del z
  probs[h]=np.vstack(chunks).astype('f')
  stamp(k,h,len(files),round(time.time()-start,1))
 f=OUT/(k+'.npz');files.append(f);ro.compressed(f,row=s.rows,**probs)
 done(name,files,inputs=s.pins,code=sha(Path(__file__)),plan=PINS,schema=list(names),counts=summary,
    version=lgb.__version__,reference=sha(J/'residual_trees_early.json'),counter=sha(J/'residual_repetitions.json'))
if __name__=='__main__':
 assert SCOPE=='publication'
 with threadpool_limits(2):
  obj=verified('residual_repetitions');assert obj['plan']==PINS
  verified('residual_first')
  s=input_set();q0=read(OUT/'paired.npz')
  assert np.array_equal(q0['row'][s.n:],s.rows)
  s.extra=q0['extra'].astype('f')
  for k in ARMS:counter(s,k);gc.collect()
