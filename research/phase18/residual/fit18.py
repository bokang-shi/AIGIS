"""Fit on registered first-year assays. Issue immutable forecasts before joining outcomes."""
from paths18 import *
from threadpoolctl import threadpool_limits
from types import SimpleNamespace as NS
import sign18 as op
import gc
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'renewal'),str(H.parent/'rolling')]
from renewal import decision18 as d
import roster18 as ro
from competition18 import lookup,lgb
OUT=R/'residual'
PLAN=sha(H/'PLAN.md')
def input_set():
 proof={}
 for k in ('early','recent'):
  tag='residual_measure_'+k;info=verified(tag)
  assert info['plan']==PLAN and info['code']==sha(H/'curves18.py')
  proof[k]=sha(J/(tag+'.json'))
 for k in ('history','screen','predictions','follow','fit_absence'):
  ro.expect(k);proof[k]=sha(ro.mark(k))
 z=read(ro.ROOT/'queries.npz','slate','row','train_group','fit_row','fit_t','fit_y')
 n=len(z['train_group']);assert n==22294
 a=read(ro.ROOT/'neighbour.npz','real_id','real_feature')
 ids=a['real_id'];x=a['real_feature'].astype('f')/2048.
 y=lookup(z['fit_row'],z['fit_t'],z['fit_y']*2-1,ids[:n])
 early=read(OUT/'early.npz');recent=read(OUT/'recent.npz')
 for obj in (early,recent):
  assert np.array_equal(ids,obj['ids'])and np.array_equal(z['row'],obj['row'])
 assert np.array_equal(early['cols'],recent['cols'])and np.array_equal(ids[:,:10],z['slate'][:,0])
 known=read(ro.ROOT/'update.npz','known')['known']
 veto=early['veto'].any(1)
 c=read(ro.ROOT/'shield.npz','row','challenger')
 assert np.array_equal(z['row'][n:],c['row'])
 init=read(ro.ROOT/'orders.npz','absence__main')
 return NS(pins=proof,n=n,t=ids,v=z['slate'],x=x,y=y,past=early['x'].astype('f'),new=recent['x'].astype('f'),
   groups=z['train_group'],veto=veto,known=known,order=c['challenger'],unprotected=init['absence__main'],rows=c['row'])
def features(s,mode,idx):
 return op.features(mode,d,s.known,s.v[idx],s.t[idx],s.x[idx],s.past[idx],s.new[idx])
def path(mode,kind,seed):return OUT/'trees'/f'{mode}_{kind}_{seed}.txt'
def fit(s,mode):
 tag='residual_trees_'+mode
 if (J/(tag+'.json')).exists():
  meta=verified(tag);assert meta['features']==sha(Path(op.__file__))and meta['inputs']==s.pins;return
 z,labels=features(s,mode,slice(None,s.n))
 active=s.y==1;freq=active.sum(1);observed=s.y!=0
 g=np.unique(s.groups,return_inverse=True)[1].ravel()
 base=1/np.maximum(1,np.bincount(g)[g]/120.)**.35
 rows=[];files=[];time0=time.time()
 for kind in op.HEADS:
  mask=(observed if kind=='response'else np.ones_like(active))&~s.veto[:s.n,None]
  target=(s.y<0 if kind=='weak'else active)[mask]
  weight=base/np.maximum(freq,1)**(.45 if kind=='active'else .15)
  w=np.broadcast_to(weight[:,None],mask.shape)[mask];w/=w.mean()
  x=z[mask]
  data=lgb.Dataset(x,label=target.astype('i1'),weight=w,feature_name=list(labels))
  config=dict(objective='binary',num_threads=3,learning_rate=.052,verbosity=-1,
     num_leaves=12 if kind=='response'else 20,min_data_in_leaf=90 if kind=='response'else 135,max_bin=127,
     max_depth=6,feature_fraction=.78,bagging_fraction=.82,bagging_freq=2,deterministic=True,force_col_wise=True,
     lambda_l2=16.,lambda_l1=.35,metric='binary_logloss',data_random_seed=1771)
  for seed in op.SEEDS:
   net=lgb.train(dict(config,seed=seed),data,num_boost_round=91 if kind=='response'else 137)
   f=path(mode,kind,seed);q=tmp(f);net.save_model(str(q));replay=lgb.Booster(model_file=str(q))
   assert net.num_trees()==replay.num_trees()
   np.testing.assert_allclose(net.predict(x[:315],num_threads=2),replay.predict(x[:315],num_threads=2),atol=1e-13,rtol=0)
   q.replace(f);files.append(f);del net,replay
  rows.append(dict(kind=kind,count=len(x),positive=target.sum()))
  del data,x;gc.collect();stamp(mode,kind,round(time.time()-time0,1))
 done(tag,files,inputs=s.pins,code=sha(Path(__file__)),features=sha(Path(op.__file__)),plan=PLAN,
    schema=list(labels),counts=rows,version=lgb.__version__)
def infer(x,m):
 n,w,d0=x.shape
 return np.mean([p.predict(x.reshape(n*w,d0),num_threads=3).reshape(n,w)for p in m],0)
def forecast(s):
 tag='residual_first'
 if (J/(tag+'.json')).exists():verified(tag);return
 n=s.n
 base=[lgb.Booster(model_file=str(ro.ROOT/'models'/f'absence_record_{i}.txt'))for i in d.SEEDS]
 z,names=features(s,'exposure',slice(n,None))
 assert list(names)==base[0].feature_name()
 record=infer(z,base);del base,z
 out={'row':s.rows,'reference':s.order,'veto':s.veto[n:]}
 post={'record':record.astype('f'),'row':s.rows}
 proofs={}
 for mode in op.VARIANTS:
  label='residual_trees_'+mode
  receipt=verified(label);proofs[mode]=sha(J/(label+'.json'))
  assert receipt['inputs']==s.pins and receipt['features']==sha(Path(op.__file__))
  bank={h:[lgb.Booster(model_file=str(path(mode,h,i)))for i in op.SEEDS]for h in op.HEADS}
  pieces={k:[]for k in op.HEADS}
  for i in range(n,len(s.t),2300):
   z,names=features(s,mode,slice(i,i+2300))
   assert list(names)==receipt['schema']
   for k in op.HEADS:pieces[k].append(infer(z,bank[k]))
   del z
  scores={k:np.vstack(vals)for k,vals in pieces.items()}
  for k,v in scores.items():post[mode+'__'+k]=v.astype('f')
  r=op.issue(s.order,s.known,s.t[n:],s.veto[n:],record,**scores)
  check=np.array([13,2,1,len(s.order)-1,2,7503])
  small,_=features(s,mode,n+check)
  repeat=op.issue(s.order[check],s.known,s.t[n+check],s.veto[n+check],record[check],
    **{k:infer(small,m)for k,m in bank.items()})
  for k,v in r.items():
   assert np.array_equal(v[check],repeat[k])
   assert np.array_equal(v[s.veto[n:]],s.order[s.veto[n:]])
   out[mode+'__'+k]=v
  stamp(mode,len(out),int((r['matched'][:,0]!=s.order[:,0]).sum()))
  del bank;gc.collect()
 p=OUT/'first.npz';q=OUT/'probability.npz';ro.compressed(p,**out);ro.compressed(q,**post)
 done(tag,[p,q],plan=PLAN,source=sha(Path(__file__)),feature=sha(Path(op.__file__)),inputs=s.pins,models=proofs)
if __name__=='__main__':
 assert SCOPE=='publication'
 with threadpool_limits(3):
  s=input_set()
  for mode in op.VARIANTS:fit(s,mode);gc.collect()
  forecast(s)
