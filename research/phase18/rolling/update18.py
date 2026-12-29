"""Independent historic updates, trained out of component and issued out of year."""
from registration18 import *
import kernel18 as kn
from renewal import decision18 as decision
assert Path(decision.__file__).parent==HERE.parent/'renewal'
import shield18 as shield
import torch
ARMS=('absence','history','real','unpaired','exchange')
def packet(day):
 verified(DOC+day);verified('rolling_prior_'+day)
 reg=read(P/day/'registration.npz')
 src=read(P/day/'prior.npz')
 assert np.array_equal(reg['origin'],src['origin'])
 n=len(reg['train'])
 ix=np.r_[reg['train'],reg['test']]
 fold=np.r_[reg['fold'],np.full(len(ix)-n,-1,'i2')]
 return reg,src['slate'][ix],src['known'],ix,fold,n
def screen(day):
 tag='rolling_screen_'+day
 if (J/(tag+'.json')).exists():
  assert verified(tag)['method']==sha(Path(kn.__file__));return
 reg,v,known,ix,fold,n=packet(day)
 assert np.array_equal(np.unique(fold),np.arange(-1,7))
 fp=bank.snapshots(day)[0]
 pack=dict(reg,packed=fp[reg['representatives']])
 results={};count=np.zeros(len(ix),'u1')
 controls=[];t0=time.time()
 for f in [0,1,2,3,4,5,6,-1]:
  loc=np.where(fold==f)[0];t=ix[loc]
  out,b=kn.apply(pack,fp[t],v[loc,0],f,size=160)
  if f>=0:assert not np.intersect1d(reg['block'][b.reference],reg['train_group'][loc]).size
  assert np.array_equal(out['real'][0],out['exchange'][0])
  for j in (0,3,4,5,8,9,10):assert np.array_equal(out['real'][1][:,:,j],out['exchange'][1][:,:,j])
  test=np.array([5,0,5,len(t)-1])
  reference,_=kn.apply(pack,fp[t[test]],v[loc[test],0],f,size=2,backend='cpu')
  errs=[]
  for mode,(ids,x)in out.items():
   assert np.array_equal(reference[mode][0],ids[test])
   errs.append(float(np.abs(reference[mode][1]-x[test]).max()))
   assert errs[-1]<.0003
   assert np.min(x)>=0 and np.max(x)<31.99
   for suffix,a in [('ids',ids),('x',np.round(x*2048).astype('u2'))]:
    key=mode+'_'+suffix
    if key not in results:results[key]=np.zeros((len(ix),*a.shape[1:]),dtype=a.dtype)
    results[key][loc]=a
  count[loc]+=1
  controls.append(dict(fold=f,n=len(t),reference=len(b.reference),exchanged=b.change,max_error=max(errs)))
  stamp(day,'screen',f,len(t),len(b.reference),round(time.time()-t0,2))
 assert (count==1).all()
 p=P/day/'screens.npz';compressed(p,**results)
 done(tag,[p],day=day,prior=rec('rolling_prior_'+day),register=rec(DOC+day),plan=PLAN,method=sha(Path(kn.__file__)),
   code=sha(Path(__file__)),checks=controls,torch=torch.__version__,seconds=time.time()-t0)
def location(day,mode,h,seed):return M/PANEL/day/f'{mode}_{h}_{seed}.txt'
def load_features(day,mode):
 k=decision.inputs(mode)
 obj=read(P/day/'screens.npz',k+'_ids',k+'_x')
 return obj[k+'_ids'],obj[k+'_x'].astype('f')/2048.
def forecast(day,mode,setup):
 name='rolling_update_'+day+'_'+mode
 if (J/(name+'.json')).exists():
  assert verified(name)['code']==sha(Path(__file__));return
 reg,v,known,ix,fold,n=setup
 t,x=load_features(day,mode)
 y=lookup(reg['train_row'],reg['train_target'],reg['train_y'],t[:n])
 z,names=decision.features(mode,known,v[:n],t[:n],x[:n])
 active=y==1;label=y!=0;freq=active.sum(1)
 g=np.unique(reg['train_group'],return_inverse=True)[1].ravel()
 wt=1/np.maximum(1,np.bincount(g)[g]/120.)**.35
 files=[];notes={};p0=time.time();ensemble={}
 for h in decision.HEADS:
  mask=label if h=='response'else np.ones_like(active)
  data=z[mask]
  target=(label if h=='record'else active)[mask]
  weight=wt/np.maximum(freq,1)**(.45 if h=='retrieval'else .15)
  w=np.broadcast_to(weight[:,None],mask.shape)[mask];w/=w.mean()
  notes[h]=dict(n=len(data),yes=int(target.sum()))
  params=dict(objective='binary',num_threads=3,learning_rate=.055,verbosity=-1,
       num_leaves=12 if h=='response'else 22,min_data_in_leaf=95 if h=='response'else 165,max_bin=127,
       max_depth=6,feature_fraction=.82,bagging_fraction=.80,bagging_freq=2,deterministic=True,force_col_wise=True,
       lambda_l2=12.,lambda_l1=.3,metric='binary_logloss',data_random_seed=1771)
  ref=lgb.Dataset(data,label=target.astype('i1'),weight=w,feature_name=list(names))
  ensemble[h]=[]
  for seed in decision.SEEDS:
   model=lgb.train(dict(params,seed=seed),ref,num_boost_round=85 if h=='response'else 136)
   f=location(day,mode,h,seed);q=tmp(f);model.save_model(str(q));copy=lgb.Booster(model_file=str(q))
   np.testing.assert_allclose(model.predict(data[:107],num_threads=2),copy.predict(data[:107],num_threads=2),rtol=0.,atol=1e-12)
   q.replace(f);files.append(f);ensemble[h].append(copy);del model
  del data,ref;gc.collect()
 del z;gc.collect()
 batches=[]
 for i in range(n,len(t),1750):
  s=slice(i,i+1750)
  orders,prob=decision.predict(t[s],x[s],v[s],known,mode,ensemble)
  batches.append(orders)
 idx=[-1,-4,-1,n,300+n,200+n]
 alt,_=decision.predict(t[idx],x[idx],v[idx],known,mode,ensemble)
 chosen={}
 for k in ('main','retrieval','observation','weak_cost','rank','rule','membership'):
  u=np.vstack([a[k]for a in batches])
  assert np.array_equal(alt[k],u[np.array(idx)-np.where(np.array(idx)>=n,n,0)])
  assert (np.diff(np.sort(u,1),axis=1)>0).all()
  chosen[k]=u
 f=P/day/(mode+'.npz')
 compressed(f,ix=ix[n:],reference=v[n:,0],**chosen);files.append(f)
 done(name,files,code=sha(Path(__file__)),policy=sha(Path(decision.__file__)),plan=PLAN,
   inputs=rec('rolling_screen_'+day),heads=notes,features=names,version=lgb.__version__,seconds=time.time()-p0)
def lock(day,setup):
 name='rolling_lock_'+day
 if (J/(name+'.json')).exists():verified(name);return
 reg,v,known,ix,fold,n=setup
 seen=np.zeros_like(known);seen[reg['targets']]=True
 ref=v[n:,0];a={};src={}
 for m in ARMS:
  k='rolling_update_'+day+'_'+m
  q=verified(k);src[m]=rec(k);assert q['inputs']==rec('rolling_screen_'+day)and q['plan']==PLAN
  desc=read(P/day/(m+'.npz'))
  assert np.array_equal(desc.pop('ix'),ix[n:])and np.array_equal(desc.pop('reference'),ref)
  a[m]=desc
 def protect(new):
  # The selected challenger rule only depends on the old order and the measured exposure forecast.
  gated=(~known[ref[:,0]])&(~seen[new[:,0]])
  return np.where(gated[:,None],shield.weave(ref[:,0],new),new)
 orders=dict(reference=ref,recalibrated=a['history']['rank'],history_all=a['history']['main'],
   challenger=protect(a['absence']['main']),exposure=a['absence']['main'],signed=a['real']['main'],
   signed_guard=protect(a['real']['main']),exchange=a['exchange']['main'],unpaired=a['unpaired']['main'],
   response_cost=a['real']['weak_cost'],only_order=a['absence']['rank'],no_prior=a['absence']['membership'],
   observation=a['absence']['observation'],rule=a['real']['rule'])
 assert np.array_equal(np.sort(orders['recalibrated'],1),np.sort(ref,1))
 f=P/day/'issued.npz'
 compressed(f,test=ix[n:],group=reg['group'],known=known,seen=seen,**orders)
 done(name,[f],n=len(ref),plan=PLAN,code=sha(Path(__file__)),decision=sha(Path(shield.__file__)),inputs=src)
if __name__=='__main__':
 assert LOCAL and SCOPE=='publication'
 torch.set_num_threads(2);torch.set_grad_enabled(False)
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 with threadpool_limits(3):
  if '--screen'in sys.argv:
   for day in WINDOWS[1:]:screen(day)
  else:
   for day in WINDOWS[1:]:
    verified('rolling_screen_'+day);setup=packet(day)
    for m in ARMS:forecast(day,m,setup);gc.collect()
    lock(day,setup)
