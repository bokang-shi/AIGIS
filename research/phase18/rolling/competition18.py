"""Learn one full-catalogue competition rule on 2016-17. No subsequent outcomes."""
from paths18 import *
import linked_bank18 as bank
from threadpoolctl import threadpool_limits
import gc
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
HERE=Path(__file__).resolve().parent
WINDOWS=bank.DAYS[-4:]
TARGETS=20429
WIDTH=48
PANEL='rolling'
HEADS=('report','sign','active')
SEEDS=(831019,172291)
P=O/PANEL
PLAN=sha(HERE/'PLAN.md')
def compressed(f,**kw):
 q=tmp(f)
 with q.open('wb')as b:np.savez_compressed(b,**kw)
 q.replace(f)
def rec(k):return sha(J/(k+'.json'))
def lookup(row,target,label,ids):
 keys=row.astype('i8')*TARGETS+target
 assert len(np.unique(keys))==len(keys)
 index=np.argsort(keys)
 z=np.arange(len(ids),dtype='i8')[:,None]*TARGETS+ids
 j=index[np.searchsorted(keys[index],z).clip(max=len(keys)-1)]
 return np.where(keys[j]==z,label[j],0)
def dataset(day):
 check=verified('rolling_queries_'+day)
 t=read(P/day/'all.npz')
 y=bank.foundation(day+'/molecular','origin','x','ids','cols')
 assert np.array_equal(t['origin'],y['origin'])and check['n']==len(t['origin'])
 n=len(t['ids']);w=WIDTH-16
 a,b=y['ids'][:,:w],t['ids']
 assert not t['risk'][a].any()and t['risk'][b].all()
 ids=np.column_stack([a,b])
 assert np.all(np.diff(np.sort(ids,1),axis=1)>0)and ids.min()>=0
 cols=['known','local_order']+['near_'+s for s in y['cols']]+['other_'+s for s in t['cols']]+['arm_'+s for s in t['methods']]
 cols+=['direct_peak','direct_margin','direct_positive','direct_weak','unseen_peak','unseen_margin','direct_volume','other_votes']
 x=np.zeros((n,WIDTH,len(cols)),dtype='f')
 x[:,:w,0]=1;x[:,:w,1]=np.arange(1,w+1);x[:,w:,1]=np.arange(1,17)
 k=2+len(y['cols']);j=k+len(t['cols'])
 x[:,:w,2:k]=y['x'][:,:w];x[:,w:,k:j]=t['x']
 x[:,w:,j:j+len(t['methods'])]=t['ranks']
 d=x[:,:w,2:k];r=x[:,w:,k:j]
 def peak(m,c):return m[:,:,c].max(1,keepdims=True)
 x[:,:,-8]=peak(d,8);x[:,:w,-7]=d[:,:,8]-peak(d,8)
 x[:,:,-6]=peak(d,11);x[:,:,-5]=peak(d,12)
 x[:,:,-4]=peak(r,0);x[:,w:,-3]=r[:,:,0]-peak(r,0)
 x[:,:,-2]=peak(d,13);x[:,w:,-1]=(t['ranks']>0).sum(2)
 assert np.isfinite(x).all()
 return ids,x,[str(k)for k in cols],t
def path(h,seed):return M/PANEL/'parent'/f'{h}_{seed}.txt'
def fit():
 name='rolling_parent'
 if (J/(name+'.json')).exists():
  assert verified(name)['code']==sha(Path(__file__));return
 day=WINDOWS[0];assert day=='2015_12'
 ids,x,names,meta=dataset(day)
 c=bank.foundation(day+'/episodes','queries','pair','sign','receptor','first','papers')
 assert np.array_equal(c['queries'],meta['origin'])and c['first'].max()<=2017
 docs,src=np.unique(c['papers'][:,1],return_inverse=True);src=src.ravel()
 weights=np.zeros(len(ids),int)
 np.maximum.at(weights,c['papers'][:,0],np.bincount(src)[src])
 assert weights.min()>0
 weights=np.maximum(weights/100.,1.)**(-.35)
 # Three observed states plus unmeasured. Mixed assay signs supervise report only.
 y=lookup(c['pair'],c['receptor'],np.choose(c['sign'].astype('i4')+1,[2,-1,1]),ids)
 pos=(y==1);report=(y!=0)
 stats={};files=[]
 for h in HEADS:
  target=report if h=='report'else pos
  mask=np.abs(y)==1 if h=='sign'else np.ones_like(y,bool)
  w=weights/pos.sum(1).clip(1)**(.45 if h=='active'else .15)
  w=np.broadcast_to(w[:,None],mask.shape)[mask];w/=w.mean()
  q=x[mask];raw=target[mask]
  train=lgb.Dataset(q,raw.astype('i1'),weight=w,feature_name=names)
  params=dict(objective='binary',verbosity=-1,num_threads=3,force_col_wise=True,deterministic=True,
     learning_rate=.064,num_leaves=13 if h=='sign'else 24,min_data_in_leaf=95 if h=='sign'else 190,max_bin=127,
     max_depth=6,bagging_freq=2,bagging_fraction=.85,feature_fraction=.86,lambda_l1=.4,lambda_l2=14.,data_random_seed=1771)
  stats[h]=dict(candidates=len(raw),yes=raw.sum(),unfamiliar=int(((target&mask)[:,32:]).sum()))
  for seed in SEEDS:
   model=lgb.train(dict(params,seed=seed),train,num_boost_round=92 if h=='sign'else 150)
   f=path(h,seed);q0=tmp(f);model.save_model(str(q0))
   copy=lgb.Booster(model_file=str(q0))
   np.testing.assert_allclose(model.predict(q[:145],num_threads=2),copy.predict(q[:145],num_threads=2),atol=1e-13,rtol=0.)
   q0.replace(f);files.append(f);del model,copy
  del train,q;gc.collect();stamp(day,h,stats[h])
 done(name,files,code=sha(Path(__file__)),plan=PLAN,year=2017,base=rec('rolling_queries_'+day),
  native=bank.PINS[bank.HOME+day+'/molecular.npz'],burn=bank.PINS[bank.HOME+day+'/episodes.npz'],
  heads=stats,features=names,version=lgb.__version__)
def score(ids,x,m):
 z=x.reshape(-1,x.shape[2])
 p,r,a=[np.mean([x.predict(z,num_threads=3)for x in m[h]],axis=0).reshape(ids.shape)for h in HEADS]
 v=.5*(p*r+a)
 def first(k,part=slice(None)):
  j=np.argsort(-k[:,part],axis=1,kind='stable')[:,:10]
  return np.take_along_axis(ids[:,part],j,1)
 return np.stack([first(v),first(v,slice(0,32)),first(v,slice(32,None)),first(p*r),first(a)],axis=1)
def issue(day):
 tag='rolling_prior_'+day
 if (J/(tag+'.json')).exists():
  assert verified(tag)['source']==sha(Path(__file__));return
 fit_info=verified('rolling_parent')
 assert fit_info['year']<=int(day[:4])and fit_info['code']==sha(Path(__file__))
 ids,x,names,meta=dataset(day)
 assert fit_info['features']==names
 models={h:[lgb.Booster(model_file=str(path(h,i)))for i in SEEDS]for h in HEADS}
 v=np.vstack([score(ids[k:k+1250],x[k:k+1250],models)for k in range(0,len(ids),1250)])
 idx=[13,1,0,1,210,len(ids)-1]
 assert np.array_equal(score(ids[idx],x[idx],models),v[idx])
 assert not meta['risk'][v[:,1]].any() and meta['risk'][v[:,2]].all()and np.all(np.diff(np.sort(v,2),axis=2)>0)
 dest=P/day/'prior.npz';compressed(dest,origin=meta['origin'],slate=v,known=~meta['risk'])
 done(tag,[dest],source=sha(Path(__file__)),plan=PLAN,base=rec('rolling_queries_'+day),
   parent=rec('rolling_parent'),native=bank.PINS[bank.HOME+day+'/molecular.npz'],n=len(ids),
   unfamiliar_top10=int(meta['risk'][v[:,0]].sum()),unfamiliar_top1=int(meta['risk'][v[:,0,0]].sum()))
if __name__=='__main__':
 assert LOCAL and SCOPE=='publication'
 with threadpool_limits(3):
  fit()
  for d in WINDOWS[1:]:issue(d);gc.collect()
