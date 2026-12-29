"""Cross-fitted 2024 history. Save all models and lock orders without loading later responses."""
from roster18 import *
import decision18 as policy
from threadpoolctl import threadpool_limits
import gc
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb

def decode(k,take):
 clean=policy.inputs(k)
 a=read(ROOT/'neighbour.npz',clean+'_id',clean+'_feature')
 return a[clean+'_id'][take],a[clean+'_feature'][take].astype('f')/2048.
def signed(q,t,y,ids):
 # Sparse join on query and candidate identity. Values 1, -1 and 0.
 target=q.astype('i8')*CATALOGUE+t
 assert len(target)==len(np.unique(target))
 order=np.argsort(target)
 keys=np.arange(len(ids),dtype='i8')[:,None]*CATALOGUE+ids
 idx=order[np.searchsorted(target[order],keys).clip(max=len(q)-1)]
 return np.where(keys==target[idx],y[idx]*2-1,0)
def paths(mode,head,seed):return ROOT/'models'/f'{mode}_{head}_{seed}.txt'
def replay(mode):
 return {k:[lgb.Booster(model_file=str(paths(mode,k,i)))for i in policy.SEEDS]for k in policy.HEADS}
def train(mode,common,known):
 name='fit_'+mode
 if mark(name).exists():expect(name);return
 n=len(common['train_group']);v=common['slate'][:n]
 t,x=decode(mode,slice(0,n))
 z,names=policy.features(mode,known,v,t,x)
 y=signed(common['fit_row'],common['fit_t'],common['fit_y'],t)
 active=y==1;label=y!=0
 assert x.shape==(n,18,11)and not (common['fold'][:n]<0).any()
 freq=active.sum(1)
 assert n==22294
 g=np.unique(common['train_group'],return_inverse=True)[1].ravel()
 wt=1/np.maximum(1,np.bincount(g)[g]/120.)**.35
 files=[];notes={};p0=time.time()
 for head in policy.HEADS:
  mask=label if head=='response'else np.ones_like(active)
  data=z[mask]
  target=(label if head=='record' else active)[mask]
  weight=wt/np.maximum(freq,1)**(.45 if head=='retrieval'else .15)
  w=np.broadcast_to(weight[:,None],mask.shape)[mask];w/=w.mean()
  sz=len(data)
  notes[head]=dict(n=sz,yes=int(target.sum()))
  params=dict(objective='binary',num_threads=3,learning_rate=.055,verbosity=-1,
       num_leaves=12 if head=='response'else 22,min_data_in_leaf=95 if head=='response'else 165,max_bin=127,
       max_depth=6,feature_fraction=.82,bagging_fraction=.80,bagging_freq=2,deterministic=True,force_col_wise=True,
       lambda_l2=12.,lambda_l1=.3,metric='binary_logloss',data_random_seed=1771)
  ref=lgb.Dataset(data,label=target.astype('i1'),weight=w,feature_name=list(names))
  for seed in policy.SEEDS:
   m=lgb.train(dict(params,seed=seed),ref,num_boost_round=85 if head=='response'else 136)
   f=paths(mode,head,seed);q=tmp(f);m.save_model(str(q))
   dest=lgb.Booster(model_file=str(q))
   assert dest.num_trees()==m.num_trees()
   np.testing.assert_allclose(m.predict(data[:109],num_threads=2),dest.predict(data[:109],num_threads=2),rtol=0.,atol=1.e-12)
   q.replace(f);files.append(f);del m,dest
  del data,ref;gc.collect()
  stamp(mode,head,len(files),sz,round(time.time()-p0,1))
 seal(name,files,features=names,history=sha(mark('history')),inputs=sha(mark('screen')),heads=notes,
     version=lgb.__version__,source=sha(Path(__file__)),model=sha(Path(policy.__file__)),protocol=sha(HERE/'RULES.md'))
def forecast(common,known):
 name='predictions'
 if mark(name).exists():expect(name);return
 n=len(common['train_group']);v=common['slate'][n:]
 assert (common['fold'][n:]==-1).all()
 rows={'row':common['row'][n:],'reference':v[:,0]};events={};files=[]
 for arm in policy.MODES:
  rec=expect('fit_'+arm)
  assert rec['inputs']==sha(mark('screen')) and rec['model']==sha(Path(policy.__file__))
  assert rec['protocol']==sha(HERE/'RULES.md')
  events[arm]=sha(mark('fit_'+arm))
  bank=replay(arm)
  t,x=decode(arm,slice(n,None))
  chunks=[]
  for j in range(0,len(t),3000):
   s=slice(j,j+3000)
   chunks.append(policy.predict(t[s],x[s],v[s],known,arm,bank))
  out,ev=[{k:np.concatenate([c[i][k]for c in chunks])for k in chunks[0][i]}for i in range(2)]
  sub=[1000,len(x)-1,4,20,4,6007,999]
  one,prob=policy.predict(t[sub],x[sub],v[sub],known,arm,bank)
  for k,b in out.items():
   assert np.array_equal(b[sub],one[k])and (np.diff(np.sort(b,1),axis=1)>0).all()
   rows[arm+'__'+k]=b
  # Recover the scores from the models when needed. Store one check per output.
  for k,z in ev.items():np.testing.assert_array_equal(z[sub],prob[k])
  assert np.array_equal(np.sort(out['rank'],1),np.sort(v[:,0],1))
  assert np.max((~(out['single'][:,:,None]==v[:,None,0,:]).any(2)).sum(1))<=1
  del bank,chunks;gc.collect()
  stamp('issued',arm,len(out),len(t))
 f=ROOT/'orders.npz';compressed(f,**rows)
 seal(name,[f],inputs=events,model=sha(Path(policy.__file__)),source=sha(Path(__file__)),later=int(len(v)))
if __name__=='__main__':
 assert LOCAL and SCOPE=='publication'
 expect('history')
 assert expect('screen')['scale']==2048.
 common=read(ROOT/'queries.npz','slate','fit_row','fit_t','fit_y','row','fold','train_group')
 known=read(ROOT/'update.npz','known')['known']
 with threadpool_limits(3):
  for arm in policy.MODES:train(arm,common,known)
  forecast(common,known)
