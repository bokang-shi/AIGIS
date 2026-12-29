"""Grouped retrieval and response learning for the archived public-development route."""
from bank18 import *
from scipy.stats import rankdata
import gc
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
MODES=('nearest','projection','reassign','prior','integrated','broken')
HEADS=('measure','sign','ordered')
FOLDS=range(4)
SEEDS=(50657,87251,90283)
def labels(z):
 assert sha(ARR)==DEV
 raw=read(ARR,'q','groups','bank','fold','pos','neg','rank_original')
 assert np.array_equal(raw['q'][OFFSET:],np.arange(OFFSET,OFFSET+COUNT))
 for k in ('groups','fold'):assert np.array_equal(raw[k][OFFSET:],z[k])
 truth=np.zeros(COUNT*TT,'i1')
 for s,y in [('pos',1),('neg',-1)]:
  m=raw[s];j=m[m>=OFFSET*TT]-OFFSET*TT
  assert not np.any(truth[j]);truth[j]=y
 y=truth.reshape(COUNT,TT)
 assert (y==1).sum()==5125 and (y==-1).sum()==1073
 return y,raw['rank_original'][OFFSET:]
def targets(x,ids):return np.take_along_axis(x,ids.astype(int),1)
def design(z,x,a,mode):
 assert mode in MODES and x.shape==(len(z['native'])*WIDTH,6,18)
 out={}
 def put(key,v,context=False):
  assert key not in out
  col=np.asarray(v,dtype='f').reshape(-1,WIDTH)
  out[key]=col.ravel()
  if context:
   mx=col.max(1,keepdims=True);second=np.partition(col,-2,axis=1)[:,-2:-1]
   out[key+'__gap']=(col-np.where(col==mx,second,mx)).ravel()
   out[key+'__center']=(col-col.mean(1,keepdims=True)).ravel()
   out[key+'__rank']=rankdata(-col,axis=1,method='average').astype('f').ravel()
 for k in range(7):
  prefix='role_'+str(k)+'_'
  r=a['scores'][:,k,:]
  put(prefix+'nearest',r[:,0],True)
  put(prefix+'count',a['count'][:,k])
  put(prefix+'fifth',r[:,4])
  put(prefix+'spacing',r[:,0]-r[:,1])
 for i,f in enumerate(['nonspecific','active','weak']):
  for j,v in enumerate(('size','nearest','tilted','mass','vote','ambiguous')):
   if j in (4,5) and i:continue
   put(f+'_'+v,x[:,i,j],j in (1,2,4))
 put('measured_gap',x[:,1,1]-x[:,2,1],True)
 put('measured_tilt',x[:,1,2]-x[:,2,2],True)
 if mode not in ('nearest','prior'):
  start=3 if mode in ('broken','reassign')else 0
  for i,f in enumerate(('mix','strong','weak_bank')):
   for j in range(6,18):
    if j==16 and i:continue
    put(f+'_projection_'+str(j),x[:,start+i,j],j in (6,9,12,13,16))
  for j in (6,9,12,13):
   put('separation_'+str(j),x[:,start+1,j]-x[:,start+2,j],True)
 if mode in ('prior','integrated','broken'):
  put('base',z['activation'],True);put('prior',z['ranking'],True)
  put('boost',z['boost'])
  put('post',z['ranking']+z['boost'],True)
  put('tension',z['ranking']+z['boost']-z['activation'])
 X=np.column_stack(list(out.values())).astype('f',copy=False)
 assert X.shape[0]==len(x)and np.isfinite(X).all()
 return X,np.array(list(out))
def frame(m):
 for k in ('geometry','polarity','bank'):bind(k)
 z=bank();x=read(ROOT/'geometry.npz','x')['x']
 a=read(ROOT/'neighbours.npz','scores','count')
 mat,names=design(z,x,a,m)
 return z,mat,names
def estimate(matrix,ordinals,train,test,seed,head,probe):
 queried=train
 if head=='sign':queried=train&(ordinals!=0)
 y=(ordinals!=0 if head=='measure'else ordinals==1)[queried]
 weights=None
 if head=='ordered':
  # Expected single-position precision per query. The labels here are
  # observed active reports. A zero is never an assay negative.
  cnt=np.sum(ordinals==1,axis=1,keepdims=True)
  weights=np.broadcast_to(1./np.maximum(cnt,1),ordinals.shape)[queried]
  weights/=weights.mean()
 v=seed+HEADS.index(head)*517
 rounds=(100 if head=='sign' else 145)
 opts=dict(seed=v,objective='binary',metric='None',verbosity=-1,num_threads=2,learning_rate=.049,
  num_leaves=7 if head=='sign'else 13,min_data_in_leaf=32 if head=='sign'else 90,min_sum_hessian_in_leaf=.05,
  max_bin=96,lambda_l2=2.9,feature_fraction=.72,bagging_fraction=.88,bagging_freq=1,force_col_wise=True,deterministic=True)
 X=matrix[queried.ravel()]
 ds=lgb.Dataset(X,y.astype('i1'),weight=weights,free_raw_data=True)
 tree=lgb.train(opts,ds,num_boost_round=5 if probe else rounds)
 del ds,X
 new=matrix[test.ravel()]
 logits=tree.predict(new,raw_score=True,num_threads=2)
 code=tree.model_to_string()
 copy=lgb.Booster(model_str=code)
 np.testing.assert_array_equal(logits,copy.predict(new,raw_score=True,num_threads=2))
 assert np.isfinite(logits).all()
 return logits.reshape(-1,WIDTH).astype('f'),code,dict(opts=opts,trained=len(y),reports=int(y.sum()),trees=tree.num_trees())
def fit(m,folds,probe=False):
 t=time.time();z,X,features=frame(m)
 active,z0=labels(z)
 y=targets(active,z['native'])
 assert y.shape==z['native'].shape and int((y==1).sum())==4580
 in_fold=z['fold'];clean=z['clean']
 for f in folds:
  name='estimate_'+m+'_'+str(f)
  if not probe and stampfile(name).exists():bind(name);continue
  test=in_fold==f;fit=clean&~test
  for col in ['groups','cluster']:
   assert not np.intersect1d(z[col][fit],z[col][test]).size
  testmask=np.broadcast_to(test[:,None],y.shape)
  tr=np.broadcast_to(fit[:,None],y.shape)
  members={};record={}
  for head in HEADS:
   for seed in (SEEDS[:1]if probe else SEEDS):
    key=head+'_'+str(seed)
    pred,tree,config=estimate(X,y,tr,testmask,seed,head,probe)
    record[key]=config;members[key]=pred;members['model_'+key]=np.array(tree.encode('utf8'))
  if not probe:
   p=ROOT/'models'/(name+'.npz')
   compressed(p,training=np.where(fit)[0],test=np.where(test)[0],features=features,**members)
   archive(name,[p],model=m,fold=f,code=sha(Path(__file__)),lgb=lgb.__version__,numpy=np.__version__,
           label_packet=sha(ARR),registration=sha(HIST),geometry=sha(stampfile('geometry')),hyperparameters=record)
  stamp(m,'fold',f,'train',int(fit.sum()),'test',int(test.sum()),'columns',len(features),'time',round(time.time()-t,1))
  gc.collect()
  if probe:break
if __name__=='__main__':
 assert LOCAL and SCOPE=='publication'
 for m in MODES:
  if '--probe'in sys.argv and m not in ('integrated','nearest'):continue
  fit(m,FOLDS,'--probe'in sys.argv)
