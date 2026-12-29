"""A two-event, receptor-local estimator for retrospective development.

The recording event compares historically reported identities with sampled
backgrounds. The sign event only uses measured, non-contradictory identities.
A separate direct active-report likelihood compares recorded actives with an
identical mixture of background identities and actual measured weak records.
No alternative is assigned a measured sign. All six heads see the same columns.
"""
from bench import *
import lightgbm as lgb
from threadpoolctl import threadpool_limits
import zipfile
VIEWS=5;BITS=2048;WIDTH=128;SEED=4082693
TASKS=('random','near','series','direct','sign','series_sign')
FEATURES=tuple(x+'_'+k for x in TASKS for k in ('tree','linear'))
def full(x):
 assert x.shape[1:]==(VIEWS,BITS//8)and x.dtype==np.uint8
 return np.unpackbits(x.reshape(len(x),-1),axis=1)
def select(case,all_freq):
 # Select columns using the exposure roster only. No negative or active
 # sampling and no query-level data can affect this selection.
 values=case.mean(axis=0);frequency=all_freq
 n=len(case)
 contrast=(values-frequency)**2/np.maximum(.002,frequency*(1-frequency)+2./n)
 variance=values*(1.-values)
 result=[]
 for view in range(VIEWS):
  sl=slice(view*BITS,(view+1)*BITS)
  order=np.argsort(-contrast[sl],kind='stable')
  mask=np.zeros(BITS,bool);mask[order[:WIDTH//2]]=True
  second=np.argsort(-np.where(mask,-1.,variance[sl]),kind='stable')
  mask[second[:WIDTH//2]]=True
  assert mask.sum()==WIDTH
  result.extend(view*BITS+np.flatnonzero(mask))
 return np.array(result,'i4')
def normalize(weights):
 return weights/weights.sum()
def arm_specs(sign,control,weight):
 n=len(sign);case=np.arange(n);random=case[-1]+1+np.arange(control);near=random+control
 each=np.ones(n+2*control,'f8')
 high=case[sign==1];low=case[sign==0]
 assert not np.intersect1d(high,low).size
 paper=np.ones_like(each);paper[case]=weight
 # All report heads use the exact same exposure list and background count.
 # series changes only their training weights. Selectivity never includes
 # a background molecule or conflicting measurement.
 direct=np.concatenate((random,low))
 mixture=np.ones_like(each)
 if len(low)and control:
  mixture[low]=.5/len(low);mixture[random]=.5/control
 return ((case,random,each),(case,near,each),(case,random,paper),(high,direct,mixture),
         (high,low,each),(high,low,paper))
def fit_head(data,p,n,w,prior,seed):
 if len(p)==0 or len(n)==0:return np.zeros(data.shape[1]+1,'f'),None
 m=len(p)+len(n)
 rp=normalize(w[p]);rn=normalize(w[n])
 # Shrink unstable per-bit counts toward the same historical marginal.
 # The linear fallback is an average normalized log likelihood contrast,
 # never an exact or calibrated probability.
 ep=1./np.sum(rp*rp);en=1./np.sum(rn*rn)
 soft=.012+.976*prior
 wp=(rp@data[p]*ep+5.*soft)/(ep+5.)
 wn=(rn@data[n]*en+5.*soft)/(en+5.)
 val=np.log(wp*(1.-wn)/(wn*(1.-wp)))
 bias=np.log((1.-wp)/(1.-wn))
 scale=np.sqrt(np.sum((wp+wn)*(2.-wp-wn)*.25*val*val)+20.)
 coefficients=np.r_[val,bias.sum()]/scale
 assert np.isfinite(coefficients).all()
 if min(len(p),len(n))<7 or m<28:return coefficients.astype('f'),None
 order=np.concatenate((p,n))
 x=np.ascontiguousarray(data[order],dtype='f')
 y=np.r_[np.ones(len(p),'i1'),np.zeros(len(n),'i1')]
 weights=(.5*m)*np.concatenate((rp,rn))
 assert abs(float(weights@y)-.5*m)<1.e-6
 config=dict(objective='binary',verbosity=-1,metric='None',learning_rate=.085,
    max_bin=3,max_depth=6,num_leaves=15,min_data_in_leaf=max(4,int(np.sqrt(m)*.33)),
    min_sum_hessian_in_leaf=.35,feature_fraction=.58,bagging_fraction=.9,bagging_freq=3,
    lambda_l2=1.25,lambda_l1=.15,boost_from_average=False,
    seed=int(seed),deterministic=True,force_col_wise=True,num_threads=THREADS)
 dataset=lgb.Dataset(x,label=y,weight=weights)
 model=lgb.train(config,dataset,num_boost_round=88)
 return coefficients.astype('f'),model
def fit(case,background,matched,sign,paper,prior,tag):
 assert BITS*VIEWS==len(prior)==case.shape[1]
 assert len(case)==len(sign)==len(paper)>0 and len(background)==len(matched)
 assert np.all(np.isin(sign,[-1,0,1]))and np.all(paper>0)
 columns=select(case,prior)
 def condensed(packed):return ((packed.reshape(len(packed),VIEWS*BITS//8)[:,columns//8]>>(7-columns%8))&1).astype('u1')
 x=np.ascontiguousarray(np.concatenate((case[:,columns],condensed(background),condensed(matched))),dtype='f8')
 models=[];parameters=[]
 for v,(p,n,w)in enumerate(arm_specs(sign,len(background),paper)):
  # Paired arms share the RNG stream. Only the distinct sampling or weights
  # differ. The sign heads never receive sampled alternatives.
  if v>=4:
   assert np.all(sign[p]==1)and np.all(sign[n]==0)
  coef,model=fit_head(x,p,n,w,prior[columns],SEED+tag)
  models.append(model);parameters.append(coef)
 return columns,np.stack(parameters),models
def predict(raw,heads):
 columns,coef,models=heads
 x=np.ascontiguousarray(raw[:,columns],dtype='f')
 z=np.empty((len(raw),len(TASKS),2),'f')
 # Double precision accumulation keeps the linear stage stable across batches.
 val=(x.astype('d')@coef[:,:-1].astype('d').T)+coef[:,-1].astype('d')
 z[:,:,1]=val
 for i,model in enumerate(models):
  z[:,i,0]=val[:,i]*.45 if model is None else model.predict(x,raw_score=True,num_threads=THREADS)
 assert np.isfinite(z).all()
 return z.reshape(len(raw),len(FEATURES))
def save(heads):
 cols,weights,models=heads
 out=io.BytesIO()
 with zipfile.ZipFile(out,mode='w',compression=zipfile.ZIP_DEFLATED,compresslevel=5)as z:
  def store(k,b):z.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
  stream=io.BytesIO();np.savez(stream,columns=cols,coefficients=weights,roles=TASKS)
  store('parameters.npz',stream.getvalue())
  for k,model in zip(TASKS,models):
   if model is not None:store(k+'.txt',model.model_to_string().encode())
 return out.getvalue()
def restore(s):
 with zipfile.ZipFile(io.BytesIO(s))as z:
  with np.load(io.BytesIO(z.read('parameters.npz')),allow_pickle=False)as r:
   assert tuple(r['roles'])==TASKS
   cols=r['columns'];coef=r['coefficients']
  trees=[lgb.Booster(model_str=z.read(name+'.txt').decode())if name+'.txt'in z.namelist()else None for name in TASKS]
 return cols,coef,trees
def validate(heads,queries,scores,saved):
 indices=np.arange(min(13,len(queries)))[::-1]
 if len(queries)>=18:indices=np.r_[indices,indices[0],len(queries)-1,len(queries)//2]
 packed=restore(saved)
 np.testing.assert_array_equal(heads[0],packed[0]);np.testing.assert_array_equal(heads[1],packed[1])
 for rows in (indices,indices[:1]):
  output=predict(queries[rows],packed)
  np.testing.assert_allclose(output,scores[rows],atol=5.e-7,rtol=1.e-6)
 return float(np.max(np.abs(output-scores[indices[:1]])))
def test():
 rng=np.random.default_rng(SEED)
 with threadpool_limits(limits=1,user_api='blas'):
  for n,b in ((1,0),(20,44),(300,600)):
   d=np.bitwise_and.reduce(rng.integers(0,256,(4,n+2*b+54,5,256),dtype='u1'),axis=0)
   y=rng.integers(-1,2,n);importance=1./np.sqrt(rng.integers(1,40,n))
   raw=full(d);prior=raw[:n+2*b].mean(0)
   head=fit(raw[:n],d[n:n+b],d[n+b:n+2*b],y,importance,prior,170)
   z=predict(raw[-54:],head);packet=save(head)
   delta=validate(head,raw[-54:],z,packet)
   for a0,a1 in ((0,1),(0,2),(4,5)):
    if n>25:assert not np.array_equal(z[:,2*a0],z[:,2*a1])
   print(n,b,z.shape,np.std(z),len(packet),delta)
if __name__=='__main__':test()
