"""Nested classification of chemically transported residuals.

The augmented nominees are shared across treatments, so reassignment here
tests additional information in scores conditional on admission supply.
Full eligible direct comparisons separately test assignment free of this
conditioning. No held labels pass into either the GP or the calibrator.
"""
from bench import *
from series_paths18 import digest,compressed
import residual_fit18 as gp,residual_verify18 as guard
import series_bridge18 as prior
import translation_nested18 as reference
from observed_train18 import prior_values
import gc,tempfile
ARMS={
 'density':[],
 'local':['vote_raw'],
 'voting':['vote_residual'],
 'gaussian':['gaussian_raw'],
 'corrected':['gaussian_residual'],
 'reassigned':['gaussian_assigned'],
 'conditioned':['conditioned_residual'],
 'permuted':['conditioned_assigned'],
 'full':['vote_residual','gaussian_residual','conditioned_residual'],
 'placebo':['vote_assigned','gaussian_assigned','conditioned_assigned']}
TESTS=[('local','density'),('voting','local'),('gaussian','local'),('corrected','gaussian'),
       ('corrected','voting'),('corrected','reassigned'),('conditioned','permuted'),('conditioned','corrected'),
       ('full','density'),('full','placebo'),('full','conditioned'),('full','local')]
SOURCES=('residual_bank18','residual_fit18','residual_verify18','residual_nested18','translation_nested18','series_bridge18',
    'observed_train18','series_trees18','series_locations18','series_paths18','features','bench')
TASKS=prior.OBJECTIVES
BASE=MODELS/'residual/heads'
def result(k):return gp.HOME/f'calibrated_{k}.npz'
def note(k):return REPORT/f'residual_nested_{k}.json'
def sample(d,z):
 y=reference.training_labels(d,z['ids'])
 batch=reference.sample_extended(d,z['ids'],y)
 return filter_sample(batch,z['present'])
def filter_sample(batch,present):
 use=present[batch['q']];out={k:u[use]for k,u in batch.items()}
 out['weight']/=out['weight'].mean()
 assert np.isfinite(out['weight']).all()
 return out
def context(d,z,history,q,j):
 ok=j<gp.HOLD
 assert np.all(z['ids'][q,j]>=0) and np.all(z['present'][q])
 pieces=[];names=[]
 for tag,data,fields in [('native',d['x'],d['names']),('history',*history)]:
  x=np.full((len(q),len(fields)),np.nan,'f')
  for i in range(0,len(q),16384):
   a=slice(i,i+16384);v=ok[a];x[a][v]=data[q[a][v],j[a][v]]
  assert np.isfinite(x[ok]).all()and np.isnan(x[~ok]).all()
  pieces.append(x);names.extend(tag+'/'+str(field)for field in fields)
 p=z['prior'][q,j]
 blocks=(('mass',np.log1p(z['support'][q,j]),['reported_active','reported_weak','historical_active','historical_weak']),
         ('history_forecast',np.column_stack([p,p.sum(1),p[:,0]-p[:,1]]),['active','weak','total','direction']),
         ('reliability',z['context'][q].reshape(len(q),-1),[m+'/'+f for m in gp.MODELS0 for f in gp.SUPPORT]))
 for block,x,tags in blocks:
  assert np.isfinite(x).all()
  pieces.append(x);names.extend(block+'/'+name for name in tags)
 return np.column_stack(pieces),names,p,z['transport'][q,j]
def design(parts,arm):
 core,fields,p,z=parts
 values=[core];names=list(fields)
 for label in ARMS[arm]:
  method,kind=label.split('_')
  signal=z[:,gp.MODELS0.index(method)]
  expected=signal[:,:2]
  raw=signal[:,2:4]
  if kind=='raw':
   y=raw
   # Do not supply transported prior values to the direct learner.
   fields0=np.column_stack((y,y.sum(1),y[:,0]-y[:,1]))
   tags=('active','weak','total','direction')
  else:
   residual=raw-expected if kind=='residual'else signal[:,4:6]
   y=p+residual
   fields0=np.column_stack((y,y.sum(1),y[:,0]-y[:,1],residual,residual.sum(1),
       residual[:,0]-residual[:,1],residual/np.sqrt(p.clip(0.,1.)+.004)))
   tags=('active','weak','total','direction','missing_active','missing_weak','missing_total','change_direction','scaled_active','scaled_weak')
  assert np.isfinite(fields0).all()
  names.extend(method+'/'+tag for tag in tags);values.append(fields0)
 x=np.column_stack(values)if len(values)>1 else core
 assert len(names)==x.shape[1]==len(set(names))
 return x,names
def train(left,right,subset,seed,folder,signature,shape,ii,jj,quick=False):
 start=time.time();fitted={};records=[]
 for arm in ARMS:
  x,cols=design(left,arm);v,check=design(right,arm)
  assert cols==check
  scores=np.zeros((*shape,len(TASKS)),'f')
  for i,task in enumerate(TASKS):
   tree,paths=prior.fit_one(arm,task,x,cols,subset,seed,folder,signature,quick)
   y=tree.predict(v,raw_score=True,num_threads=THREADS)
   assert np.isfinite(y).all()
   for pos in (np.array([0,6,1,len(v)-1,1]),np.array([4])):
    np.testing.assert_array_equal(y[pos],tree.predict(v[pos],raw_score=True,num_threads=THREADS))
   scores[ii,jj,i]=y;records.extend(paths)
   del tree
  del x,v;gc.collect()
  fitted[arm]=scores
  log('regression arm',arm,shape,round(time.time()-start,2))
 return fitted,records
def header(k,z,d,batch,history,packet):
 q,j=batch['q'],batch['j'];test=d['te']
 assert np.all(z['present'][q])and np.all(z['ids'][q,j]>=0)
 assert not np.intersect1d(d['groups'][q],d['groups'][test]).size
 return dict(outer=k,methods=ARMS,heads=list(TASKS),code={name:sha(HERE/(name+'.py'))for name in SOURCES},
    seed=912381+431*k,bank=sha(BANK/'bank_later.npz'),sources=d['sources'],history=history,inputs=packet,
    evidence=sha(gp.TRACE),ids=digest(z['ids']),labels=digest(batch['target']),weights=digest(batch['weight']),
    examples=len(q),eligible=len(np.unique(q)),covered=int(z['present'][test].sum()),training=digest(np.column_stack((q,j))),
    external_examples=int(np.sum(j>=gp.HOLD)),train_groups=digest(np.unique(d['groups'][q])),
    held_groups=digest(np.unique(d['groups'][test])),held_labels=0,lightgbm=str(prior.lgb.__version__))
def run(k):
 assert ON_CX3 and 0<=k<4
 start=time.time();z0,e,cert=gp.retrieve();z,rec,pin=guard.replay(k,z0,e,cert,load=True)
 d=prior.load_native(k);test=d['te']
 np.testing.assert_array_equal(d['ids'],z['ids'][:,:gp.HOLD])
 forecasts,proof=prior_values(k,d)
 history=prior.construct(d['x'],d['ids'],d['names'],forecasts)
 subset=sample(d,z);q,j=subset['q'],subset['j']
 cfg=header(k,z,d,subset,proof,pin);key=gp.stamp(cfg)
 ii,jj=np.where((z['ids'][test]>=0)&z['present'][test,None])
 left=context(d,z,history,q,j);right=context(d,z,history,test[ii],jj)
 mask=z['present'][test];ids=z['ids'][test]
 del d,z0,e,history,forecasts,z;gc.collect()
 log('sealed regression calibration',key,len(q),len(test))
 output,files=train(left,right,subset,cfg['seed'],BASE/str(k),key,ids.shape,ii,jj)
 f=compressed(result(k),query=test,ids=ids,molecular_mask=mask,heads=np.array(TASKS),**output)
 done(note(k).stem,[f,*files],configuration=cfg,signature=key,seconds=time.time()-start)
 log('completed regression calibration',k,sha(f))
def fixture():
 rng=np.random.default_rng(2145);n=128;cut=92
 addr=read(gp.SLATES,'eligible','packed','reverse')
 idx=np.flatnonzero(addr['eligible'])
 ids=np.stack([rng.choice(idx,168,replace=False)for _ in range(n)])
 ids[-10:,128:]=-1
 y=np.zeros(ids.shape,'i1');y[:cut,0]=1;y[:cut,3]=-1
 fields=['order','anchor','mol_log','adjust_log','record','prior']
 d=dict(ids=ids[:,:72],x=rng.normal(size=(n,72,len(fields))).astype('f2'),names=fields,tr=np.arange(cut),te=np.arange(cut,n),
    groups=np.arange(n),y=y[:,:72])
 z=dict(ids=ids,present=np.arange(n)%9!=0,prior=rng.random((n,168,2),dtype='f'),support=rng.random((n,168,4),dtype='f'),
    context=rng.normal(size=(n,3,7)).astype('f'),transport=rng.normal(size=(n,168,3,6)).astype('f'))
 history=(d['x'],d['names'])
 subset=filter_sample(reference.sample_extended(d,ids,y),z['present'])
 q,j=subset['q'],subset['j'];te=d['te']
 ii,jj=np.where((ids[te]>=0)&z['present'][te,None])
 left=context(d,z,history,q,j);right=context(d,z,history,te[ii],jj)
 with tempfile.TemporaryDirectory(dir=B)as w:
  output,files=train(left,right,subset,12495,Path(w),'test',ids[te].shape,ii,jj,True)
  assert len(files)==80 and len(output)==10 and all(p.is_file()for p in files)
 for val in output.values():assert np.isfinite(val).all()and not val[~z['present'][te]].any()
 print('completed',len(output)*len(TASKS))
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:run(SLOT-1)

