"""Two-year first-record forecasting over dated, strictly earlier snapshots.

Assay acquisition is a sampling outcome. Its absence never indicates weak
binding. Receiver identity, old catalogue membership and test data do not
participate in fitting, calibration or the selection of nominees.
"""
from paths18 import *
import argparse,gc,platform,scipy
from scipy.special import expit,logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.linear_model import LogisticRegression
import sklearn
PRIVATE=R if LOCAL else R/'workstation'
AX='aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec'
PROFILES=('2010_01','2012_01','2014_01','2015_12','2017_12','2019_11','2021_04','2023_05')
DEST=('2015_12','2017_12','2019_11','2021_04','2023_05')
TASKS=('event','active')
ARMS=('density','relations','biology','closed','linked','change','recent')
HOLD=2
SEED=302369
def year(v):return int(v[:4])
def sources(v):
 return [x for x in PROFILES if year(x)+HOLD<=year(v)]
def fetch(v,pins):
 tag='time_feature_'+v
 j=PRIVATE/'publication/journal'/(tag+'.json')
 assert sha(j)==pins[v],v
 m=load(j);assert m['axis']==AX
 assert m['dated']=='f0ad0af282782d498f7550987a02775a29c15eeefdcf6179d69f2aa4ba21258f'
 assert m['guard']=='ec48cd4cbf1d932da19f19e0046569bcc735a2e2f6b2bede673c7e88f75475a9'
 [(rel,h)]=m['files'].items();p=PRIVATE/rel.replace(chr(92),'/')
 assert sha(p)==h
 z=read(p)
 assert str(z['axis'])==AX and str(z['version'])==v and len(z['x'])==20429
 assert z['risk'].dtype==np.bool_ and not(z['active']&~z['event']).any()
 assert not(z['event']&~z['risk']).any()and not(z['non_imputed']&~z['event']).any()
 if v=='2023_05':
  assert not z['event'].any() and z['risk'].sum()==18836
 return z
def relative(x,mask):
 # Features are relative to other then-unobserved, profiled receptors.
 # Normalize for changing snapshot completeness and secular database growth.
 z=np.zeros_like(x,'f')
 for j in range(0,x.shape[1],24):
  s=slice(j,j+24)
  z[mask,s]=2.*(rankdata(x[mask,s],axis=0)-.5)/mask.sum()-1.
 return z
def forms(data):
 prev=None
 for v,z in sorted(data.items()):
  y=year(v)
  x=z['x'];m=z['covered']&z['risk']
  z['rel']=relative(x,m)
  if prev is None:
   z['shift']=np.zeros_like(x)
  else:
   p=data[prev];assert np.array_equal(z['features'],p['features'])
   live=m&p['covered']&p['risk']
   z['shift']=np.where(live[:,None],(z['rel']-p['rel'])*(2./(y-year(prev))),0.).astype('f')
  prev=v
def mask_for(arm,f):
 select=lambda prefixes:np.array([str(k).startswith(prefixes)for k in f])
 if arm=='density':return select('count_')
 if arm=='relations':return select('rel_')
 if arm=='biology':return select(('site_','rel_','structure_'))
 if arm=='closed':return ~select('link_')
 if arm in ('linked','change','recent'):return np.ones(len(f),bool)
 raise KeyError(arm)
def features(z,arm):
 m=mask_for(arm,z['features']);base=z['x'][:,m];rel=z['rel'][:,m]
 seen=z['covered'].astype('f')[:,None]
 stats=np.column_stack([rel,seen])
 if arm in ('recent','change'):stats=np.column_stack([stats,z['shift'][:,m]])
 trees=np.column_stack([base,stats])
 return stats,trees
def train(data,current,task,arm,target,thin=False):
 import lightgbm as lgb
 past=sources(current)
 if arm=='recent':past=past[-3:]
 assert max(year(s)for s in past)+2<=year(current)and past
 candidates=[data[x]for x in past]
 # Historical positives are limited to their first observed two-year
 # target window. Overlapping attribution windows share positive mass.
 times=np.sum([z[task]for z in candidates],0).clip(1)
 batch=[]
 for v,z in zip(past,candidates):
  a,b=features(z,arm);risk=z['risk'];y=z[task]
  w=np.where(y,1./times,1.)*2**(-(year(current)-year(v)-2)/(3.5 if arm=='recent'else 9.))
  batch.append((a[risk],b[risk],y[risk],w[risk]))
 a,b,y,w=[np.concatenate(m)for m in zip(*batch)]
 del batch
 assert y.any()and not y.all()
 w=w/w.mean()
 av,bv=features(target,arm);seed=SEED+year(current)
 # No validation selection. A fixed-offset shrinkage logistic model and
 # two structurally different tree estimators provide three hypotheses.
 reg=LogisticRegression(C=.12,solver='lbfgs',max_iter=300,tol=1.e-6,random_state=seed)
 reg.fit(a,y.astype('i1'),sample_weight=w)
 wa=reg.coef_.ravel().copy();z0=reg.intercept_.item()
 logits=av@wa+z0
 np.testing.assert_allclose(logits,reg.decision_function(av),atol=3.e-7)
 store={'linear':logits.astype('f')}
 sources_meta=dict(train=past,rows=len(y),events=int(y.sum()),weight_positive=float(w[y].sum()),seed=seed,task=task,arm=arm,offset=z0,
   features=[str(s)for s in target['features'][mask_for(arm,target['features'])]],shift=arm in ('recent','change'),
   linear=len(wa),tree=b.shape[1])
 model_strings={}
 for name,leaves,rounds,rate in [('shallow',7,125,.050),('complex',21,160,.035)]:
  param=dict(objective='binary',metric='None',boosting='gbdt',learning_rate=rate,num_leaves=leaves,
    min_data_in_leaf=48 if leaves==7 else 33,min_sum_hessian_in_leaf=.06,lambda_l2=2.6 if leaves==7 else 4.,
    seed=seed,feature_fraction=.78 if leaves==7 else .54,bagging_fraction=.80,bagging_freq=1,
    force_col_wise=True,deterministic=True,verbosity=-1,num_threads=TH,max_bin=63)
  if thin:rounds=6
  model=lgb.train(param,lgb.Dataset(b,label=y.astype('i1'),weight=w,free_raw_data=True),num_boost_round=rounds)
  score=model.predict(bv,raw_score=True,num_threads=TH)
  model_strings[name]=model.model_to_string()
  fresh=lgb.Booster(model_str=model_strings[name])
  np.testing.assert_allclose(fresh.predict(bv,raw_score=True,num_threads=TH),score,rtol=1.e-8,atol=1.e-8)
  store[name]=score.astype('f')
  del fresh,model
 store['combined']=(store['linear']+store['shallow']+store['complex'])/3.
 return sources_meta,store,model_strings,wa
def assess(stage,task,method,score,risk,truth,nonimputed,covered):
 assert not np.shares_memory(truth,score)
 t=truth[risk];s=score[risk];den=t.sum()
 if not den:return None
 chosen=np.where(risk)[0]
 order=chosen[np.argsort(-s,kind='stable')]
 info=dict(stage=stage,task=task,method=method,n=len(t),events=int(den),new_measured_without_date_recovery=int((nonimputed&risk).sum()),
   positives_seen=int((truth&covered).sum()),roc=float(roc_auc_score(t,s)),ap=float(average_precision_score(t,s)),
   median=float(np.median(np.flatnonzero(truth[order])+1)))
 for k in (10,50,184,500,1000):
  if k>len(order):continue
  actual=truth[order[:k]]
  info['hits'+str(k)]=int(actual.sum())
  edge=s[np.argsort(-s,kind='stable')[k-1]]
  ties=s==edge;n0=int((s>edge).sum())
  info['expected_hits'+str(k)]=float(t[s>edge].sum()+t[ties].mean()*(k-n0))
 return info
def forecast(stage,task,pins,test=False):
 import lightgbm
 from threadpoolctl import threadpool_limits
 name='time_estimate_'+stage+'_'+task
 if not test and (J/(name+'.json')).is_file():verified(name);return
 past=sources(stage)
 data={k:fetch(k,pins)for k in PROFILES if k in past or k==stage}
 forms(data);new=data[stage];t=time.time()
 a,b={},{};files=[];details={}
 for arm in ARMS:
  with threadpool_limits(limits=1,user_api='blas'):
   meta,outs,trees,coeff=train(data,stage,task,arm,new,test)
  details[arm]=meta
  a.update({arm+'_'+k:z for k,z in outs.items()});b[arm]=coeff
  if not test:
   for key,v in trees.items():
    p=M/'timeline'/stage/task/(arm+'_'+key+'.txt');text(p,v);files.append(p)
  stamp(stage,task,arm,meta['events'],round(time.time()-t,1));gc.collect()
 # Baselines not using any study targets or future cohort identities.
 for label in ('count_reference','count_recent','count_annotation','structure_PDB','link_ChEMBL'):
  [ix]=np.where(new['features']==label)[0];a[label]=new['x'][:,ix]
 for arm in ['closed','linked']:
  score=a[arm+'_combined']
  h=np.random.default_rng(SEED)
  # Shuffle within coarse annotation count and coverage strata.
  old=a['count_reference']
  cut=10*new['covered'].astype('i4')+np.digitize(old,[1.,2.,3.,4.,5.])
  ix=np.arange(len(old))
  for k in np.unique(cut):
   which=np.flatnonzero((cut==k)&new['risk']);ix[which]=h.permutation(which)
  a[arm+'_shuffle']=score[ix]
 p=O/'timeline'/('forecast_'+stage+'_'+task+'.npz')
 assert np.isfinite(np.stack(list(a.values()))).all()
 if not test:
  save(p,risk=new['risk'],profile=new['covered'],source=AX,**a);files.append(p)
  u=M/'timeline'/stage/task/'weights.npz';save(u,**b);files.append(u)
  f=M/'timeline'/stage/task/'fit.json';write(f,details);files.append(f)
 rows=[]
 if stage!='2023_05':
  # Open only the current snapshot's historical measurement labels after
  # every forecast has been made. No outcome columns enter features().
  for method,sc in a.items():
   row=assess(stage,task,method,sc,new['risk'],new[task],new['non_imputed'],new['covered'])
   if row:rows.append(row)
  assert len(rows)==len(a)
  if not test:
   r=F/'timeline'/(stage+'_'+task+'.tsv');table(r,rows);files.append(r)
  for v in rows:
   if v['method']in ('closed_combined','linked_combined','count_reference','change_combined'):stamp(v['method'],round(v['ap'],4),v['hits184'])
 if not test:
  done(name,files,inputs={k:pins[k]for k in data},code=sha(Path(__file__)),axis=AX,trained=past,task=task,
   lightgbm=lightgbm.__version__,numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,seconds=time.time()-t)
if __name__=='__main__':
 assert SCOPE=='publication'
 opt=argparse.ArgumentParser();opt.add_argument('--probe',action='store_true');opt.add_argument('--stage',choices=DEST)
 opt.add_argument('--task',choices=TASKS);o=opt.parse_args()
 stage=o.stage or DEST[(SLOT-1)//2];task=o.task or TASKS[(SLOT-1)%2]
 pins=load(Path(__file__).with_name('time_inputs18.json'))
 forecast(stage,task,pins,o.probe)
