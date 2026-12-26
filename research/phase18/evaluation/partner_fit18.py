"""Learn retrospective co-assessment and partner support from direct donors.

We train on historical D-D edges. Unobserved partners are omitted from the
sign head and appear only as retrieval alternatives elsewhere. No measured
outcome of any test molecule or unidentified protein is used in fitting.
"""
from partner_input18 import *
import argparse,csv
sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
assert lgb.__version__=='4.6.0'
WIDTH=256
FIELDS=tuple(DIMS)+('coherence','left_relative','right_relative','reciprocal','left_peak','right_peak')
TASKS=('study','recovery','sign')

def rel(a):
 # All relation channels are evaluated from historical molecular-independent
 # annotations. The role proportions are not an estimate of binding.
 b=np.array([.25,.09,.13,.055,.035,.035,.045,.21,.15],'f')
 assert np.isclose(b.sum(),1)
 return np.einsum('a,aij->ij',b,a,dtype='f',optimize=False)

def peak(s,v):
 x=rel(v)
 # Remove the source itself and identical sequences for the reciprocal reference.
 same=s.sequence[s.d,None]==s.sequence[None,:]
 x[same]=-np.inf
 r=np.partition(x,-7,axis=0)[-7:]
 top=np.stack([r.max(0),r.mean(0)],1)
 assert np.isfinite(top).all()
 return top.astype('f')

def encoding(s,v,pairs,source,target):
 a=v[:,source,:][:,:,target]
 p=rel(a)
 lhs=pairs[s.d[source],1,None];rhs=pairs[None,target,1]
 feats=np.empty((*p.shape,len(FIELDS)),'f')
 for j,q in enumerate(a):feats[:,:,j]=q
 extra=[p,p-lhs,p-rhs,p-.5*(lhs+rhs),pairs[s.d[source],0,None],pairs[None,target,0]]
 for j,q in enumerate(extra,len(DIMS)):feats[:,:,j]=q
 assert np.isfinite(feats).all()
 return feats
def config(task):
 sign=task=='sign'
 params=dict(objective='binary',num_leaves=6 if sign else 11,max_depth=4 if sign else 6,
    learning_rate=.074 if sign else .095,min_data_in_leaf=21 if sign else 19,
    lambda_l2=4. if sign else 1.65,lambda_l1=.05,max_bin=79,
    num_threads=2,seed=827,deterministic=True,verbosity=-1,force_col_wise=True,
    feature_fraction=.81,bagging_fraction=.95,bagging_freq=2)
 return params,29 if sign else 58

def training_set(s,x,valid,task):
 if task=='sign':
  # Frequency weights have square-root tempering. Each real sign of a
  # co-assessed partner contributes its own sample and no absent pair.
  p=(s.aa>0)&valid;q=(s.aw>0)&valid
  m=np.vstack([x[p],x[q]])
  y=np.r_[np.ones(p.sum(),'i1'),np.zeros(q.sum(),'i1')]
  w=np.sqrt(np.r_[s.aa[p],s.aw[q]].astype('f'))
 else:
  code=s.mm if task=='study' else s.aa
  label=(code>0)
  # Resolve very sparse retrieval labels by a fixed, deterministic sample
  # of all unknowns with additional hard examples. The result is a score,
  # not a calibrated binding probability.
  rng=np.random.default_rng(1721)
  score=x[:,:,len(DIMS)]
  sample=(rng.random(code.shape,dtype='f')<.080)|(score>.24)|label
  select=valid&sample
  m=x[select];y=label[select].astype('i1')
  w=np.where(y==1,1.+.30*np.log1p(code[select]),.19).astype('f')
 assert np.sum(y)>20 and len(y)>np.sum(y)+20
 return m,y,w

def train(s,x,permitted):
 models={};detail={}
 for task in TASKS:
  m,y,w=training_set(s,x,permitted,task)
  params,iterations=config(task)
  ds=lgb.Dataset(m,label=y,weight=w,feature_name=list(FIELDS),free_raw_data=True)
  model=lgb.train(params,ds,num_boost_round=iterations)
  assert model.num_trees()==iterations
  models[task]=model
  detail[task]=dict(total=len(y),positive=int(y.sum()),negative=int((1-y).sum()),trees=model.num_trees(),
       columns=list(FIELDS),params=params,used=sm.stamp(permitted))
  del m,y,w,ds
 return models,detail

def scores(models,x):
 shape=x.shape[:2]
 out={}
 m=np.ascontiguousarray(x).reshape(-1,len(FIELDS))
 for k,est in models.items():
  a=est.predict(m,num_threads=2,raw_score=True)
  out[k]=a.astype('f').reshape(*shape)
  assert np.isfinite(out[k]).all()
 return out
def combine(score,x):
 # The sign and exposure channels remain interpretable controls.
 sign=score['sign'];active=score['recovery'];obs=score['study']
 pos=.58*active+.42*obs+.85*(-np.logaddexp(0.,-sign))
 reciprocal=x[:,:,len(DIMS)+3]
 return dict(**score,positive=pos,similarity=x[:,:,len(DIMS)],sequence=x[:,:,0],reciprocal=reciprocal,
     rigor=pos+2.5*reciprocal+1.1*x[:,:,len(DIMS)])

def isolate(s,keep):
 # Suppress an entire article even if the blocked recipient appeared only
 # in a discarded discordant group or on a different molecule.
 articles=np.unique(s.all_doc[~keep[s.all_target]])
 allowed=~np.isin(s.units,articles)
 obs=s.obs[allowed];a=s.active[allowed]
 assert obs[:,~keep].nnz==0
 assert not np.intersect1d(s.units[allowed],articles).size
 def cross(x,y):
  z=(x.T@y).toarray();np.fill_diagonal(z,0)
  return z
 mm=cross(obs,obs);aa=cross(a,a);aw=cross(a,obs-a)
 result=SimpleNamespace(mm=mm,aa=aa,aw=aw)
 audit=dict(articles_removed=len(articles),articles_preserved=len(np.unique(s.units[allowed])),
           edges_active=int((aa>0).sum()),edges_assayed=int((mm>0).sum()),edges_weak=int((aw>0).sum()),eligible=sm.stamp(allowed))
 return result,audit

def cv(s,x,eligible,exclusive):
 # Hide an entire set of recipient identities, including their ligand
 # relations as sources. The task is presence of an edge in training
 # articles only. Historical plates are not a measured-negative catalogue.
 seq=s.sequence[s.d];u,inv=np.unique(seq,return_inverse=True)
 fold=(np.random.default_rng(154).permutation(len(u))%4)[inv.ravel()]
 allrows=[];ledger=[]
 for j in range(4):
  keep=fold!=j;train_mask=eligible&keep[:,None]&keep[None,:]
  source,audit=isolate(s,keep)if exclusive else(s,{})
  model,history=train(source,x,train_mask)
  s0=np.flatnonzero(keep);t0=np.flatnonzero(~keep)
  a=x[s0][:,t0]
  valid=eligible[s0][:,t0]
  estimate=combine(scores(model,a),a)
  masks={'all':valid,'no_shared_domain':valid&(a[:,:,DIMS.index('pfam')]==0)}
  truth={k:v[s0][:,t0]for k,v in [('reported',s.mm),('both',s.aa),('weak',s.aw)]}
  assert not np.intersect1d(seq[s0],seq[t0]).size
  for scope,mask in masks.items():
   for name,v in estimate.items():
    order=np.argsort(-np.where(mask,v,-np.inf),axis=1,kind='stable')[:,:10]
    rank=1+np.arange(10)[None,:]
    for typ,y in truth.items():
     # Each row ranks a held pool. A molecule count is descriptive only.
     count=(y>0)&mask
     if not count.any():continue
     picks=np.take_along_axis(count,order,axis=1)
     cases=count.sum(1)
     total=(picks.cumsum(1)*picks/rank).sum(1)
     observed=np.take_along_axis(y*mask,order,axis=1)
     allrows.append(dict(fit=s.name,article_veto=exclusive,fold=j,scope=scope,head=name,label=typ,recipients=len(t0),sources=len(s0),
       positive=int((cases>0).sum()),edges=int(cases.sum()),first=int(picks[:,0].sum()),hits=int(picks.sum()),
       pair_count=int((y*mask).sum()),pairs_recovered=int(observed.sum()),apsum=float((total/cases.clip(1)).sum())))
  ledger.append(dict(held=j,article_veto=exclusive,articles=audit,split=sm.stamp(fold),train=sm.stamp(train_mask),roles=history))
  del a,model;gc.collect()
  marker('edge fold',j)
 return allrows,ledger
def report(dest,records):
 with dest.open('w',encoding='utf8',newline='')as f:
  writer=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
  writer.writeheader()
  writer.writerows(records)
def summarize(rows):
 for query in ('all','no_shared_domain'):
  for tag in ('sequence','similarity','reciprocal','study','recovery','sign','positive','rigor'):
   x=[row for row in rows if row['head']==tag and row['scope']==query and row['label']=='both']
   metric=lambda key:sum(row[key]for row in x)
   if metric('positive')>0:print(query,tag,'%.5f'%(metric('apsum')/metric('positive')),metric('hits'),metric('edges'))

def run(name,test=False):
 path=OUT/name
 final=path/'ready.json'
 if final.is_file():
  record=sm.load(final)
  assert record['input_code']==sm.sha(H/'partner_input18.py')and record['fit_code']==sm.sha(H/'partner_fit18.py')
  for k,v in record['files'].items():assert sm.sha(path/k)==v
  print('Verified pre-existing fit',name);return
 s=training(name)
 v=relations(s)
 p=peak(s,v);marker('reference',name)
 x=encoding(s,v,p,slice(None),s.d)
 eligible=s.sequence[s.d,None]!=s.sequence[None,s.d]
 cvout=[];folds=[]
 for exclusive in (True,False):
  rows,ledger=cv(s,x,eligible,exclusive);print('exclusive',exclusive);summarize(rows)
  cvout+=rows;folds+=ledger
 models,detail=train(s,x,eligible)
 if test:
  pilot=encoding(s,v,p,slice(0,16),slice(None))
  scores(models,pilot)
  marker('pilot scored',pilot.shape);return
 path.mkdir(parents=True,exist_ok=True)
 report(path/'historical.tsv',cvout)
 files=['historical.tsv']
 fitted={}
 for k,model in models.items():
  f=path/(k+'.txt')
  f.write_text(model.model_to_string(),encoding='utf8',newline='\n');files.append(f.name)
  fitted[k]=lgb.Booster(model_file=str(f))
 for k,b in scores(models,x[:8]).items():sm.same(scores(fitted,x[:8])[k],b)
 del x,models;gc.collect()
 archive=nominate(s,v,p,fitted)
 save=path/'partners.npz'
 sm.save(save,**archive,donors=s.d,group=s.group,axis_sha256=sm.AXIS,bank=SOURCES[name])
 files.append(save.name)
 sm.dump(final,dict(input_code=sm.sha(H/'partner_input18.py'),fit_code=sm.sha(H/'partner_fit18.py'),
    version=lgb.__version__,proof=s.proof,folds=folds,model=detail,files={k:sm.sha(path/k)for k in files}))
 marker('committed',final)
def historical_prior(s):
 name=s.name
 a=DATE/f'presence/{name}.npz'
 b=DATE/f'reference/{name}.npz'
 meta=sm.load(a.with_suffix('.json'))
 assert meta['publication_guard_sha256']==sm.GATE
 assert sm.sha(a)==meta['outputs'][f'registry/date/presence/{name}.npz']['sha256']
 assert sm.sha(b)==s.proof['reference']
 p=sm.read(a,'full','early','coverage','annotations','axis_sha256','fit_sha256')
 h=sm.read(b,'selection_count','group','axis_sha256','fit_sha256','references')
 for z in (p,h):
  assert str(z['axis_sha256'])==sm.AXIS and str(z['fit_sha256'])==SOURCES[name]
 sm.same(h['group'],s.group)
 assert int(h['references'])==2048 and h['selection_count'].sum()==2048*30
 s.proof.update(presence=sm.sha(a),presence_card=sm.sha(a.with_suffix('.json')))
 archive=.46*p['full']+.28*p['early']+.14*p['coverage']+.12*p['annotations']
 freq=np.log1p(h['selection_count']).astype('f')
 return archive,freq
def nominate(s,v,p,models):
 # The direct bank is never in this candidate list. It remains available in
 # the final mixed ranking under the original competition and identity mask.
 exposure,count=historical_prior(s)
 roster={};size=len(s.d)
 for start in range(0,size,24):
  q=slice(start,start+24)
  z=encoding(s,v,p,q,slice(None))
  heads=combine(scores(models,z),z)
  signed=-np.logaddexp(0.,-heads['sign'])
  score=heads['positive'];joint=heads['rigor']
  heads.update(popular=score+.96*exposure+.34*count,
      historical=joint+1.28*exposure+.10*count,dominant=score+2.1*exposure+.40*count,
      specific=joint+1.36*exposure-.38*count,sensitive=joint+.87*exposure+.85*signed,
      untrained=6.*heads['similarity']+2.7*heads['reciprocal']+1.15*exposure+.12*count,
      support=1.1*exposure[None,:]+.21*count[None,:]+np.zeros_like(score))
  for k,x in heads.items():
   if k not in roster:
    roster[k]=np.empty((size,WIDTH),'i2')
    roster[k+'_logits']=np.empty((size,WIDTH),'f2')
   assert x.shape==z.shape[:2]
   rank=np.argsort(-np.where(s.group==2,-np.inf,x),axis=1,kind='stable')[:,:WIDTH]
   view=np.take_along_axis(x,rank,axis=1)
   assert np.isfinite(view).all() and (np.diff(view,axis=1)<=0).all()
   assert not(s.group[rank]==2).any()
   roster[k][q]=rank;roster[k+'_logits'][q]=view
  del heads,z
  if start%120==0:marker('predicted',min(size,start+24),size)
 return roster
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('name',choices=tuple(SOURCES))
 parser.add_argument('--test',action='store_true')
 args=parser.parse_args()
 run(args.name,args.test)
