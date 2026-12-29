"""Retrospective, cross-fitted admission conditional on a credible companion.

The candidate slate is independent of query labels. The leading rival for every
nominee is the highest scoring *other* native proposal. Training keeps observed
signs and top-rank plausible alternatives, with inverse-probability correction
for sampled unreported candidates. All held candidates are predicted, including
those with no order, dose or molecular score in the incumbent. The seven heads
model distinct recording, agreement, rescue and weak-exposure risks.
"""
from duels18 import *
from features import HIST,VOTES,WIDTH
from scipy.sparse import csr_matrix
HEADS=('active','measured','weak','confirmed','companion','rescue','trust_anchor')
SELECTIONS=('full','without_pair','without_edits')
PANEL_W=WIDTH+32
RIVAL=('old_leader old_prior old_measured old_bio history_present support weak_support ref_density ref_contrast ref_focus '
 'n_self_highgain n_self_highmargin n_profile_highgain n_profile_highmargin n_conflict n_established '
 'n_order n_anchor n_mol_cut n_mol_log n_mol_spread n_prior_gap n_adjust_lane n_state_lane n_attention_lane '
 'n_bio_struct_own n_bio_function_own n_local_pos n_local_neg n_graph_struct_active n_graph_function_active '
 'expert_mass context_signed context_co context_struct context_function').split()
EDIT_RIVAL=('native_32_48_a native_384_26_a adapt_448_0_a edit_448_19_a edit_448_19_w strict_448_18_a '
 'chemistry_448_23_a chemistry_448_23_w chemistry_448_23_dose agreement edits_best').split()
def inputs():
 src=library(True)
 refs=read(VOTES,'count','weakcount')
 support=read(HIST,'support')['support']
 src['priors']={k:np.log1p(v).astype('f') for k,v in [('support',support),('weak_support',refs['weakcount']),('ref_density',refs['count'])]}
 lig,t=np.divmod(src['code'],TGT)
 src['sign']=csr_matrix((src['label'],(lig,t)),shape=(int(lig.max())+1,TGT),dtype='i1')
 assert src['direct'].max()<src['sign'].shape[0]and src['special'].max()<src['sign'].shape[0]
 assert set(EDIT_RIVAL)<=set(src['columns_name']),sorted(set(EDIT_RIVAL)-set(src['columns_name']))
 return src
def candidate_batch(q,meta,x,src):
 n=len(q);ids=meta['ids'][q];kind=meta['src'][q]
 r=np.arange(n)[:,None]
 used=np.zeros((n,TGT+1),bool);used[r,ids]=True
 edits=src['candidates'][q]
 edits=np.where(used[r,edits],-1,edits).astype('i2')
 ids=np.column_stack((ids,edits));kind=np.column_stack((kind,(edits>=0).astype('i1')*8))
 assert ids.shape==(n,PANEL_W)and np.array_equal(ids>=0,kind>0)
 pure=np.sort(ids,axis=1)
 assert not np.any((pure[:,1:]>=0)&(np.diff(pure)==0))
 ix=meta['index']
 def col(k):return x[q,:72,ix[k]].astype('f')
 score=.51*col('n_order')+.22*col('n_anchor')+.15*col('n_mol_cut')+.12*col('n_prior_gap')
 score=np.where(ids[:,:72]>=0,score,-np.inf)
 order=np.argsort(-score,axis=1,kind='stable')
 assert np.all(take(ids,order[:,:12])>=0)
 return ids,kind,score,order
def sample(q,meta,x,src,a,rng,training):
 ids,kind,score,order=candidate_batch(q,meta,x,src)
 valid=ids>=0
 if training:
  # A recording is kept with probability one. Each unknown has positive
  # inclusion probability. The exact same candidate generation is used held.
  ys=a['signed'][q[:,None],ids]
  p=np.where(ys!=0,1.,np.where(kind>=4,.057,.081))
  p[np.arange(len(q))[:,None],order[:,:12]]=1.
  keep=valid&(rng.random(p.shape)<p)
  w=1/p[keep]
 else:
  keep=valid;w=None
 i,j=np.where(keep);h=np.where(j==order[i,0],order[i,1],order[i,0])
 rival=ids[i,h];target=ids[i,j]
 assert np.all((target>=0)&(rival>=0)&(rival!=target))
 return dict(q=q,ids=ids,kind=kind,score=score,order=order,i=i,j=j,h=h,target=target,rival=rival,weight=w)
def redelivery(name,lig,weight,src,info,add):
 i=info['i'];rival=info['rival'];target=info['target']
 # All reference assay observations are fixed. Batch the densification to keep
 # memory proportional to 48 query rows, independent of the total cohort.
 D=lig.shape[1]
 row=src['sign']
 summaries=np.zeros((len(i),11),'f')
 weight=weight/weight.sum(1,keepdims=True).clip(1.e-7)
 for k in range(0,len(lig),48):
  right=min(len(lig),k+48)
  lower,upper=np.searchsorted(i,[k,right]);sl=slice(lower,upper)
  subset=lig[k:right]
  lookup=row[subset.clip(0).ravel()].toarray().reshape(len(subset),D,TGT)
  relative=i[sl]-k;av=lookup[relative,:,rival[sl]];bv=lookup[relative,:,target[sl]]
  s=weight[i[sl]];assert av.shape==bv.shape==s.shape
  ap=av==1;bp=bv==1;aw=av==-1;bw=bv==-1;both_measured=(ap|aw)&(bp|bw)
  def total(v):return (v*s).sum(1)
  positives=ap&bp;miss=ap&bw;rescue=aw&bp
  positive=total(positives);weak=total(miss);negative=total(rescue)
  hit=total(ap);observed=total(both_measured)
  summaries[sl]=np.stack([positive,total((av>0)&(bv>0)),weak,negative,total(aw&bw),observed,
   positive/(.012+hit),(positive-weak)/(.015+observed),negative/(.012+total(aw)),
   (positives&(s>0)).sum(1),(both_measured&(s>0)).sum(1)],axis=1)
 for j,kind in enumerate(('positive','broad','weak_risk','rescue','both_weak','measured','conditional','contrast','reversal','agreements','records')):
  u=summaries[:,j]
  add('shared_'+name+'_'+kind,np.arcsinh(400.*u)if j<6 else u)
def matrix(meta,x,src,info,selection):
 q,i,j,h,target,rival,kind,score,order=[info[k]for k in ('q','i','j','h','target','rival','kind','score','order')]
 rows=q[i];base=j<WIDTH;native=(j<72)
 ci=meta['index'];field=meta['names'].tolist()
 z=x[rows,j.clip(max=WIDTH-1)].astype('f');leader=x[rows,h].astype('f')
 z[~base]=np.nan
 for k,v in src['priors'].items():
  z[~base,ci[k]]=v[target[~base]]
 # Score sentinels encode absence in older caches. Use explicit missingness
 # here so a missing historical margin does not behave like a zero logit.
 zz=z[:,ci['history_present']]!=1
 for k,index in ci.items():
  if k.startswith('n_'):z[~native,index]=np.nan
  elif k.startswith('old_'):z[zz,index]=np.nan
 fields={};pair=selection!='without_pair'
 def add(k,v):
  if k in fields:raise KeyError(k)
  fields[k]=v
 for m,k in enumerate(field):
  if k.startswith('source_is_'):continue
  add(k,z[:,m])
 add('origin',kind[i,j]);add('fresh',~base);add('native',native)
 add('first_in_native',order[i,0]==j);add('rival_margin',score[i,order[i,0]]-score[i,order[i,1]])
 if pair:
  for k in RIVAL:
   add('rival_'+k,leader[:,ci[k]])
   if k in ('support','weak_support','ref_contrast','n_order','n_mol_cut','n_local_pos','n_prior_gap','n_anchor'):
    add('delta_'+k,z[:,ci[k]]-leader[:,ci[k]])
  for k,e in src['edges'].items():
   add('link_'+k,e[rival,target])
   if k in ('bias','ratio','anti'):add('back_'+k,e[target,rival])
  sim=src['sim'][q]
  redelivery('native',src['direct'][q],np.exp(22.*(sim-sim[:,:1])),src,info,add)
  if selection!='without_edits':
   redelivery('edits',src['special'][q],src['special_weight'][q]**3,src,info,add)
 if selection!='without_edits':
  def exact(t):
   raw=rows*TGT+t
   loc=np.searchsorted(src['flat'],raw);assert np.array_equal(raw,src['flat'][loc])
   return src['encoded'][loc].astype('f')
  coord=exact(target)
  for k,m in zip(src['columns_name'],src['columns']):add('edit_'+k,coord[:,m])
  if pair:
   alternative=exact(rival)
   for k,m in zip(src['columns_name'],src['columns']):
    if k in EDIT_RIVAL:add('rival_edit_'+k,alternative[:,m])
  add('mmp_available',src['special_weight'][rows].max(1))
 a=np.stack(list(fields.values()),axis=1).astype('f',copy=False)
 assert not np.isinf(a).any()
 return a,list(fields)

def batch(info,lo,hi):
 d={k:info[k][lo:hi]for k in ('q','ids','kind','score','order')}
 start,end=np.searchsorted(info['i'],[lo,hi]);z=slice(start,end)
 d.update({k:info[k][z]for k in ('j','h','target','rival')})
 d['i']=info['i'][z]-lo
 return d,z
def design(meta,x,src,info,selection):
 names=None;out=None
 for lo in range(0,len(info['q']),384):
  d,sl=batch(info,lo,lo+384)
  data,keys=matrix(meta,x,src,d,selection)
  if names is None:
   names=keys;out=np.empty((len(info['i']),len(keys)),'f')
  assert names==keys
  out[sl]=data
 return out,names
def objectives(signed,info,name):
 i=info['i'];q=info['q'][i]
 y=signed[q,info['target']];h=signed[q,info['rival']]
 weight=info['weight'].astype('f')
 goal=y>0;rows=np.ones(len(q),bool)
 if name=='active':pass
 elif name=='measured':goal=y!=0
 elif name=='weak':goal=y<0
 elif name=='confirmed':rows=y!=0
 elif name=='companion':rows=h>0
 elif name=='rescue':rows=h<=0
 elif name=='trust_anchor':goal=h>0
 else:raise KeyError(name)
 weight=weight[rows]
 return rows,goal[rows],weight/weight.mean()
def train_model(name,mat,names,info,a,seed,path,smoke):
 mask,y,w=objectives(a['signed'],info,name)
 limited=name in ('confirmed','companion','rescue')
 params=dict(objective='binary',learning_rate=.048,num_threads=THREADS,feature_fraction=.64,
  bagging_fraction=.89,bagging_freq=1,seed=seed,extra_trees=seed!=SEEDS[0],
  num_leaves=17 if limited else 28,min_data_in_leaf=35 if limited else 74,lambda_l2=2.4,
  max_bin=89,verbosity=-1,force_col_wise=True,deterministic=True)
 assert len(y)>0 and np.unique(y).size==2
 x=mat if mask.all()else mat[mask]
 ds=lgb.Dataset(x,label=y.astype('f'),weight=w,feature_name=names)
 iters=8 if smoke else (116 if limited else 166)
 log('role',name,x.shape,y.sum())
 m=lgb.train(params,ds,num_boost_round=iters)
 tested=m.predict(x[:256],num_threads=THREADS,raw_score=True)
 if not smoke:
  atomic(path,lambda f:f.write(m.model_to_string().encode('utf8')))
  m=lgb.Booster(model_file=str(path))
  np.testing.assert_allclose(tested,m.predict(x[:256],num_threads=THREADS,raw_score=True),atol=1.e-8)
 assert m.feature_name()==names
 importance=m.feature_importance('gain')
 return m,dict(rows=len(y),positive=int(y.sum()),features=len(names),params=params,iters=iters,
  important={names[k]:float(importance[k])for k in np.argsort(-importance)[:14]})
def score(test,meta,x,src,models,selection):
 info=sample(test,meta,x,src,None,None,False)
 ids=info['ids'];out={k:np.zeros(ids.shape,'f')for k in models}
 for lo in range(0,len(test),138):
  d,sl=batch(info,lo,lo+138)
  xx,names=matrix(meta,x,src,d,selection)
  i=info['i'][sl];j=info['j'][sl]
  for name,model in models.items():
   assert names==model.feature_name()
   out[name][i,j]=model.predict(xx,num_threads=THREADS,raw_score=True)
  if lo==0:
   # Rows of the same molecule must not change when unrelated queries are removed.
   first,slice1=batch(info,0,1)
   other,_=matrix(meta,x,src,first,selection)
   np.testing.assert_allclose(xx[:len(other)],other,atol=1.e-6,equal_nan=True)
 for v in out.values():assert np.isfinite(v).all()
 return dict(q=test,ids=ids,src=info['kind'],rival=take(ids,info['order'][:,:2]),**out)
def train(seed,selection,smoke):
 assert selection in SELECTIONS
 src=inputs();a=bank();rngbase=seed+419
 for k in range(1 if smoke else 4):
  t0=time.time()
  paths=[HERE/s for s in ['role18.py','duels18.py','features.py','bench.py']]+[REPORT/f'base_{k}.json',REPORT/'edit_basis.json',REPORT/'reference_edges.json']
  signature=dict(policy=selection,seed=seed,source={p.name:sha(p)for p in paths})
  stem=f'roles_{selection}_{k}_{seed}'
  model_paths={tag:MODELS/'roles'/(stem+'_'+tag+'.lgb')for tag in HEADS}
  path=OUT/'roles'/(stem+'.npz');stamp=REPORT/(stem+'.json')
  if not smoke and stamp.exists():
   proof=json.loads(stamp.read_text('utf8'))
   if signature==proof['signature']and all(p.is_file()and proof['files'][p.name]==sha(p)for p in [path,*model_paths.values()]):
    log('verified',stem);continue
  tr=np.flatnonzero(a['fold']!=k);te=np.flatnonzero(a['fold']==k)
  if smoke:tr=tr[:1300];te=te[:85]
  assert not np.intersect1d(a['groups'][tr],a['groups'][te]).size
  meta=read(OUT/f'base_{k}.npz')
  assert np.array_equal(meta['fold'],a['fold'])and np.array_equal(meta['group'],a['groups'])
  meta['index']={key:i for i,key in enumerate(meta['names'])}
  feat=OUT/f'cache/base_{k}.npy';x=np.load(feat,mmap_mode='r')
  proof=json.loads((REPORT/f'base_{k}.json').read_text())
  for f in (feat,OUT/f'base_{k}.npz'):assert sha(f)==proof['files'][f.name]
  rng=np.random.default_rng(rngbase+k)
  data=sample(tr,meta,x,src,a,rng,True)
  mat,names=design(meta,x,src,data,selection)
  log('design',stem,mat.shape,'elapsed',round(time.time()-t0,1))
  models={};summaries={}
  for name,fp in model_paths.items():
   models[name],summaries[name]=train_model(name,mat,names,data,a,seed,fp,smoke)
  nrows=len(data['i']);del data,mat;gc.collect()
  z=score(te,meta,x,src,models,selection)
  validate(z['ids'],a['ok'],pad=True)
  if not smoke:
   put(path,**z)
   done(stem,[path,*model_paths.values()],signature=signature,train=len(tr),held=len(te),
    rows=nrows,models=summaries,available=int((z['ids']>=0).sum()),seconds=round(time.time()-t0,2))
  log('role complete',stem,'held',len(te),'nominations',int((z['ids']>=0).sum()),'time',round(time.time()-t0,1))
  del models,x,z;gc.collect()
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('--seed',type=int,default=0,choices=[0,1])
 parser.add_argument('--selection',default='full',choices=SELECTIONS)
 parser.add_argument('--smoke',action='store_true')
 args=parser.parse_args()
 train(SEEDS[args.seed],args.selection,args.smoke)

