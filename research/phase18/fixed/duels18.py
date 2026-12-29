"""Nested, query-specific alternative for leading-target choice and co-recovery.

Train on a recreated native shortlist. The actual frozen capture, its reviewed
version and the live local route enter only after each fitted model is sealed.
No score from any of those final routes is used to train these learners.
"""
from bench import *
from admit import inverse
from edit_index import SOURCE
from dose18 import archive
from scipy.special import expit
from scipy.stats import rankdata
from dataclasses import dataclass
import gc
sys.path.append(str(R/'phase11/2026-12-12/lib'))
import lightgbm as lgb
PANEL=12
SEEDS=(53731,110047)
MODES=('base','chem','lite')
NODES=('old_leader old_front old_prior old_initial old_first old_sort old_measured old_record old_bio old_guard old_chem old_drug '
 'history_present support weak_support ref_density ref_contrast ref_odds ref_focus ref_lane0 ref_lane1 ref_lane2 ref_lane3 '
 'source_probability source_0 source_1 source_2 n_local_pos n_local_neg n_count_pos n_count_neg n_distant_pos n_distant_neg '
 'n_morgan_pos n_morgan_neg n_local_unusual n_distant_unusual n_nearest n_simG n_simW n_anchor n_order n_new n_leader_gap n_prior_gap '
 'n_self_highgain n_self_highmargin n_profile_highgain n_profile_highmargin n_contrast_plus_co n_contrast_plus_oppose '
 'n_contrast_minus_co n_contrast_minus_oppose n_agree n_conflict n_contact n_established n_mol_log n_mol_cut n_mol_rank '
 'n_mol_spread n_mol_condensed n_mol_exchange n_attention_dose n_attention_shift n_attention_lane n_attention_instability '
 'n_state_dose n_state_shift n_state_lane n_adjust_dose n_adjust_shift n_adjust_lane n_adjust_spread '
 'n_bio_struct_own n_bio_struct_active n_bio_struct_weak n_bio_function_own n_bio_function_active n_bio_function_weak '
 'n_graph_struct_active n_graph_struct_response n_graph_function_active n_graph_function_response '
 'expert_mass context_signed strongest_signed context_co context_struct context_function first_signed').split()
MEAN=('support weak_support ref_density ref_contrast ref_odds ref_focus source_probability n_simG n_simW '
 'n_anchor n_order n_mol_log n_mol_cut n_mol_spread n_attention_lane n_state_lane n_adjust_shift n_adjust_lane '
 'n_bio_struct_own n_bio_function_own n_bio_struct_active n_bio_function_active n_local_pos n_count_pos '
 'n_graph_struct_active n_graph_function_active context_signed context_co context_struct context_function').split()
def biological(key):
 return key.startswith(('n_bio_','n_graph_','old_bio','context_','strongest_','first_signed','expert_','n_contrast_'))
def edit_feature(k):
 if k.startswith('native_'):return k.startswith(('native_4_8','native_32_48','native_96_14','native_384_26'))
 if k.startswith(('max','reverse','pair','r2','avg','framework','scaffold','descriptor','asym')):
  return k.endswith(('_a','_w','_b'))
 return True
def library(full):
 edges=read(OUT/'reference_edges.npz','signed','co','anti','ratio','bias','struct','function')
 x=read(SOURCE,'y')['y'];flat=x[:,0].astype('i8')*TGT+x[:,2]
 code,inv=np.unique(flat,return_inverse=True);inv=inv.ravel()
 flags=np.zeros((len(code),3),'?')
 flags[inv,np.where(x[:,1]==2,2,x[:,3])]=True
 both=flags[:,0]&flags[:,1];positive=flags[:,1]&~both;weak=flags[:,0]&~both
 label=np.where(positive,1,np.where(weak,-1,np.where(flags[:,2]&~both,2,0))).astype('i1')
 nn=read(C/'response/dice_384.npz','ids','sim')
 src=dict(code=code,label=label,direct=nn['ids'][:,:96].copy(),sim=nn['sim'][:,:96].copy(),edges=edges)
 if full:
  proof=json.loads((REPORT/'edit_basis.json').read_text())
  for name in ('edit_basis.npz','edit_basis.npy'):assert proof['files'][name]==sha(OUT/name)
  m=read(OUT/'edit_basis.npz','q','t','names','panel')
  x=np.load(OUT/'edit_basis.npy',mmap_mode='r')
  selected=np.array([i for i,k in enumerate(m['names'])if edit_feature(k)])
  src.update(flat=m['q']*TGT+m['t'],encoded=x,candidates=m['panel'],columns=selected,columns_name=[m['names'][j]for j in selected])
  more=read(OUT/'edit_pool.npz','ids','native','coverage','descriptor')
  ix=np.argsort(-(more['coverage'].astype('f')+.05*more['descriptor']),axis=1,kind='stable')[:,:8]
  src.update(special=take(more['ids'],ix),special_weight=take(more['coverage'],ix).astype('f'))
 return src
def query_pairs(q,ids,src,mode):
 n,k=ids.shape
 pairs={}
 def joins(name,j,weight):
  # q-specific matched support for each target pair. A shared literature family
  # alone never counts as a compound with two measured active associations.
  norm=weight/weight.sum(1,keepdims=True).clip(1.e-6)
  if mode=='lite':return
  mats={a:np.zeros((n,k,k),'f')for a in ['both','weak','margin','mixed','coverage','broad']}
  for lo in range(0,n,192):
   sl=slice(lo,min(n,lo+192))
   raw=j[sl,:,None].astype('i8')*TGT+ids[sl,None,:]
   ix=np.searchsorted(src['code'],raw).clip(max=len(src['code'])-1)
   known=np.where(src['code'][ix]==raw,src['label'][ix],0)
   p=(known==1).astype('f');w=(known<0).astype('f');b=(known>0).astype('f')
   def joint(u,v):
    return np.matmul((u*norm[sl,:,None]).transpose(0,2,1),v)
   aa=joint(p,p);ww=joint(w,w);aw=joint(p,w);wa=aw.transpose(0,2,1)
   mats['both'][sl]=aa;mats['weak'][sl]=ww
   mats['margin'][sl]=aw-wa;mats['mixed'][sl]=aw+wa
   mats['coverage'][sl]=aa+ww+aw+wa;mats['broad'][sl]=joint(b,b)
  for h,v in mats.items():pairs[name+'_'+h]=np.arcsinh(v*500.)
 s=src['sim'][q]
 joins('l96',src['direct'][q],np.exp(18.*(s-s[:,:1])))
 if mode=='chem':joins('edits',src['special'][q],src['special_weight'][q]**3)
 return pairs
@dataclass
class SlateData:
 ids:np.ndarray
 fields:dict
 pair:dict
 rows:np.ndarray
 def transform(self,q,i,j,kind,edges):
  a=self.ids[q,i];b=self.ids[q,j]
  sym=kind=='joint';names=[];columns=[]
  def add(key,v):
   names.append(key);columns.append(v)
  for key,z in self.fields.items():
   x=z[q,i].astype('f');y=z[q,j].astype('f')
   add('diff_'+key,np.abs(x-y)if sym else x-y)
   if key in MEAN or key.startswith(('m_adapt','m_chemistry','m_strict','m_edit','m_agreement','m_edits')):
    add('total_'+key,x+y)
  if self.pair:
   for key,m in edges.items():
    a0=m[a,b];b0=m[b,a]
    add('relationship_'+key,a0+b0)
    if key in ('ratio','anti','bias'):add('bias_'+key,np.abs(a0-b0)if sym else a0-b0)
   for key,x in self.pair.items():
    v=x[q,i,j]
    add(key,np.abs(v)if sym and key.endswith('margin')else v)
  mat=np.stack(columns,axis=1)
  assert np.isfinite(mat).all()and len(set(names))==len(names)
  return mat,names
def slate(q,meta,x,src,mode,requested=None):
 names=meta['names'].tolist();ix={name:j for j,name in enumerate(names)}
 if not set(NODES)<=set(names):raise ValueError(sorted(set(NODES)-set(names)))
 ids=meta['ids'][q,:72]
 if requested is None:
  def col(key):return x[q,:72,ix[key]].astype('f')
  logits=.51*col('n_order')+.22*col('n_anchor')+.15*col('n_mol_cut')+.12*col('n_prior_gap')
  idx=np.argsort(-np.where(ids>=0,logits,-np.inf),axis=1,kind='stable')[:,:PANEL]
  targets=take(ids,idx)
 else:
  idx,seen=inverse(ids,requested)
  assert seen.all()
  targets=requested
 assert np.all(targets>=0)and np.all(np.diff(np.sort(targets,axis=1),axis=1)>0)
 take0=np.array([ix[key]for key in NODES if mode!='lite'or not biological(key)])
 data=x[q[:,None],idx]
 z={names[j]:data[:,:,j]for j in take0}
 if mode=='chem':
  key=q[:,None]*TGT+targets;loc=np.searchsorted(src['flat'],key)
  assert np.array_equal(src['flat'][loc],key)
  vec=src['encoded'][loc]
  for tag,j in zip(src['columns_name'],src['columns']):z['m_'+tag]=vec[:,:,j]
 return SlateData(targets,z,query_pairs(q,targets,src,mode),q)
def instances(panel,signed,method,seed):
 a,b=np.triu_indices(panel.ids.shape[1],1)
 y=take(signed,panel.ids)
 both=(y[:,a]>0)&(y[:,b]>0);one=(y[:,a]>0)^(y[:,b]>0)
 observed=(y[:,a]!=0)&(y[:,b]!=0)
 if method=='joint':use=both|one
 elif method=='response':use=one&observed
 elif method=='priority':use=one
 else:raise KeyError(method)
 q,z=np.where(use);i=a[z];j=b[z]
 weight=1/np.sqrt(np.bincount(q)[q].clip(1))
 # Differentiate the resolving power of confirmed weak observations from
 # the retrieval task's less informative unreported alternatives.
 if method=='priority':weight*=np.where(observed[q,z],1.44,1.)
 if method!='joint':
  swap=np.random.default_rng(seed).random(len(i))<.5
  i,j=np.where(swap,j,i),np.where(swap,i,j)
 goal=(both[q,z]if method=='joint'else(y[q,i]>0))
 weights=(weight/weight.mean()).astype('f')
 return q,i,j,goal,weights
def fit(panel,dev,src,method,seed,path,small):
 p=panel.rows
 q,i,j,y,w=instances(panel,dev['signed'][p],method,seed)
 assert np.unique(y).size==2
 x,names=panel.transform(q,i,j,method,src['edges'])
 nfold=165 if method=='priority'else 128
 params0=dict(objective='binary',learning_rate=.047,num_threads=THREADS,feature_fraction=.70,
  feature_fraction_seed=seed+1,bagging_fraction=.86,bagging_freq=1,seed=seed,
  max_bin=87,num_leaves=27 if method=='priority'else 18,min_data_in_leaf=50 if method=='priority'else 23,
  lambda_l2=3.4,extra_trees=seed!=SEEDS[0],verbosity=-1,force_col_wise=True,deterministic=True)
 ds=lgb.Dataset(np.ascontiguousarray(x),label=y.astype('f'),weight=w,feature_name=names)
 log('fit',method,x.shape,y.sum())
 model=lgb.train(params0,ds,num_boost_round=8 if small else nfold)
 if not small:
  atomic(path,lambda f:f.write(model.model_to_string().encode('utf8')))
  m=lgb.Booster(model_file=str(path))
  np.testing.assert_allclose(m.predict(x[:256],raw_score=True,num_threads=THREADS),model.predict(x[:256],raw_score=True,num_threads=THREADS),atol=1.e-8)
  model=m
 assert model.feature_name()==names
 importance=model.feature_importance('gain')
 return model,dict(samples=len(y),positive=int(y.sum()),features=len(names),params=params0,important={names[i]:float(importance[i])for i in np.argsort(-importance)[:12]})
def apply(panel,src,models,full):
 a,b=np.triu_indices(panel.ids.shape[1],1)
 if not full:
  k=a==0;a=a[k];b=b[k]
 n=len(panel.rows);result={k:np.empty((n,len(a)),'f')for k in models}
 for name,m in models.items():
  for start in range(0,n,440):
   stop=min(n,start+440)
   r=np.repeat(np.arange(start,stop),len(a));i,j=np.tile(a,stop-start),np.tile(b,stop-start)
   def scores(i,j):
    x,names=panel.transform(r,i,j,name,src['edges'])
    assert names==m.feature_name()
    return m.predict(x,num_threads=THREADS,raw_score=True)
   output=scores(i,j)
   if name!='joint':output=.5*(output-scores(j,i))
   elif start==0:np.testing.assert_allclose(output,scores(j,i),rtol=1.e-6,atol=1.e-6)
   result[name][start:stop]=output.reshape(-1,len(a))
  assert np.isfinite(result[name]).all()
 return result
def train(modes,seed,small):
 full='chem'in modes;src=library(full);a=bank()
 e,_=archive(a)
 orders=read(OUT/'dose_orders.npz','capture__stock','capture_review__stock','supported__stock','supported_review__stock')
 base=read(OUT/'capture_orders.npz','capture_all_raw')['capture_all_raw']
 routes={'dose':base,'stock':orders['capture__stock'],'review':orders['capture_review__stock'],
  'supported':orders['supported__stock'],'supported_review':orders['supported_review__stock']}
 assert np.array_equal(a['orig'],routes['stock'])and np.array_equal(a['rank_review'],routes['review'])
 for k in (range(1)if small else range(4)):
  tr=np.flatnonzero(a['fold']!=k);te=np.flatnonzero(a['fold']==k)
  if small:tr=tr[:1250];te=te[:80]
  assert not np.intersect1d(a['groups'][tr],a['groups'][te]).size
  meta=read(OUT/f'base_{k}.npz')
  assert np.array_equal(meta['fold'],a['fold'])and np.array_equal(meta['group'],a['groups'])
  feat=OUT/f'cache/base_{k}.npy'
  x=np.load(feat,mmap_mode='r',allow_pickle=False)
  assert sha(feat)==json.loads((REPORT/f'base_{k}.json').read_text())['files'][feat.name]
  for mode in modes:
   start=time.time()
   stem=f'duel_{k}_{mode}_{seed}';stamp=REPORT/(stem+'.json')
   files={name:MODELS/'duel'/(stem+'_'+name+'.lgb')for name in ('priority','joint','response')}
   path=OUT/'duels'/(stem+'.npz')
   signature={'script':sha(HERE/'duels18.py'),'mode':mode,'seed':seed,'base':sha(REPORT/f'base_{k}.json'),
    'edit':sha(REPORT/'edit_basis.json')if mode=='chem'else None}
   if not small and stamp.is_file():
    s=json.loads(stamp.read_text())
    if s['signature']==signature and all(p.is_file()and s['files'][p.name]==sha(p)for p in [*files.values(),path]):
     log('verified',stem);continue
   training_set=slate(tr,meta,x,src,mode)
   models={};description={}
   for tag,file in files.items():models[tag],description[tag]=fit(training_set,a,src,tag,seed,file,small)
   del training_set;gc.collect()
   z={'q':te}
   for tag,order in routes.items():
    ref=order[te];test=slate(te,meta,x,src,mode,ref)
    result=apply(test,src,models,tag=='dose')
    z[tag+'_ids']=ref
    for key,val in result.items():z[tag+'_'+key]=val
    del result,test
   if not small:
    put(path,**z)
    done(stem,[*files.values(),path],signature=signature,fold=k,train=len(tr),held=len(te),details=description,seconds=round(time.time()-start,2))
   log('ready',stem,'held',len(te),round(time.time()-start,1),'s')
   gc.collect()
if __name__=='__main__':
 modes=sys.argv[sys.argv.index('--modes')+1].split(',')if '--modes'in sys.argv else MODES
 assert set(modes)<=set(MODES)
 seed=SEEDS[int(sys.argv[sys.argv.index('--seed')+1])]if '--seed'in sys.argv else SEEDS[0]
 train(modes,seed,'--smoke'in sys.argv)

