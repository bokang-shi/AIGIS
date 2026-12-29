"""Learn a cross-fitted allocation rule from measured development challenges.

Fold assignment joins exact molecules, parents, fingerprints, scaffolds and
publications across prot0 and family1. Neither the later time challenge nor
the off-axis outcomes are read during training. This is development-only.
"""
from seats18 import *
from interleave18 import POLICY,decide,setting
from known18 import choose,known_bank,precomputed
import gc
from collections import OrderedDict
if LOCAL:
 for folder in (Path.home()/'Documents/Ballester-runtime/venv/Lib/site-packages',Path.home()/'Documents/Ballester-runtime/aigis/phase11/2026-12-12/lib'):
  if folder.is_dir():sys.path.append(str(folder))
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

FOLDS=O/'admission/folds_v2.npz'
DEST=M/'seats'
TASKS=('reported','conditional','recovered')
def model_dir(side,fold):return DEST/('direct','held','union')[side]/('all'if fold==5 else 'minus'+str(fold))
def integrity(path):
 with np.load(path,allow_pickle=False) as v:
  return list(v['columns'].astype(str))
def input_files(p,check=True):
 name=p['name'];journal=verified('seats_'+name,check=check);n=len(p['ix'])
 for k,v in tags(p).items():assert journal['spec'][k]==v
 paths=sorted((O/'seats'/name).glob('p*.npz'))
 assert paths and all(str(f.relative_to(R))in journal['files']for f in paths)
 return paths
def class_labels(p,side):
 if p['name']not in HELD:raise ValueError('Unsupported training source')
 if side:
  z={k:p[k]for k in ('q','t','y')}
 else:z=cases(p)[0]
 count=np.bincount(z['q'],minlength=len(p['ix']))
 code=z['q'].astype('i8')*p['n']+z['t']
 assert np.all(np.diff(code)>0)and np.isin(z['y'],[0,1]).all()
 return count,code,z['y'].astype('i1')
def fold_ids(name):
 f=read(FOLDS,name)[name]
 assert np.all((f>=0)&(f<5))
 return f
def collect_union():
 predictors=[];truth=[];components=[];receipts={}
 g=verified('admission_folds_v2')
 for name in HELD:
  p=challenge(name);paths=input_files(p);assert g['panels'][name]==tags(p)
  receipts[name]=sha(J/('seats_'+name+'.json'))
  count,key,signed=class_labels(p,0);fold=fold_ids(name);chem=read_chem(p)
  start=0
  for path in paths:
   slate=read(path);size=len(slate['ids'])
   take=np.arange(start,start+size);start+=size
   keep=count[take]>0;a=take[keep]
   if not len(a):continue
   view={k:v[keep]if k!='columns'else v for k,v in slate.items()}
   bank=known_bank(view,chem['ids'][a],chem['features'][a]);ix=np.nonzero(bank['valid'])
   row=a[ix[0]]
   code=row.astype('i8')*p['n']+bank['ids'][ix]
   assert len(np.unique(code))==len(code)
   j=np.searchsorted(key,code).clip(max=len(key)-1)
   predictors.append(bank['x'][ix].astype('f2'));components.append(fold[row])
   truth.append(np.where(code==key[j],signed[j],-1).astype('i1'))
  assert start==len(count)
 X=np.concatenate(predictors);y=np.concatenate(truth);fold=np.concatenate(components)
 assert not np.isinf(X).any()
 stamp('union training',len(y),'known',int((y>=0).sum()),'active',int((y==1).sum()))
 return X,y,fold,bank['names'],receipts
def collect(side):
 if side==2:return collect_union()
 tasks=[];nrow=0
 gate=verified('admission_folds_v2')
 fingerprints={}
 for name in HELD:
  p=challenge(name);paths=input_files(p)
  assert gate['panels'][name]==tags(p)
  fingerprints[name]=sha(J/('seats_'+name+'.json'))
  count,key,signed=class_labels(p,side);fold=fold_ids(name)
  nrow+=(count>0).sum()*PREFIX
  tasks.append((paths,p,count,key,signed,fold))
 names=integrity(tasks[0][0][0]);nrow=int(nrow)
 bank=np.empty((nrow,len(names)),'f2');y=np.full(nrow,-1,'i1');split=np.empty(nrow,'i1')
 cursor=0
 for paths,p,count,key,signed,fold in tasks:
  start=0
  for f in paths:
   z=read(f,'ids','x','columns');assert list(z['columns'])==names
   n=len(z['ids']);q=np.arange(start,start+n);start+=n
   keep=count[q]>0;a=q[keep]
   if not len(a):continue
   sl=slice(side*PREFIX,(side+1)*PREFIX);nn=len(a)*PREFIX;w=slice(cursor,cursor+nn);cursor+=nn
   bank[w]=z['x'][keep,sl].reshape(nn,-1);split[w]=np.repeat(fold[a],PREFIX)
   code=(a[:,None]*p['n']+z['ids'][keep,sl]).ravel()
   j=np.searchsorted(key,code).clip(max=len(key)-1)
   y[w]=np.where(key[j]==code,signed[j],-1)
  assert start==len(count)
 assert nrow==cursor and np.isfinite(bank).all()
 stamp('rows',side,nrow,'known',int((y>=0).sum()),'actives',int((y==1).sum()))
 return bank,y,split,names,fingerprints
def params(task,side,seed):
 small=task=='conditional'
 return dict(objective='binary',learning_rate=.065 if not small else .052,
       num_leaves=11 if small else 23,max_depth=6 if small else 9,
       max_bin=63,feature_fraction=.78,bagging_fraction=.84,bagging_freq=2,seed=seed,
       lambda_l2=9. if small else 15.,lambda_l1=.35,min_data_in_leaf=44 if small else 95 if side else 56,
       num_threads=TH,force_col_wise=True,deterministic=True,verbosity=-1)
def admission_probability(pred):
 # Separate a documented retrieval from the sign of its measurement.
 # Scores are decision statistics on selected panels. They are not binding probabilities.
 obs,cond,act=np.moveaxis(pred,-1,0)
 hit=.58*obs*cond+.42*act
 weak=.58*obs*(1.-cond)+.42*np.maximum(obs-act,0.)
 return hit.clip(0,1),weak.clip(0,1)
def fit(side,only=None):
 if SCOPE!='publication':raise ValueError('Screened data required')
 X,y,split,cols,sources=collect(side);records=[]
 for i in (list(range(6))if only is None else [only]):
  tag=f'calibrator_{side}_{i}';d=model_dir(side,i);files=[]
  spec=dict(side=side,fold=i,columns=cols,groups=sha(FOLDS),journals=sources,code=sha(Path(__file__)),union_code=sha(Path(__file__).with_name('known18.py')))
  if (J/(tag+'.json')).is_file():
   assert verified(tag)['spec']==spec;stamp('frozen',tag);continue
  tr=split!=i;te=split==i
  estimate=np.empty((int(te.sum()),3),'f')
  if i!=5:assert np.intersect1d(split[te],split[tr]).size==0
  for j,task in enumerate(TASKS):
   seed=90711+17*side+71*i+109*j
   ok=(tr&(y>=0)) if task=='conditional'else tr
   target=(y>=0) if task=='reported'else (y==1)
   cfg=params(task,side,seed);iters=(100 if task=='conditional'else (120 if not side else 154))
   x=np.ascontiguousarray(X[ok],dtype='f');dataset=lgb.Dataset(x,label=target[ok].astype('i4'),feature_name=cols,free_raw_data=True)
   begin=time.time();model=lgb.train(cfg,dataset,num_boost_round=iters)
   del x,dataset
   # LightGBM stores byte offsets between trees. Native Windows newline
   # translation changes these offsets and can crash its C++ format reader.
   path=d/(task+'.txt');staging=tmp(path)
   raw=model.model_to_string().encode('utf8')
   assert b'\r' not in raw
   staging.write_bytes(raw);staging.replace(path);files.append(path)
   assert path.read_bytes()==raw
   check=lgb.Booster(model_file=str(path))
   t0=X[:63].astype('f')
   np.testing.assert_array_equal(model.predict(t0,num_threads=TH),check.predict(t0,num_threads=TH))
   if i!=5:estimate[:,j]=check.predict(X[te].astype('f'),num_threads=TH)
   stats=dict(side=side,fold=i,task=task,rounds=model.num_trees(),n=int(ok.sum()),positive=int(target[ok].sum()),seconds=round(time.time()-begin,2),
              seed=seed,num_leaves=cfg['num_leaves'],train_sha=sha(path))
   stamp(stats);records.append(stats)
   del model,check;gc.collect()
  if i!=5:
   ph,pw=admission_probability(estimate)
   match=y[te];seen=match>=0;hit=match==1
   diag=dict(eligible=len(match),recovered=int(hit.sum()),measured=int(seen.sum()),
        retrieval_auc=roc_auc_score(hit,ph),observed_auc=roc_auc_score(seen,estimate[:,0]),
        measured_sign_auc=roc_auc_score(match[seen],estimate[seen,1]),retrieval_brier=float(((ph-hit)**2).mean()),
        positive_mean=float(ph.mean()),measured_weak_score_mean=float(pw.mean()))
   stamp('diagnostic',tag,diag)
  else:diag={}
  card=d/'model.json';write(card,dict(spec=spec,files={f.name:sha(f)for f in files},fits=records[-3:],diagnostic=diag,version=lgb.__version__,parameters={row['task']:params(row['task'],side,row['seed'])for row in records[-3:]}))
  done(tag,files+[card],spec=spec,score=diag)
def load_models(side,fold,dest=None):
 if dest is None:d=model_dir(side,fold)
 else:d=Path(dest)/('direct','held','union')[side]/('all'if fold==5 else 'minus'+str(fold))
 card=load(d/'model.json')
 assert card['spec']['side']==side and card['spec']['fold']==fold
 items=[]
 for k in TASKS:
  path=d/(k+'.txt');assert sha(path)==card['files'][path.name]
  m=lgb.Booster(model_file=str(path));assert m.feature_name()==card['spec']['columns'];items.append(m)
 return items
def predict_models(models,x,columns):
 if not np.isfinite(x).all():raise ValueError('Invalid admission inputs')
 n=len(x);out=[]
 for side,group in enumerate(models):
  g=x[:,side*PREFIX:(side+1)*PREFIX].reshape(-1,x.shape[2]).astype('f')
  assert len(group)==3 and all(v.feature_name()==list(columns)for v in group)
  out.append(np.stack([m.predict(g,num_threads=TH)for m in group],1).reshape(n,PREFIX,3))
 return np.stack(out,1).astype('f')
def union_scores(models,bank,columns,sel):
 group=models[2];z=bank['x'][sel]
 if not all(v.feature_name()==list(columns)for v in group):raise ValueError('Order of direct features changed')
 return np.stack([m.predict(z.reshape(-1,z.shape[2]),num_threads=TH)for m in group],1).reshape(*z.shape[:2],3)
def merge_streams(input_codes,confidence,bank,raw_pred,template):
 direct,weak=admission_probability(raw_pred)
 ranks=bank['order']['sharp']
 learned,idx=choose(bank,direct-.14*weak)
 # Preserve all candidate identities and include the sharp standalone control.
 out={'chemical_'+k:v for k,v in precomputed(bank).items()}
 out['direct_union']=learned[:,:10]
 out['direct_weak']=choose(bank,direct-.54*weak,10)[0]
 out['chemical_tail3']=np.concatenate([out['chemical_sharp'][:,:7],input_codes[:,1,:3]],axis=1)
 out['union_tail3']=np.concatenate([learned[:,:7],input_codes[:,1,:3]],axis=1)
 out['union_tail1']=np.concatenate([learned[:,:9],input_codes[:,1,:1]],axis=1)
 choices=np.stack([learned,input_codes[:,1]],axis=1)
 new=confidence.copy()
 new[:,0]=raw_pred[np.arange(len(idx))[:,None],idx]
 hit,risk=admission_probability(new)
 for key,v in POLICY.items():
  if key=='reorder':continue
  out['union_'+key]=decide(hit,risk,choices,v)
 # Use identical admissions and replace only direct candidates to isolate ordering.
 held=np.any(template[:,:,None]==input_codes[:,None,1,:],axis=2)
 positions=np.maximum((~held).cumsum(1)-1,0)
 for key in ('chemical_sharp','direct_union'):
  out[key+'_same_seats']=np.where(held,template,np.take_along_axis(out[key],positions,1))
 return out,choices,new
def scores_for_panel(name,smoke=False):
 p=challenge(name);paths=input_files(p);n=len(p['ix'])
 source=tags(p)
 folds=fold_ids(name)if name in HELD else np.full(n,5,'i4')
 keep=OrderedDict();outputs=[];prediction=[];ids=[];start=0
 active=name!='offaxis_bdb'
 # The larger BDB panel excludes historical training cases present in
 # discovery. It must never receive a metamodel trained on those cases.
 models={i:[load_models(side,int(i))for side in (0,1,2)]for i in np.unique(folds)}if active else {}
 chem=read_chem(p);unionpred=[];unionids=[]
 tick=time.time()
 for file in paths:
  data=read(file);u=data['ids'];num=len(u)
  assert u.shape==(num,PREFIX*2)
  row=u.reshape(num,2,PREFIX);ids.append(row)
  for k in ['direct_only','receiver','preserve_full_high_both','cap3','tail3']:keep.setdefault(k,[]).append(data[k])
  bank=known_bank(data,chem['ids'][start:start+num],chem['features'][start:start+num])
  if active:
   extra=np.empty((*bank['ids'].shape,3),'f')
   pred=np.empty((num,2,PREFIX,3),'f');f=folds[start:start+num]
   for val in np.unique(f):
    sel=f==val;pred[sel]=predict_models(models[val][:2],data['x'][sel],data['columns'])
    extra[sel]=union_scores(models[val],bank,bank['names'],sel)
   assert np.isfinite(pred).all()and pred.min()>=0 and pred.max()<=1
   prediction.append(pred);hit,weak=admission_probability(pred)
   for policy,setting in POLICY.items():
    order=decide(hit,weak,row,setting)
    keep.setdefault(policy,[]).append(order)
   out,choices,estimates=merge_streams(row,pred,bank,extra,keep['chosen'][-1])
   for pol,order in out.items():keep.setdefault(pol,[]).append(order)
   unionids.append(choices);unionpred.append(estimates)
  else:
   for k,v in precomputed(bank).items():keep.setdefault('chemical_'+k,[]).append(v)
  start+=num
  if smoke:stamp('scored',name,num);return
 assert start==n
 arrays={k:np.concatenate(v).astype('i4')for k,v in keep.items()}
 rows=[]
 for k,order in arrays.items():
  assert order.shape==(n,10)and (np.diff(np.sort(order,axis=1),axis=1)>0).all()
  assert order.min()>=0 and order.max()<p['n']
  rows.append(dict(name=name,policy=k,**metrics(p,order),off_axis_slots=int((axis()['t'][order]<0).sum()),
                   supported_slots=int(np.isin(order,np.unique(p['target'])).sum())))
 f=O/'staged'/(name+'.npz')
 save(f,**arrays,axis_sha256=axis()['axis_sha256'],source_sha=groupcheck(p),query_origin=p['query_origin'],fold=folds)
 outputs.append(f)
 if active:
  path=O/'staged'/(name+'_confidence.npz')
  save(path,ids=np.concatenate(ids).astype('i4'),values=np.concatenate(prediction),union_ids=np.concatenate(unionids),union_scores=np.concatenate(unionpred),fields=TASKS,query_origin=p['query_origin'],fold=folds)
  outputs.append(path)
 r=F/'staged'/(name+'.tsv');table(r,rows);outputs.append(r)
 cards={str(side)+'_'+str(i):sha(model_dir(side,int(i))/'model.json')for side in (0,1,2) for i in np.unique(folds)}if active else {}
 done('staged_'+name,outputs,policies=POLICY if active else {},seconds=time.time()-tick,trained_policies=active,
      folds=sha(FOLDS),seats=sha(J/('seats_'+name+'.json')),source=source,trained=cards,appraisal='cross-fitted'if name in HELD else 'external development')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['fit','score','all','probe']);ap.add_argument('--side',type=int);ap.add_argument('--fold',type=int);ap.add_argument('--panels')
 args=ap.parse_args()
 if args.action in ('all','fit'):
  for side in ([0,1,2]if args.side is None else [args.side]):fit(side,args.fold)
 if args.action in ('all','score','probe'):
  for name in (args.panels.split(',')if args.panels else PANELS):scores_for_panel(name,args.action=='probe')
