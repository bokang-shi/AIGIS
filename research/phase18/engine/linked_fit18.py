"""Two dated fits, event vs measured sign vs within-molecule ranking."""
from linked_design18 import *
import gc
if LOCAL:sys.path.append(str(R.parent/'phase11/2026-12-12/lib'))
import lightgbm as lgb
HEADS=['retrieval','assay','status','competition']
SPECS={key:(trees,rate,leaves,maxbin,child)for key,trees,rate,leaves,maxbin,child in [
 ('retrieval',256,.060,43,95,100),('assay',205,.058,39,95,136),
 ('status',154,.043,17,63,150),('competition',166,.052,31,95,150)]}
def model_path(mode,cut,task):return M/'linked'/cut/mode/(task+'.txt')
def forecast_path(mode,k):return O/'linked'/mode/(k+'.npz')
def provenance_fit():
 return {**auxprov(),**{k:sha(HERE/k)for k in ['linked_design18.py','linked_fit18.py']}}
def train_matrix(tr,mode,cap):
 pieces=[];names=None
 for k in tr:
  d=inputs(k,mode)
  for x,a,w,g,schema in itraining(k,d,mode,cap):
   if names is not None:assert names==schema
   names=schema
   pieces.append((x,a,w,g))
  stamp('data',k,len(d['origin']),len(pieces))
  del d
 data=[]
 for i in range(4):
  data.append(np.concatenate([p[i]for p in pieces],axis=0))
  pieces=[p[:i]+(None,)+p[i+1:]for p in pieces]
 x,y,w,g=data
 assert len(g)==sum(min(len(foundation(k+'/episodes','queries')['queries']),cap or 10**7)for k in tr)
 assert g.sum()==len(y)==len(x)==len(w)
 assert np.isfinite(x).all()and np.isin(y,[-2,-1,0,1]).all()
 return data+[names]
def train(data,task,smoke=False):
 x,y,w,g,names=data
 trees,lr,leaves,mb,child=SPECS[task];s=1583281+HEADS.index(task)*101
 cfg=dict(num_threads=TH,verbosity=-1,seed=s,bagging_seed=s,feature_fraction_seed=s,
    data_random_seed=s,force_col_wise=True,deterministic=True,max_bin=mb,
    min_data_in_leaf=child,lambda_l2=5.,num_leaves=leaves,learning_rate=lr,
    feature_fraction=.85,objective='binary',metric='None')
 if task=='status':
  sel=(y>=0);Y=y[sel];X=x[sel];W=None;G=None
 elif task=='competition':
  # Pairwise ordering within molecules with a recovered measured active.
  # Protect low-multiplicity queries by normalising the pair gradients.
  on=np.add.reduceat((y==1).astype('i4'),np.r_[0,g.cumsum()[:-1]])>0
  keep=np.repeat(on,g);X=x[keep];Y=(y[keep]==1).astype('i4');G=g[on];W=None
  cfg.update(objective='lambdarank',lambdarank_truncation_level=10,lambdarank_norm=True)
 else:
  X=x;W=w;G=None;Y=((y==1)if task=='retrieval'else(y!=-2)).astype('i4')
 assert len(np.unique(Y))==2
 d=lgb.Dataset(X,label=Y,weight=W,group=G,feature_name=names)
 model=lgb.train(cfg,d,num_boost_round=7 if smoke else trees)
 pred=model.predict(X[:61],num_threads=TH,raw_score=True)
 np.testing.assert_allclose(pred,lgb.Booster(model_str=model.model_to_string()).predict(X[:61],raw_score=True,num_threads=TH),atol=1e-9)
 return model,dict(rows=len(Y),events=int(Y.sum()),groups=0 if G is None else len(G),trees=model.num_trees(),params=cfg)
def infer(models,d,mode,limit=None,block=768):
 count=len(d['ids'])if limit is None else min(limit,len(d['ids']))
 parts=[]
 for i in range(0,count,block):
  sl=slice(i,min(count,i+block));x,schema=field(d,mode,sl);valid=d['unique'][sl]
  cols=np.full((*x.shape[:2],len(HEADS)),-100.,'f')
  flat=x[valid]
  for j,key in enumerate(HEADS):
   b=models[key];assert schema==b.feature_name()
   cols[:,:,j][valid]=b.predict(flat,raw_score=True,num_threads=TH)
  parts.append(cols)
 out=np.concatenate(parts,axis=0)
 assert np.isfinite(out).all()
 return out
def train_cut(mode,cut,probe=False):
 assert cut in ('back','late')
 name='linked_fit_'+cut+'_'+mode;program=provenance_fit()
 if not probe and (J/(name+'.json')).exists():
  assert verified(name)['program']==program;return
 t=time.time();tr=DAYS[:-1] if cut=='back'else DAYS
 evaluate=DAYS[-1:] if cut=='back'else list(LATE)
 data=train_matrix(tr,mode,1100 if probe else None)
 stamp('matrix',mode,cut,data[0].shape,round(time.time()-t,1))
 dest=[];models={};receipts={};features=data[-1]
 key=hashlib.sha256(json.dumps(program,sort_keys=True).encode()).hexdigest()
 for task in HEADS:
  f=model_path(mode,cut,task);r=f.with_suffix('.receipt.json')
  if not probe and f.exists()and r.exists():
   v=load(r);assert v['version']==key and v['hash']==sha(f)
   models[task]=lgb.Booster(model_file=str(f));receipts[task]=v['stats']
  else:
   b,v=train(data,task,probe);receipts[task]=v
   if not probe:
    text(f,b.model_to_string())
    write(r,dict(version=key,stats=v,hash=sha(f)))
   models[task]=b
  dest.extend([f,r])
  stamp('model',task,receipts[task]['rows'],round(time.time()-t,2))
 del data;gc.collect()
 for k in evaluate:
  d=inputs(k,mode)
  v=infer(models,d,mode,53 if probe else None)
  order=np.array([8,7,1,31,39,8,0,0,2]);subset={k:x[order]for k,x in d.items()}
  check=infer(models,subset,mode,block=3)
  np.testing.assert_array_equal(v[order],check)
  if not probe:
   f=forecast_path(mode,k)
   save(f,origin=d['origin'],ids=d['ids'],unique=d['unique'],scores=v,heads=np.asarray(HEADS))
   dest.append(f)
  stamp('forecast',k,v.shape,round(time.time()-t,2))
  del d;gc.collect()
 if not probe:
  done(name,dest,program=program,cut=cut,training=tr,evaluate=evaluate,mode=mode,heads=receipts,features=features,
   seed=1583281,seconds=time.time()-t,duplicate_and_partition=True,lightgbm=lgb.__version__)
def main_fit():
 p=argparse.ArgumentParser();p.add_argument('--slot',type=int,default=SLOT);p.add_argument('--probe',action='store_true')
 p.add_argument('--group',choices=['old','mix','first'],default='mix')
 a=p.parse_args()
 table={'old':['direct'],'first':['primary'],'mix':[x for x in MODES if x not in ('direct','primary')]}
 mode=table[a.group][(a.slot-1)//2];cut=['back','late'][(a.slot-1)%2]
 if a.probe:mode='open_both'if a.group=='mix'else mode
 train_cut(mode,cut,a.probe)
if __name__=='__main__':main_fit()
