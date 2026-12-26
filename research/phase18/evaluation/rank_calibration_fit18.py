"""Development calibration from supported co-assays only, one challenge at a time.

The direct learner has no access to unsupported observations. An unreported
alternative invests no weight in the measured sign learner. Recorded-event
likelihoods use the entire supplied population, with known sampling weights.
Each outer fold omits every linked chemistry and publication component of the
assessed queries. The historical ligand bank was frozen separately.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
import numpy as np
HERE=Path(__file__).resolve().parent
SPEC=HERE/'rank_calibration.json'
ASSET='8b878acebaf9666431e756445f8dbf0025044a4b2fc52fac17b6cfc3ad4bc556'
NAMES=('prot0','family1')
if (HERE.parent/'engine/known18.py').is_file():sys.path.insert(0,str(HERE.parent/'engine'))
import known18
def signed(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def text(root):return json.loads(Path(root).read_text(encoding='utf8'))
def store(path,d):
 path.parent.mkdir(exist_ok=True,parents=True)
 if path.exists():
  if text(path)!=d:raise ValueError('Existing receipt differs '+str(path))
  return
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(d,indent=1,sort_keys=True,allow_nan=False)+'\n',encoding='utf8',newline='\n')
 tmp.replace(path)
def emit(path,values):
 path.parent.mkdir(exist_ok=True,parents=True)
 if path.exists():
  with np.load(path)as f:
   assert set(f)==set(values)
   for k,v in values.items():np.testing.assert_array_equal(f[k],v)
  return signed(path)
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb')as f:np.savez_compressed(f,**values)
 tmp.replace(path)
 return signed(path)
def read(f,h):
 assert signed(f)==h,str(f)
 with np.load(f,allow_pickle=False)as o:return {k:o[k]for k in o}
def library():
 if os.name=='nt':sys.path.append(str(Path.home()/'Documents/Ballester-runtime/aigis/phase11/2026-12-12/lib'))
 import lightgbm as lgb
 assert lgb.__version__.startswith('4.6.')
 return lgb
class Inputs:
 def __init__(self,panel,local=False):
  assert panel in NAMES and signed(SPEC)==ASSET
  master=text(SPEC)
  assert signed(known18.__file__)==master['known']
  self.source=master['panels'][panel]
  self.panel=panel
  self.local=local
  self.root=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'if local else Path(os.environ['RUN'])/'workstation'
  self.out=self.root/'evaluation/calibration_probe'if local else self.root.parent/'publication/results/rank_calibration'/panel
  self.book=self.read('history')
  assert str(self.book['source'])==self.source['source']and str(self.book['axis'])==self.source['axis']
  self.known=self.book['known'];self.fold=self.book['fold']
  assert self.known.shape==(20429,)and self.known.dtype==bool
  self.n=len(self.fold);assert self.n==self.source['count']
  assert np.bincount(self.fold).tolist()==self.source['folds']
 def read(self,key):
  assert key in ('history','direct','evaluation','exposed')
  return read(self.root/f'evaluation/rank_calibration/{self.panel}/{key}.npz',self.source['local'][key])
 def raw(self,suffix):
  k='publication/results/'+suffix
  assert not self.local
  return read(self.root.parent/k,self.source['raw'][k])
 def direct(self,short=False):
  o=self.source['seats']
  k='publication/results/admission/chem_'+self.panel+'.npz'
  z=read(self.root/k,o[k])
  assert str(z['source'])==self.source['source']and str(z['axis'])==self.source['axis']
  rows=0;bank={}
  for path in sorted(u for u in o if '/seats/'in u):
   x=read(self.root/path,o[path])
   n=len(x['ids']);ids=slice(rows,rows+n)
   assert np.array_equal(x['preserve_full_high_both'],self.book['prior'][ids])or np.array_equal(
    self.known[x['preserve_full_high_both']],self.known[self.book['prior'][ids]])
   assert self.known[x['ids'][:,:12]].all() and not self.known[x['ids'][:,12:]].any()
   q=known18.known_bank(x,z['ids'][ids],z['features'][ids])
   if not rows:
    bank=dict(columns=q['names'])
    for key in ('ids','valid','x'):bank[key]=np.empty((self.n,*q[key].shape[1:]),'f2'if key=='x'else q[key].dtype)
   assert q['names']==bank['columns']
   for key in ('ids','valid','x'):bank[key][ids]=q[key]
   rows+=n
   if short and rows>=3800:break
  if short:
   for key in ('ids','valid','x'):bank[key]=bank[key][:rows]
  else:assert rows==self.n
  key=self.read('direct');q,t,y=map(key.get,('q','t','y'))
  assert self.known[t].all() and len(t)==self.source['direct_examples'] and int(y.sum())==self.source['positive']
  assert np.isin(y,[0,1]).all() and len(np.unique(q.astype('i8')*20429+t))==len(t)
  valid=bank['valid'];assert self.known[bank['ids'][valid]].all()
  mask=q<rows
  labels=np.full(valid.shape,-1,'i1')
  q,t,y=q[mask],t[mask],y[mask]
  i,j=np.nonzero((bank['ids'][q]==t[:,None])&valid[q])
  assert len(i)==len(np.unique(i))
  labels[q[i],j]=y[i]
  return bank,labels
def tree(task,x,y,w,names,seed,threads,out,preview=False):
 lgb=library()
 sign=task=='sign'
 params=dict(objective='binary',learning_rate=.060,num_leaves=12 if sign else 27,max_depth=8,
             lambda_l2=5. if sign else 9.,lambda_l1=.30,min_data_in_leaf=24 if sign else 65,feature_fraction=.85,
             bagging_fraction=.95,bagging_freq=3,seed=seed,max_bin=91,num_threads=threads,
             deterministic=True,force_col_wise=True,verbosity=-1)
 steps=3 if preview else (109 if sign else 160)
 assert set(np.unique(y))=={0,1}and np.isfinite(w).all()and w.min()>0
 tree=lgb.train(params,lgb.Dataset(x,label=y,weight=w,feature_name=names),num_boost_round=steps)
 probe=tree.predict(x[:67],num_threads=1,raw_score=True)
 if not preview:
  f=out/(task+'.txt');f.parent.mkdir(exist_ok=True,parents=True)
  data=tree.model_to_string().encode('utf8')
  if f.exists():assert f.read_bytes()==data
  else:
   tmp=f.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(f)
  tree=lgb.Booster(model_file=str(f))
  np.testing.assert_array_equal(tree.predict(x[:67],num_threads=1,raw_score=True),probe)
 return tree,dict(parameters=params,steps=steps,trees=tree.num_trees(),count=len(y),positive=int(y.sum()),
     sign=sign,model=None if preview else signed(f),probe=stamp(probe))
def direct_fit(reader,threads=4,smoke=False):
 bank,y=reader.direct(smoke)
 valid=bank['valid'];ids=bank['ids'];x=bank['x'];n,k=ids.shape
 fold=reader.fold[:n];heads=('report','sign','recovery');outputs=np.full((*ids.shape,3),np.nan,'f')
 assert np.isfinite(x[valid,:18]).all()
 stats={}
 for j in range(5):
  train=(fold!=j)[:,None]&valid
  test=(fold==j)[:,None]&valid
  if smoke and (not test.any()or len(np.unique(y[train&(y>=0)]))<2):continue
  assert not (train&test).any()
  rank=valid.cumsum(1)
  certain=(y>=0)|(rank<=3)
  sample=certain|(np.random.default_rng(710871+j).random(valid.shape,dtype='f')<.16)
  selected=train&sample
  assert selected[train&(y>=0)].all()
  weights=np.where(certain,1.,1./.16).astype('f')
  folder=reader.out/'models'/str(j)
  info=dict(fold=j,training=int(train.any(1).sum()),test=int(test.any(1).sum()),measured=int((train&(y>=0)).sum()),
    selected=int(selected.sum()),mask=stamp(np.packbits(selected.ravel())),code=signed(Path(__file__)),source=ASSET)
  name=folder/'receipt.json';data=folder/'direct.npz'
  if not smoke and name.exists():
   prior=text(name)
   assert prior['input']==info
   for h in heads:assert signed(folder/(h+'.txt'))==prior['heads'][h]['model']
   outputs[test]=read(data,prior['scores'])['o']
   stats[str(j)]=signed(name)
   continue
  score=np.empty((int(test.sum()),3),'f')
  history={}
  print('direct',reader.panel,info,flush=True)
  for z,h in enumerate(heads):
   use=(train&(y>=0))if h=='sign'else selected
   target=(y[use]>=0 if h=='report'else y[use]==1).astype('i1')
   if h=='sign':assert np.all(weights[use]==1.)
   model,history[h]=tree(h,x[use].astype('f'),target,weights[use],bank['columns'],510627+7*j+z,threads,folder,smoke)
   score[:,z]=model.predict(x[test].astype('f'),num_threads=threads,raw_score=True)
   assert np.isfinite(score[:,z]).all()
  outputs[test]=score
  if smoke:
   print('smoke',len(y),score.shape,np.bincount(target),flush=True)
   return
  digest=emit(data,dict(o=score))
  store(name,dict(input=info,heads=history,columns=bank['columns'],scores=digest))
  stats[str(j)]=signed(name)
 assert not smoke and np.array_equal(np.isfinite(outputs).all(2),valid)
 return ids,outputs,stats
if __name__=='__main__':
 for panel in NAMES:direct_fit(Inputs(panel,True),2,True)
