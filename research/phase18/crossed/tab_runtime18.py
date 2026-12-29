"""Isolated offline classifier using the project-pinned checkpoint and wheels."""
from split18 import *
import zipfile,tempfile
from importlib.metadata import version
from tab_resources18 import CHECKPOINT,MODEL_SHA,WHEELS
BUNDLE='3b2ae6e6df34f84713425a32208c2eca2296269aeb1ede243e624c30ed41a7e7'
WEIGHTS=(R if LOCAL else R/'workstation')/'crossed/tab'
CACHE=None
def setup():
 global CACHE
 if CACHE:return CACHE
 assert sha(WEIGHTS/'pinned.json')==BUNDLE
 manifest=load(WEIGHTS/'pinned.json')
 assert sorted(x['sha256'] for x in manifest.values())==sorted([MODEL_SHA,*[s[1] for s in WHEELS.values()]])
 for k,d in manifest.items():
  assert (WEIGHTS/k).stat().st_size==d['bytes']and sha(WEIGHTS/k)==d['sha256']
 if LOCAL:
  folder=WEIGHTS/'py'
 else:
  folder=Path(tempfile.mkdtemp(prefix='tabular_',dir=os.environ['TMPDIR'])).resolve()
  for name in manifest:
   if not name.endswith('.whl'):continue
   with zipfile.ZipFile(WEIGHTS/name)as z:
    for s in z.namelist():assert (folder/s).resolve().is_relative_to(folder)
    z.extractall(folder)
 sys.path.insert(0,str(folder))
 os.environ['HF_HUB_OFFLINE']='1'
 os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
 import torch,tabicl
 from tabicl import TabICLClassifier
 assert Path(tabicl.__file__).resolve().is_relative_to(folder)
 torch.set_num_threads(TH)
 for k,(v,_)in WHEELS.items():assert version(k)==v,(k,version(k))
 info={k:version(k)for k in ('torch','numpy','scipy','scikit-learn','tabicl','psutil','einops','tokenizers')}
 stamp('libraries',info,TH)
 CACHE=TabICLClassifier,info
 return CACHE
def fit(x,y,seed,n_estimators=2,device='cpu',cache=False):
 Classifier,_=setup()
 assert x.ndim==2 and np.isfinite(x).all()and set(np.unique(y))=={0,1}and len(x)==len(y)
 model=Classifier(n_estimators=n_estimators,batch_size=1,n_jobs=TH,random_state=seed,
   device=device,model_path=WEIGHTS/CHECKPOINT,allow_auto_download=False,
   use_amp=False,use_fa3=False,offload_mode=False,kv_cache=cache)
 return model.fit(x,y)
def infer(model,x):
 v=model.predict_proba(x)
 assert v.shape==(len(x),2)and np.isfinite(v).all()and np.allclose(v.sum(1),1.,atol=1e-5)
 return v[:,1].astype(float)
def data(name,seed):
 z,s=inputs(name,seed,False)
 v,h=previous(name,seed)
 assert len(v['names'])==39 and len(set(v['names']))==39
 for i,r,q in cells(z,seed):
  inner=nested(z,v,i,r,q)
  key=f'{i//4}{i%4}'
  x=v['x'+key]
  assert x.shape==(len(r)+len(q),39)and np.isfinite(x).all()
  yield z,s,h,i,r,q,inner,x,v['names']
 v.close()
def picked(z,r,budget,seed):
 g=np.random.default_rng(seed)
 if budget>=len(r):return g.permutation(len(r))
 # Give diverse observed clusters a chance to enter without consulting signs.
 w=np.ones(len(r))
 for key in ['dc','tc']:
  _,j,c=np.unique(z[key][r],return_inverse=True,return_counts=True)
  w/=c[j.ravel()]**.30
 return g.choice(len(r),budget,p=w/w.sum(),replace=False)
def smoke(name,seed=18331,device='cpu'):
 import time
 t=time.time();_,env=setup()
 stamp('startup',round(time.time()-t,2))
 z,s,h,i,r,q,inner,x,labels=next(data(name,seed))
 t0=time.time();stamp('prepared',len(r),len(q),x.shape,round(t0-t,2))
 report=[]
 for n in [1536,len(r)]:
  a=picked(z,r,n,4612)
  model=fit(x[a],z['y'][r[a]].astype(int),3418,1,device)
  test=x[len(r):]
  t0=time.time()
  p=infer(model,test)
  stamp('full prediction',len(a),len(p),round(time.time()-t0,2))
  b=np.array([0,1,5,8,11,23,37,1,0])
  v=infer(model,test[b])
  diff=float(np.max(abs(v-p[b])))
  if n==1536:diff=max(diff,float(abs(infer(model,test[1:2])[0]-p[1])))
  stamp('perturbation',diff)
  assert diff<2e-4,diff
  report.append(dict(rows=n,max_error=diff,elapsed=time.time()-t0))
  del model
 if not LOCAL:
  import resource
  key='cross_tab_probe_'+name
  p=F/'crossed'/'tab_probe'/(name+'.json');write(p,dict(runtime=report,dependencies=env))
  done(key,[p],elapsed=time.time()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       asset=BUNDLE,archive=s,nested=h)
if __name__=='__main__':smoke(TAGS[SLOT-1])
