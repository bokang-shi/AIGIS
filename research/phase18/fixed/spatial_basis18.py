"""Training-only geometry projection and orthogonal graph residuals.

The only eligibility checks are conformer success and structural validity.
Every weight in this transform is estimated on the same sample of historical
identity groups for all arms. Protein and response fields are never read.
"""
from spatial_views18 import *
from contextlib import nullcontext
KEYS=VIEWS+('innovation','rearranged')
C=256
TRAIN=65536
STATS=MODELS/'spatial'
INDEX=STATS/'axes.npz'
QUALITY=STATS/'transform.npz'
LABEL='spatial_basis'
VECTORS={name:STATS/(name+'.npy')for name in KEYS}
def pieces(slot):
 r=REPORT/f'spatial_views_{slot}.json';j=json.loads(r.read_text())
 p=REPORT/f'spatial_build_{slot}.json'
 config,key=registration(slot)
 assert json.loads(p.read_text())['key']==key and j['parent']==sha(p)
 assert j['labels']==0 and tuple(j['views'])==VIEWS and j['kernel']['source']==sha(CPP)and j['worker']==sha(HERE/'spatial_views18.py')
 raw,meta=targets(slot)
 assert sha(raw)==j['matrix']and sha(meta)==j['files'][meta.name]
 values=read(meta);x=np.load(raw,mmap_mode='r')
 assert x.shape==tuple(j['shape'])==(len(values['address']),len(VIEWS),DIM)
 return x,values,sha(r)
def standard(x):
 return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-9)
def eigen(x,size):
 mean=x.mean(0,dtype='d').astype('f')
 z=x-mean
 cov=(z.T@z).astype('d')/len(x)
 e,rotation=np.linalg.eigh(cov)
 assert e.min()>-1.e-6
 e=e.clip(0.);ridge=.13*e.mean()
 selected=np.arange(len(e)-1,len(e)-size-1,-1)
 v=rotation[:,selected]
 signs=np.sign(v[np.abs(v).argmax(0),np.arange(len(selected))]);v*=signs
 w=v*(e[selected]+ridge)**(-.31)
 assert np.isfinite(w).all()
 d=dict(mean=mean,projection=w.astype('f'),lambda_=np.array(ridge),eigenvalues=e[selected],
    variance=np.array(e[selected].sum()/e.sum()))
 return d,standard(z@d['projection'])
def conditional(a,b):
 # Innovation is what remains after the actual graph geometry has made
 # the strongest regularized linear prediction allowed by the fit roster.
 xx=a.T@a;lambda_=np.trace(xx)/len(xx)*.045
 coeff=np.linalg.solve(xx.astype('d')+lambda_*np.eye(len(xx)),(a.T@b).astype('d')).astype('f')
 residual=b-a@coeff
 explained=1.-np.sum(residual.astype('d')**2)/np.sum(b.astype('d')**2)
 return dict(slope=coeff,regularization=np.asarray(lambda_),explained=np.array(explained))
def fit(vectors,size=C):
 models={};proof={}
 ref=None
 for j,key in enumerate(VIEWS):
  x=vectors[:,j].astype('f')
  params,u=eigen(x,size);models[key]=params
  proof[key]=float(params['variance'])
  if key=='graph':ref=u
  if key in ('ensemble','matched'):
   name='innovation'if key=='ensemble'else'rearranged'
   models[name]=conditional(ref,u);proof[name]=float(models[name]['explained'])
 return models,proof
def apply(models,v):
 values={}
 for j,k in enumerate(VIEWS):
  m=models[k]
  values[k]=standard((v[:,j].astype('f')-m['mean'])@m['projection'])
 for name,key in [('innovation','ensemble'),('rearranged','matched')]:
  values[name]=standard(values[key]-values['graph']@models[name]['slope'])
 assert all(np.isfinite(x).all()for x in values.values())
 return values
def roster(ids,groups):
 p=ids[ids<H]
 assert len(np.unique(ids))==len(ids)
 # Pick at most one molecule for each historical alias. A different
 # representative for the same identity cannot upweight the covariance.
 u,index=np.unique(groups[p],return_index=True)
 rng=np.random.default_rng(SEED+119)
 selected=rng.choice(p[index],TRAIN,replace=False)
 assert len(np.unique(groups[selected]))==TRAIN
 return np.sort(selected)
def create():
 assert ON_CX3
 t=time.time()
 pieces0=[pieces(slot)for slot in range(PARTS)]
 card=[p[2]for p in pieces0];files=records();del files
 groups=read(FILES/'series_wide.npz','identity_group')['identity_group']
 assert len(groups)==H and np.unique(groups).size==450639
 ids=np.concatenate([p[1]['address']for p in pieces0])
 order=np.argsort(ids,kind='stable');labels=ids[order]
 assert np.all(np.diff(labels)>0)and len(labels)<SIZE and (labels<H).sum()>.85*H
 train=roster(labels,groups)
 training=np.empty((TRAIN,len(VIEWS),DIM),'f2');counts=np.zeros(TRAIN,'i1')
 for item,entry,_ in pieces0:
  live=np.nonzero(np.isin(entry['address'],train))[0]
  p=np.searchsorted(train,entry['address'][live])
  training[p]=item[live];counts[p]+=1
 assert np.all(counts==1)and np.isfinite(training).all()
 assert (train<H).all()
 log('views and chemistry verified',len(labels),round(time.time()-t,1))
 params,outcome=fit(training)
 files0=compressed(QUALITY,**{k+'_'+name:v for k,r in params.items()for name,v in r.items()})
 check=read(files0)
 sensor={k:{name:check[k+'_'+name]for name in params[k]}for k in params}
 probe=apply(sensor,training[:68]);rerun=apply(params,training[:68][::-1])
 for key in KEYS:np.testing.assert_allclose(probe[key],rerun[key][::-1],atol=1.e-5)
 del training;gc.collect()
 log('projectors',outcome,round(time.time()-t,1))
 rows=np.full(SIZE,-1,'i4');rows[labels]=np.arange(len(labels),dtype='i4')
 fields={key:np.concatenate([z[key]for _,z,_ in pieces0])[order]for key in ('count','atoms','summary','perturb')}
 meta=compressed(INDEX,**fields,ids=labels,train=train,historical_groups=groups)
 temps={k:file.with_suffix('.partial.npy')for k,file in VECTORS.items()}
 embeddings={k:np.lib.format.open_memmap(path,mode='w+',dtype='f2',shape=(len(labels),C))for k,path in temps.items()}
 check=np.zeros(len(labels),'i1')
 for step,(v,d,_)in enumerate(pieces0):
  for first in range(0,len(v),2048):
   sl=slice(first,min(first+2048,len(v)))
   select=rows[d['address'][sl]]
   assert select.min()>=0
   x=apply(params,v[sl]);check[select]+=1
   for name,b in x.items():embeddings[name][select]=b.astype('f2')
  log('embedded',step+1,round(time.time()-t,2))
 assert (check==1).all()
 for b in embeddings.values():b.flush()
 del b,embeddings;gc.collect()
 outputs=[]
 for name,path in VECTORS.items():
  temps[name].replace(path)
  x=np.load(path,mmap_mode='r')
  np.testing.assert_allclose(x[rows[train[:68]]].astype('f'),probe[name],rtol=.001,atol=2.e-5)
  for i in range(0,len(x),16384):
   v=x[i:i+16384].astype('f')
   assert np.isfinite(v).all()
   np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.,rtol=.0008)
  outputs.append(path)
 done(LABEL,[files0,meta,*outputs],pca=outcome,training=len(train),donors=int((labels<H).sum()),
  queries=int((labels>=H).sum()),model=sha(Path(__file__)),source=card,views=KEYS,dimensions=C,
  means='Fraction of input variance retained for four geometry projections and fraction of projected second moment explained by graph for both residuals.',
  inputs=SOURCES,labels=0,seconds=time.time()-t)
 log('signed geometry projections',len(labels),round(time.time()-t,2))
def verify_basis(*keys):
 file=REPORT/(LABEL+'.json')
 receipt=json.loads(file.read_text())
 assert receipt['model']==sha(Path(__file__))and receipt['inputs']==SOURCES and receipt['labels']==0
 assert tuple(receipt['views'])==KEYS and receipt['dimensions']==C and receipt['training']==TRAIN
 for f in (INDEX,QUALITY,*(VECTORS[k]for k in keys)):assert receipt['files'][f.name]==sha(f)
 z=read(INDEX)
 assert np.all(np.diff(z['ids'])>0)and np.all(z['train']<H)and np.unique(z['historical_groups'][z['train']]).size==TRAIN
 return z,sha(file)
def trial():
 assert not ON_CX3
 _,k=registration(0);z=read(CACHE/k[:16]/'0.npz')
 z=subset(z,z['status']==1)
 f,_=binary();features,_=evaluate(f,z)
 rng=np.random.default_rng(333)
 # Small synthetic projection for linear-algebra and ordering checks.
 x=np.repeat(features[:,:,:96],10,axis=0)+rng.normal(0.,.01,(10*len(features),len(VIEWS),96))
 x=x.astype('f2');p,proof=fit(x[:120],size=32)
 current=apply(p,x)
 for index in (np.arange(5),np.array([9,1,3,1]),np.array([1])):
  alternative=apply(p,x[index])
  for key,vals in current.items():
   np.testing.assert_allclose(alternative[key],vals[index],atol=1.e-5)
 print('verified projections',proof)
if __name__=='__main__':
 with threadpool_limits(limits=THREADS):trial()if '--fixture'in sys.argv else create()
