"""Inference conditioned on other nested rows, with optional reference-only spectral coordinates."""
from tab_runtime18 import *
from scipy.special import logit
from threadpoolctl import threadpool_limits
import gc,argparse
LAYOUT=('balanced','local','intrinsic','combined','scrambled')
def strict_uv(X,basis):
 # basis consists exclusively of unseen-query-independent landmark rows.
 # Each coordinate is a dot product followed by a deterministic projection.
 gram=basis.T@basis
 val,vec=np.linalg.eigh(gram.astype('d'))
 top=vec[:,-12:][:,::-1]
 top*=np.where(top[np.abs(top).argmax(0),np.arange(top.shape[1])]<0,-1.,1.)
 return X@top
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-8)
def geometry(views,ref,test,seed):
 # Matrix order here is entity ID. Project each molecule or protein alone.
 # Centering, scaling, anchor selection and eigenvectors use reference only.
 train=np.unique(ref);rng=np.random.default_rng(seed)
 anchors=rng.choice(train,min(96,len(train)),replace=False)
 use,inv=np.unique(np.r_[ref,test],return_inverse=True)
 lookup=np.searchsorted(use,train);pivot=np.searchsorted(use,anchors);fields=[];quality=[]
 for z,kind in views:
  x=np.nan_to_num(z[use].astype('f'),nan=0.,neginf=0.,posinf=0.)
  if kind=='binary':
   a=x@x[pivot].T;size=x.sum(1)
   g=a/np.maximum(size[:,None]+size[pivot]-a,1.)
   extra=np.log1p(size)
  else:
   mu=x[lookup].mean(0,dtype='d').astype('f')
   sd=x[lookup].std(0,dtype='d').astype('f')
   v=((x-mu)/np.maximum(sd,1.e-5)).clip(-4.,4.)
   extra=np.linalg.norm(v,axis=1)
   t=unit(v)
   g=t@t[pivot].T
  quality.append(extra)
  c=g-g[lookup].mean(0,dtype='d').astype('f')
  fields.append(c/max(float(np.std(c[lookup])),1.e-6))
 combined=np.hstack(fields)
 uv=strict_uv(combined,combined[lookup])
 x=np.column_stack([uv,*quality]).astype('f')
 assert np.isfinite(x).all()
 return x[inv.ravel()],anchors
def heading(dataset):
 a=read(HOME/(dataset+'.npz'),'properties','bits','esm','ph','graph')
 def fp(i):return (np.unpackbits(a['bits'][:,i],axis=1),'binary')
 return ([(a['properties'],'continuous'),fp(0),fp(3),(a['graph'][:,1],'continuous')],
  [(a['ph'],'continuous'),(a['esm'][:,0],'continuous'),(a['esm'][:,1],'continuous')])
def feature(d,z,r,q,seed,verify=False):
 values=[];meta={}
 for j,key in enumerate(('drug','t')):
  row=z[key]
  a,piv=geometry(d[j],row[r],row[q],seed+3091*j)
  assert not np.intersect1d(piv,row[q]).size
  if verify:
   b,chk=geometry(d[j],row[r],row[q[:1]],seed+3091*j)
   assert np.array_equal(piv,chk)
   np.testing.assert_allclose(a[len(r)],b[-1],atol=2.e-4,rtol=5.e-5)
  values.append(a);meta[key]=piv.tolist()
 return np.column_stack(values),meta
def finger(p):
 return {k:sha(ROOT/k)for k in ('tab_runtime18.py','tab_resources18.py','tab_context18.py',
   'split18.py','TABULAR_PLAN.md','manifest.json','nested_inputs.json')}|{'pinned':BUNDLE,'spec':p}
def cell(z,i,r,q,v,x,raw,seed,out,config):
 n=len(r)
 weights,landmarks=feature(raw,z,r,q,seed+2001*i,verify=(i==0))
 episode=seed+7009*i+37
 bag=picked(z,r,config['small'],episode)
 full=picked(z,r,config['large'],episode)
 shuf=np.random.default_rng(episode+1008).permutation(bag)
 y=z['y'][r].astype('i4')
 assert len(y)==n and set(np.unique(v))==set(range(9))
 estimates={};runtime={};peaks={}
 checks=0
 for method in LAYOUT:
  start=time.time()
  if method=='combined':src=np.column_stack((x,weights))
  elif method=='intrinsic':src=weights
  else:src=x
  light=method in ('balanced','scrambled','intrinsic')
  pool=bag if light else full
  labels=y[shuf]if method=='scrambled'else y[pool]
  assert not np.intersect1d(r[pool],q).size
  if method in ('balanced','scrambled'):assert np.array_equal(np.bincount(y[bag]),np.bincount(labels))
  estimator=fit(src[pool],labels,episode,config['votes'],cache=True)
  vtest=src[n:]
  pred=infer(estimator,vtest)
  if i%4==0:
   repeated=np.asarray([5,0,2,1,5,len(q)-1,11,0,7])
   diff=np.max(abs(pred[repeated]-infer(estimator,vtest[repeated])))
   if i==0:diff=max(diff,float(abs(pred[1]-infer(estimator,vtest[1:2])[0])))
   peaks[method]=float(diff);checks+=len(repeated)+int(i==0)
   assert diff<.0002,(diff,method)
  estimates[method]=logit(np.clip(pred,.0001,.9999))
  runtime[method]=time.time()-start
  stamp('inference',i,method,len(pool),len(q),round(runtime[method],2))
  del estimator;gc.collect()
 target=out/(str(i)+'.npz')
 series=np.column_stack(list(estimates.values()))
 assert series.shape==(len(q),len(LAYOUT)) and np.isfinite(series).all()
 info=dict(runtime=runtime,parity=peaks,checks=checks,landmarks=landmarks,seed=episode)
 save(target,methods=np.array(LAYOUT),prediction=series,order=q,small=r[bag],large=r[full],
    negative_labels_from=r[shuf],train=r,meta=np.asarray(json.dumps(info)))
 return target,info
def run(slot,partition,config):
 assert SCOPE=='publication'and not LOCAL
 name,seed=choose(slot);_,env=setup()
 trials=config['partitions']
 assert 0<=partition<trials
 proof=finger(config)
 tag=f'cross_tab_{name}_{seed}_{partition}'
 if (J/(tag+'.json')).exists():
  assert verified(tag)['signature']==proof;return
 raw=heading(name);files=[];notes=[];t=time.time()
 path=O/'crossed/context'/name/str(seed)
 with threadpool_limits(limits=TH):
  for z,source,old,i,r,q,inner,x,names in data(name,seed):
   if i%trials!=partition:continue
   marker=f'{tag}_cell{i}'
   if (J/(marker+'.json')).exists():
    m=verified(marker);assert m['signature']==proof
    record=m['info'];f=path/(str(i)+'.npz')
   else:
    f,record=cell(z,i,r,q,inner,x,raw,seed,path,config)
    done(marker,[f],signature=proof,source=source,nested=old,dependencies=env,info=record)
   a=read(f,'train','order','small','large')
   assert np.array_equal(a['train'],r)and np.array_equal(a['order'],q)
   for key in ('small','large'):exclude(z,a[key],q)
   files.append(f);notes.append(dict(fold=i,calls=record['checks'],seconds=sum(record['runtime'].values())))
 assert len(files)==len(range(partition,16,trials))
 done(tag,files,source=source,nested=old,signature=proof,data=name,seed=seed,fields=names.tolist(),
   folds=notes,seconds=time.time()-t)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--slot',type=int,default=SLOT)
 p.add_argument('--partitions',type=int,choices=(1,2,4,8),default=2)
 p.add_argument('--small',type=int,default=1536)
 p.add_argument('--large',type=int,default=8192)
 p.add_argument('--votes',type=int,default=2)
 args=p.parse_args()
 run(1+(args.slot-1)//args.partitions,(args.slot-1)%args.partitions,
   {k:v for k,v in vars(args).items()if k!='slot'})
