"""Project the four original ligand banks for receptor-vs-receptor ranking.

The known signed C/P23 observations and the broader B/W association indicators
describe a retrospective development setting, never a dated external test.
No evaluation outcomes or incumbent candidate order enter these representations.
A categorical reporting preference is distinct from biological inactivity.
"""
from bench import *
from series_paths18 import digest,compressed
from alias_projection18 import FILE,MOLECULES,MEASURED,PINS,library,validate_inputs,NREF
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
import gc
AGREEMENT=(RUN/'inputs/fixed'if ON_CX3 else OUT/'breadth/concordance')/'agreement.npz'
PIN='bdda3ba1da090e653ec9669fd9d0237b1633a01e46458e72f6115a963a39705f'
SIBLING=OUT/'sibling';CACHE=(Path(os.environ['SCR'])/'fixed'if ON_CX3 else SIBLING/'trial')/'sibling'
STORE=MODELS/'sibling'
PROGRAM=STORE/'sibling_projection.npz';RECORD=REPORT/'sibling_projection.json'
VIEWS=('pca','report','scrambled','interaction')
CHANNELS=('report','association','quantitative_sign','selectivity','selectivity_null')
SPLIT=1095873;CELLS=2300601
WIDTH=160;K=12;SEED=3184013
def checked():
 assert sha(AGREEMENT)==PIN
 meta,query=validate_inputs()
 x=read(FILE,'alias','case','lig','t','eligible')
 raw=read(AGREEMENT,'index','lig','t','value')
 for key in ('lig','t'):np.testing.assert_array_equal(raw[key],x[key])
 np.testing.assert_array_equal(raw['value'],x['case'])
 alias=raw['index']
 assert len(alias)==NREF and np.array_equal(np.unique(alias),np.arange(SPLIT))
 np.testing.assert_array_equal(x['alias'],np.where(meta['representative']>=0,alias[meta['representative']],-1))
 ref=np.full(SPLIT,NREF,'i4')
 np.minimum.at(ref,alias,np.arange(NREF,dtype='i4'))
 assert np.array_equal(alias[ref],np.arange(SPLIT))
 return meta,query,x,alias,ref
def relative(study,alias,x):
 # A historical panel is the same original ligand, paper, and endpoint class.
 # It is not necessarily a single assay. Include only eligible receptors.
 use=x['eligible'][study['assay_t']]
 t,lig,doc,y,e=[study['assay_'+k][use]for k in 't lig doc y e'.split()]
 assert len(t)==841466 and doc.max()<30000 and doc.min()>=0 and np.isin(e,[0,1]).all()
 panel=(lig.astype('i8')*30000+doc)*2+e
 assert np.unique(panel*TGT+t).size==len(t)
 _,group,count=np.unique(panel,return_inverse=True,return_counts=True);group=group.ravel()
 mean=np.bincount(group,weights=y)/count
 order=np.argsort(group,kind='stable')
 random=np.random.default_rng(SEED+4).random(len(group))
 perm=np.empty_like(order);perm[order]=np.lexsort((random,group))
 assert np.array_equal(group,group[perm])
 assert np.array_equal(np.bincount(group,weights=y),np.bincount(group,weights=y[perm]))
 response=y-mean[group];sham=y[perm]-mean[group]
 weight=(count[group]>1)/np.sqrt(1.+count[group]/8.)
 assert (len(count),int((count>1).sum()),int((count[group]>1).sum()),int((abs(response)>0).sum()))==(557818,142188,425836,210148)
 registered=x['lig'].astype('i8')*TGT+x['t']
 coords=alias[lig].astype('i8')*TGT+t
 i=np.searchsorted(registered,coords)
 np.testing.assert_array_equal(registered[i],coords)
 assert np.all((x['case'][i]&(1<<(e*2+y)))!=0)
 norm=np.bincount(i,weights=weight,minlength=len(registered)).clip(min=1.)
 def agg(v):return np.bincount(i,weights=v*weight,minlength=len(registered))/norm
 info=dict(historical_events=len(y),panels=len(count),multitarget=int((count>1).sum()),
  eligible_events=int((count[group]>1).sum()),varying=int((abs(response)>0).sum()),
  reassigned=int((perm!=np.arange(len(group))).sum()),changed=int((y!=y[perm]).sum()),permutation=digest(perm.astype('i4')))
 return agg(response),agg(sham),info
def training(x,alias):
 study=read(MOLECULES,'assay_t','assay_lig','assay_doc','assay_y','assay_e')
 sibling,sham,meta=relative(study,alias,x)
 c=x['case'];j=x['lig'];t=x['t']
 assert len(c)==CELLS and np.all(np.diff(j.astype('i8')*TGT+t)>0)
 receptor=np.flatnonzero(x['eligible']).astype('i4');n=len(receptor)
 target=np.searchsorted(receptor,t).astype('i4')
 np.testing.assert_array_equal(receptor[target],t)
 cp=(c&3)|((c>>2)&3)
 other=(c>>5)&3;b=(c&16)>0
 clear=(cp==1)|(cp==2)
 w=(other==1)|(other==2)
 assert n==2117 and (clear|(cp==3)|(other==3)|b|w).all()
 degree=np.bincount(j,minlength=SPLIT)
 # We predict reporting preference. B is positive association evidence
 # with no known sign. Opposing labels attenuate confidence, never create
 # a synthetic weak record for either receptor.
 strength=np.where(clear,1.,np.where(w,.78,np.where(b,.48,.52)))
 weight=strength*(degree[j].astype('f')**-.38)
 occurrence=np.where(clear,cp==2,np.where(w,other==2,np.where(b,.65,.5)))
 sign=(cp==2).astype('f')-(cp==1).astype('f')
 y=np.column_stack((np.ones(len(c)),occurrence,sign,sibling,sham)).astype('f')
 assert y.shape==(CELLS,len(CHANNELS))and np.isfinite(y).all()and np.min(weight)>0
 return dict(lig=j,target=target,receptor=receptor,y=y,weight=weight.astype('f'),degree=degree.astype('i4')),meta
def angular(x):
 n=np.sqrt(np.einsum('ij,ij->i',x,x)).clip(min=1.e-8)
 return np.ascontiguousarray(x/n[:,None],dtype='f')
def statistics(x):
 sizes=np.bincount(x['target'],minlength=len(x['receptor']))
 scale=np.bincount(x['target'],weights=x['weight'],minlength=len(sizes))
 assert len(sizes)==len(x['receptor'])and sizes.min()>0
 weight=(x['weight']/scale[x['target']]).astype('f')
 index=(x['target'],x['lig'])
 w=sparse.csr_matrix((weight,index),shape=(len(sizes),len(x['degree'])))
 assert w.nnz==len(weight)and np.allclose(w.sum(1).A1,1.,atol=.0001)
 labels=np.column_stack([np.bincount(x['target'],weights=v*weight,minlength=len(sizes))for v in x['y'].T]).astype('f')
 return sizes,scale.astype('f'),labels,w
def rotate(group,seed):
 order=np.argsort(group,kind='stable')
 rnd=np.random.default_rng(seed).random(len(group))
 perm=np.arange(len(group),dtype='i4')
 permutation=np.lexsort((rnd,group))
 # Keep no fixed point except unavoidable singleton strata.
 starts=np.r_[0,np.flatnonzero(np.diff(group[order]))+1,len(order)]
 for left,right in zip(starts[:-1],starts[1:]):
  loc=permutation[left:right]
  if len(loc)>1:perm[loc]=np.roll(loc,1)
 assert np.array_equal(group[perm],group)and np.array_equal(np.sort(perm),np.arange(len(group)))
 return perm
def profiles(x):
 # Coordinates remain sparse in the 10,240-bit historical vocabulary.
 flat=x.reshape(len(x),-1)
 counts=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 lengths=np.empty(len(x),'i4');freq=np.zeros(flat.shape[1]*8,'i8')
 for i in range(0,len(x),4096):
  block=flat[i:i+4096];lengths[i:i+len(block)]=counts[block].sum(1)
  freq+=np.unpackbits(block,axis=1).sum(0,dtype='i8')
 assert lengths.min()>0 and lengths.sum()==freq.sum()
 return lengths,freq
def features(x,idf,lengths):
 ptr=np.r_[np.int64(0),np.cumsum(lengths,dtype='i8')]
 assert ptr[-1]<2**31
 ptr=ptr.astype('i4')
 n=len(x)
 indices=np.empty(ptr[-1],'i4');vals=np.empty(ptr[-1],'f')
 for first in range(0,n,4096):
  sl=slice(first,min(first+4096,n));u=x[sl]
  bits=np.unpackbits(u,axis=2).reshape(len(u),-1)
  row,col=np.nonzero(bits)
  pos=slice(ptr[first],ptr[sl.stop])
  assert pos.stop-pos.start==len(col)
  indices[pos]=col
  masses=np.bincount(row*5+col//2048,weights=idf[col]**2,minlength=len(u)*5)
  vals[pos]=idf[col]/np.sqrt(masses[row*5+col//2048].clip(min=1.e-8))
 z=sparse.csr_matrix((vals,indices,ptr),shape=(n,5*2048),copy=False)
 assert z.has_canonical_format
 return z
def role_directions(x,w,history,perm):
 # Permuting whole ligand profiles in the projector leaves every class label,
 # sign, source and measurement count unchanged in the downstream systems.
 x1=x
 def project(arm):
  matrix=w if arm is None else sparse.csr_matrix(((history['weight']*arm).astype('f'),
     (history['target'],history['lig'])),shape=w.shape)
  if arm is not None:
   den=np.bincount(history['target'],weights=history['weight'],minlength=w.shape[0]).clip(min=1.e-6)
   matrix=sparse.diags((1./den).astype('f'))@matrix
  if perm is not None:
   matrix=matrix.copy()
   matrix.indices=perm[matrix.indices]
   matrix.has_sorted_indices=False
   matrix.sort_indices()
  product=matrix@x1
  return product.toarray()if sparse.issparse(product)else product
 mean=project(None)
 active=project(history['y'][:,1])
 size=np.bincount(history['target'],minlength=w.shape[0])
 rate=np.bincount(history['target'],weights=history['weight']*history['y'][:,1],minlength=w.shape[0])
 rate/=np.bincount(history['target'],weights=history['weight'],minlength=w.shape[0])
 adjusted=(size/(size+30.))[:,None].astype('f')
 location=(mean-mean.mean(0))*adjusted
 residual=(active-mean*rate[:,None].astype('f'))*adjusted
 return np.ascontiguousarray(np.vstack((location,1.8*residual)),dtype='f')
def decompose(matrix,dim=WIDTH):
 _,values,vt=randomized_svd(matrix,n_components=dim,n_iter=4,n_oversamples=32,random_state=SEED)
 assert vt.shape==(dim,matrix.shape[1])and values[-1]>0.
 # Partial whitening is fitted to the training matrix only.
 basis=vt.T/(values+.09*np.median(values))**.40
 return np.ascontiguousarray(basis,'f'),values
def transform(x,q,basis):
 k=x@basis;mean=k.mean(0,dtype='d').astype('f')
 return angular(k-mean),angular(q@basis-mean),mean
def nonlinear(h,one,two):
 joint=(h@one)*(h@two)*np.float32(.92/np.sqrt(one.shape[1]))
 return np.column_stack((h,joint)).astype('f')
def choose(aliases,z,q,groups):
 # Reconstruct normalized five-view similarity from blind historical IDs.
 n=len(q);m=len(groups['receptor'])
 assert len(aliases)==n
 hist=sparse.csr_matrix((groups['weight']*(.32+.68*groups['y'][:,1]),(groups['lig'],groups['target'])),
             shape=(len(z),m))
 prior=np.asarray(hist.sum(0)).ravel()
 assert prior.max()>0
 count=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
 out=np.empty((n,K),'i2')
 votes=np.zeros((n,K),'f')
 for i in range(0,n,96):
  s=slice(i,min(i+96,n))
  ids=aliases[s];valid=ids>=0
  db=z[ids.clip(min=0)]
  unit=q[s,None]
  common=count[db&unit].sum(3,dtype='i4').astype('f')
  denom=count[db|unit].sum(3,dtype='i4').astype('f')
  sim=np.where(valid,(common/denom.clip(min=1.)).mean(2),-1.)
  gap=(sim.max(1,keepdims=True)-np.partition(sim,-32,axis=1)[:,-32:-31]).clip(.07,.45)
  weight=np.where(valid,np.exp(2.4*(sim-sim.max(1,keepdims=True))/gap),0.)
  row,col=np.where(valid)
  ballot=sparse.csr_matrix((weight[row,col],(row,ids[row,col])),shape=(len(ids),len(z)))
  value=(ballot@hist).toarray()
  # Training popularity only fills open positions after all positive votes.
  key=np.where(value>0.,value,-1.+.5*prior[None,:]/prior.max())
  idx=np.argsort(-key,axis=1,kind='stable')[:,:K]
  out[s]=idx
  val=take(value,idx)
  val=np.sqrt(val/val[:,:1].clip(min=1.e-8)+.0025)
  votes[s]=val/val.sum(1,keepdims=True)
 assert np.all(votes>0.)and np.allclose(votes.sum(1),1.)
 return out,votes

def systems(x,history,count,scale,outputs,w):
 # Each class has unit total evidence. Mean-centered second moments are
 # sufficient to reconstruct every regularized two-class contrast.
 n=len(count);d=x.shape[1];c=outputs.shape[1];assert w.shape==(n,len(x))
 center=(w@x).astype('f')
 cov=np.empty((n,d,d),'f')
 beta=np.empty((n,d,c),'f')
 order=np.argsort(history['target'],kind='stable')
 starts=np.r_[0,np.cumsum(count)]
 for t in range(n):
  sl=order[starts[t]:starts[t+1]]
  i=history['lig'][sl]
  weight=(history['weight'][sl]/scale[t]).astype('d')[:,None]
  offset=x[i].astype('d')-center[t]
  mult=offset*weight
  cov[t]=offset.T@mult
  dif=history['y'][sl].astype('d')-outputs[t]
  beta[t]=mult.T@dif
 assert np.isfinite(cov).all()and np.max(abs(beta[:,:,0]))<1.e-5
 beta[:,:,0]=0.
 return dict(mean=center,cov=cov,cross=beta)
def fit_nonlinear(h,q,w,history,fields):
 rng=np.random.default_rng(SEED+5)
 one,two=(rng.standard_normal((h.shape[1],640),dtype='f')for _ in range(2))
 projection=np.empty((len(h),h.shape[1]+one.shape[1]),'f')
 for first in range(0,len(h),4096):
  stop=min(first+4096,len(h))
  projection[first:stop]=nonlinear(h[first:stop],one,two)
 raw=role_directions(projection,w,history,None)
 basis,v=decompose(raw)
 x,test,mean=transform(projection,nonlinear(q,one,two),basis)
 fields.update(interaction_left=one,interaction_right=two,interaction_mu=mean,interaction_basis=basis,interaction_value=v)
 return x,test
def encode(q,params,view):
 lengths,_=profiles(q)
 a=features(q,params['idf'],lengths)
 key='report'if view=='interaction'else view
 h=angular(a@params[key+'_basis']-params[key+'_mu'])
 if view!='interaction':return h
 y=nonlinear(h,params['interaction_left'],params['interaction_right'])
 return angular(y@params['interaction_basis']-params['interaction_mu'])
def factory(matrix,query,history,perm,sample,keep):
 count,scale,outcomes,w=statistics(history)
 shapes={}
 def fit(x,q,name):
  data=systems(x,history,count,scale,outcomes,w)
  data['molecules']=q
  path=STORE/f'statistics_{name}.npz'
  put(path,**data)
  shapes[name]=sha(path)
  log('fitted pair sufficient statistics',name,path.stat().st_size)
  del data;gc.collect()
 for name in VIEWS[:3]:
  if name=='pca':raw=matrix[sample]
  else:raw=role_directions(matrix,w,history,None if name=='report'else perm)
  basis,val=decompose(raw)
  del raw;gc.collect()
  x,q,mean=transform(matrix,query,basis)
  keep[name+'_basis']=basis;keep[name+'_value']=val;keep[name+'_mu']=mean
  log('projected',name,x.shape,float(val[0]),float(val[-1]))
  fit(x,q,name)
  if name=='report':
   z,y=fit_nonlinear(x,q,w,history,keep)
   fit(z,y,'interaction')
   del z,y;gc.collect()
  del x,q;gc.collect()
 return shapes
def run():
 assert ON_CX3
 t=time.time()
 meta,query,x,alias,ref=checked()
 h,info=training(x,alias);count,scale,output,matrix=statistics(h)
 log('verified same-study observations',info)
 data=library(meta)
 z0=data[ref];del data;gc.collect()
 anchors,weights=choose(x['alias'],z0,query,h)
 ix=np.array([2,5,1020,11,2])
 for prior,replay in zip((anchors,weights),choose(x['alias'][ix],z0,query[ix],h),strict=True):
  np.testing.assert_allclose(prior[ix],replay,atol=1.e-6)
 log('assigned independent rivals',int(np.unique(anchors).size),round(time.time()-t,2))
 source=read(FILE,'flags')['flags']
 strata=np.floor(np.log2(h['degree'].clip(min=1))).astype('i4')+32*source.astype('i4')
 strata[h['degree']==0]=-1
 swap=rotate(strata,SEED+11)
 support_bin=np.floor(np.log2(count.clip(min=1))).astype('i4')*5+np.minimum(4,np.floor(5.*output[:,1]).astype('i4'))
 relabel=rotate(support_bin,SEED+49)
 length,hits=profiles(z0)
 ratio=(np.log((len(z0)+1.)/(hits+1.)).clip(.1,8.)**.44).astype('f')
 x0=features(z0,ratio,length);del z0;gc.collect()
 u=features(query,ratio,profiles(query)[0])
 example=np.random.default_rng(SEED).choice(SPLIT,size=131072,replace=False)
 log('encoded historical chemistry',x0.shape,x0.nnz,round(time.time()-t,2))
 keep=dict(receptor=h['receptor'],support=count,weight=scale,responses=output,idf=ratio,probes=anchors,
      intensity=weights,relabel=relabel,projection_shuffle=swap,training_sample=example.astype('i4'))
 with threadpool_limits(limits=THREADS,user_api='blas'):
  files=factory(x0,u,h,swap,example,keep)
 del x0,u,matrix;gc.collect()
 # The molecular projector includes no outcome information about
 # the scoring queries. Blind encodings and anchor predictions are retained.
 put(PROGRAM,**keep)
 checks={}
 for key in VIEWS:
  p=STORE/f'statistics_{key}.npz'
  test=encode(query[ix],keep,key)
  stored=read(p,'molecules')['molecules'][ix]
  np.testing.assert_allclose(test,stored,atol=8.e-5,rtol=.0004)
  checks[key]=float(np.max(abs(test-stored)))
  assert sha(p)==files[key]
 cfg=dict(source=sha(Path(__file__)),ingest=sha(HERE/'alias_projection18.py'),inputs=PINS,agreement=PIN,
     registered=info,arms=VIEWS,heads=CHANNELS,dimensions=WIDTH,eligible=len(count),rivals=K,queries=N,seed=SEED,
     role='original_only',development_outcomes=0,unique_profiles=SPLIT,cells=CELLS,
     shuffled_profiles=int((swap!=np.arange(len(swap))).sum()),
     relabeled_covariances=int((relabel!=np.arange(len(relabel))).sum()),test_max=checks)
 done(RECORD.stem,[PROGRAM,*[STORE/f'statistics_{k}.npz'for k in VIEWS]],configuration=cfg,seconds=time.time()-t)
 log('signed sibling operators ready',round(time.time()-t,1))
def load_statistics(view):
 assert view in VIEWS
 record=json.loads(RECORD.read_text());cfg=record['configuration']
 assert cfg['source']==sha(HERE/'sibling_project18.py')and cfg['inputs']==PINS and cfg['agreement']==PIN
 assert cfg['role']=='original_only'and cfg['development_outcomes']==0 and tuple(cfg['arms'])==VIEWS
 assert cfg['ingest']==sha(HERE/'alias_projection18.py')and tuple(cfg['heads'])==CHANNELS and cfg['dimensions']==WIDTH
 assert record['files'][PROGRAM.name]==sha(PROGRAM)
 other=STORE/f'statistics_{view}.npz';assert record['files'][other.name]==sha(other)
 data=read(PROGRAM,'receptor','support','weight','responses','probes','intensity','relabel');data.update(read(other))
 return data,sha(RECORD)
def fixture():
 rng=np.random.default_rng(SEED)
 n=770;r=126
 d=rng.integers(0,256,(n,5,256),dtype='u1')
 lengths,freq=profiles(d);idf=np.log((n+1.)/(freq+1.)).astype('f')
 x=features(d,idf,lengths)
 target=np.r_[np.arange(r),rng.integers(0,r,n-r)]
 lab=rng.normal(size=(n,len(CHANNELS))).astype('f');lab[:,0]=1.
 h=dict(target=target,receptor=np.arange(r),lig=np.arange(n),degree=np.ones(n,'i4'),weight=rng.random(n).astype('f')+.1,y=lab)
 size,scale,y,w=statistics(h)
 p=rotate(np.floor(np.log2(size)).astype('i4'),SEED)
 assert np.all(np.floor(np.log2(size))==np.floor(np.log2(size[p])))
 pair=role_directions(x,w,h,None)
 test=role_directions(x,w,h,rng.permutation(n).astype('i4'))
 assert np.any(abs(test-pair)>1.e-3)
 u,v=decompose(pair,dim=56)
 z,q,mu=transform(x,x[:6],u)
 check=systems(z,h,size,scale,y,w)
 np.testing.assert_allclose(q,z[:6],atol=2.e-6)
 a=rng.choice(n,(6,160));rivals,wt=choose(a,d,d[:6],h)
 assert rivals.shape==wt.shape==(6,K)
 selected=np.array([2,5,0,5])
 for b,c in zip((rivals,wt),choose(a[selected],d,d[selected],h),strict=True):
  np.testing.assert_array_equal(b[selected],c)
 keys={'idf':idf,'report_basis':u,'report_mu':mu}
 np.testing.assert_allclose(encode(d[:6],keys,'report'),q,atol=2.e-6)
 z0,f0=fit_nonlinear(z,q,w,h,keys)
 np.testing.assert_allclose(z0[:6],f0,atol=2.e-5)
 np.testing.assert_allclose(f0,encode(d[:6],keys,'interaction'),atol=2.e-5)
 print('verified TFIDF, response projector, zero-copy and shuffled, nonlinear and recipient shuffles',x.nnz)
def verify():
 assert not ON_CX3
 _,_,x,alias,_=checked()
 h,info=training(x,alias);count,scale,rates,_=statistics(h)
 print('same-study validation',info,len(count),count.min(),count.sum(),float(rates[:,1].mean()))
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 elif '--verify'in sys.argv:verify()
 else:run()

