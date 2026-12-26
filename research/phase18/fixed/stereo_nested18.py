"""Matched structural conditioning of the 72 historical slots and blind extras.

No future labels enter the molecular graph network. The same eligible
receptors, query addresses and assignment masks apply to every treatment.
The two restricted heads suppress downstream inputs only.
"""
from series_bridge18 import *
import alias_nested18 as native
import stereo_attach18 as operator
COLUMNS=native.COLUMNS
FULL=tuple(range(len(operator.VARS)))
NO_PEER=tuple(i for i,k in enumerate(operator.VARS)if not k.startswith('peer'))
NO_DOSE=tuple(i for i,k in enumerate(operator.VARS)if k not in ('grade','relative','preference'))
MODES={
 'base':(),
 'graph':((0,FULL),),
 'geometry':((1,FULL),),
 'permuted':((2,FULL),),
 'combined':((0,FULL),(1,FULL)),
 'null':((0,FULL),(2,FULL)),
 'no_peer':((1,NO_PEER),),
 'no_dose':((1,NO_DOSE),)}
STEM='stereo_nested_'
POSITIONS=72+operator.EXTRA
SOURCES=('bench','features','series_bridge18','alias_nested18','motif_attach18','stereo_nested18','stereo_attach18',
         'stereo_train18','stereo_net18','stereo_pack18','stereo_truth18','motif_model18','motif_teacher18')
COMMON=('original_position','chemical_history','active_history','weak_history','prior_signed','prior_report','prior_active','valid_geometry')
def columns0(mode):
 out=[]
 for j,indices in MODES[mode]:
  for field in indices:out.append(operator.MODELS0[j]+'_'+operator.VARS[field])
  for field in (0,1,2,3,4):
   if field not in indices:continue
   out.append(operator.MODELS0[j]+'_contrast_'+operator.VARS[field])
 return tuple(out)
FAMILIES={mode:columns0(mode)for mode in MODES}
def registration():
 record=json.loads(operator.LOG.read_text());cfg=record['configuration']
 assert cfg['labels']==0 and cfg['scope']=='original_only'
 assert all(record['files'][p.name]==sha(p)for p in (operator.SUPP,operator.RAW))
 assert cfg['file']==sha(HERE/'stereo_attach18.py')and cfg['extractor']==sha(HERE/'motif_attach18.py')and cfg['addresses']==operator.PINS[operator.FILE.name]
 assert cfg['extra']==operator.EXTRA and tuple(cfg['features'])==operator.VARS
 assert cfg['models']==[sha(operator.field.paths(name)[3])for name in operator.MODELS0]
 assert cfg['matrix']==sha(operator.MATRIX)
 x=np.load(operator.MATRIX,mmap_mode='r')
 assert x.shape==tuple(cfg['shape'])==(N,operator.SIZE,len(operator.MODELS0),len(operator.VARS))
 z=operator.native();z.update(read(operator.SUPP))
 assert z['support'].shape==(TGT,2)and z['extra'].shape==(N,operator.EXTRA)
 prior=np.zeros((TGT,len(z['prior'])),'f');prior[z['axis']]=z['prior'].T;z['prior']=prior
 validate(z['extra'],z['eligible'],pad=True)
 assert z['present'].sum()==17651 and np.all((z['extra']>=0)==z['present'][:,None])
 roster=read(BANK/'bank_later.npz','fold','ok')
 np.testing.assert_array_equal(z['eligible'],roster['ok']);z['fold']=roster['fold']
 return z,x
def expand(ids,z,k):
 rev=z['reverse'][:,k]
 np.testing.assert_array_equal(np.where(rev>=0,take(z['packed'],rev),-1),ids)
 extra=z['extra'];n=len(ids)
 pos=np.empty((n,POSITIONS),'i2');pos[:,:72]=rev;pos[:,72:]=np.arange(operator.NATIVE,operator.SIZE)
 expanded=np.column_stack((ids,extra))
 for first in range(0,n,480):
  sl=slice(first,min(first+480,n))
  dup=(ids[sl,:,None]==extra[sl,None,:]).any(1)
  expanded[sl,72:]=np.where(dup,-1,extra[sl])
 pos[expanded<0]=-1
 validate(expanded,z['eligible'],pad=True)
 assert np.all((pos>=0)==(expanded>=0))
 return expanded,pos
def prepare(z,k):
 data=load_native(k)
 ids,pos=expand(data['ids'],z,k)
 y=native.target(ids,z['fold'],k)
 np.testing.assert_array_equal(data['y'],y[:,:72])
 assert not y[data['te']].any()
 names=data['names']
 data.update(idx=pos,ids=ids,y=y,names=list(COLUMNS),x=data['x'][:,:,[names.index(t)for t in COLUMNS]])
 return data
def gather(data,z,matrix,q,j,mode):
 cols=list(COLUMNS)+list(COMMON)+list(FAMILIES[mode])
 assert len(set(cols))==len(cols)
 top=np.argmax(np.where(data['ids'][:,:72]>=0,data['x'][:,:,COLUMNS.index('order')],-np.inf),axis=1)
 pos=data['idx'][np.arange(len(top)),top]
 assert np.all(pos>=0)
 n=len(COLUMNS)
 x=np.empty((len(q),len(cols)),'f')
 for first in range(0,len(q),12000):
  sl=slice(first,min(first+12000,len(q)));i=q[sl];h=j[sl]
  t=data['ids'][i,h];lookup=data['idx'][i,h]
  assert np.all(t>=0)and np.all(lookup>=0)
  old=h<72
  x[sl,:n]=np.where(old[:,None],data['x'][i,np.minimum(h,71)],0.)
  counts=z['support'][t]
  x[sl,n:n+len(COMMON)]=np.column_stack((old,np.log1p(counts.sum(1)),np.log1p(counts),z['prior'][t][:,[2,0,1]],z['present'][i]))
  if not MODES[mode]:continue
  y=matrix[i,lookup].astype('f');firstx=matrix[i,pos[i]].astype('f')
  cursor=n+len(COMMON)
  for model,exposed in MODES[mode]:
   keep=[h for h in range(5)if h in exposed]
   block=np.column_stack((y[:,model][:,exposed],y[:,model][:,keep]-firstx[:,model][:,keep]))
   block[~z['present'][i]]=0.
   width=block.shape[1];x[sl,cursor:cursor+width]=block;cursor+=width
  assert cursor==len(cols)
 assert np.isfinite(x).all()
 return x,cols
def train(k):
 assert ON_CX3 and 0<=k<4
 start=time.time();z,x=registration();data=prepare(z,k)
 selected=native.sample0(data)
 q,j=selected['q'],selected['j']
 te=data['te'];ii,jj=np.where(data['ids'][te]>=0)
 seed=SEED0+8011*k
 cfg=dict(outer=k,inputs=sha(operator.LOG),bank=sha(BANK/'bank_later.npz'),sources=data['sources'],
   code={name:sha(HERE/(name+'.py'))for name in SOURCES},features=FAMILIES,order=list(FAMILIES),
   objectives=list(OBJECTIVES),seed=seed,training=digest(np.column_stack((q,j))),target=digest(selected['target']),
   training_groups=digest(np.unique(data['groups'][q])),held_groups=digest(np.unique(data['groups'][te])),
   ids=digest(data['ids']),samples=len(q),original_queries=len(te),held_labels=0,external_placements=int((jj>=72).sum()),
   new_active=int(((selected['target']==1)&(j>=72)).sum()),new_weak=int(((selected['target']==-1)&(j>=72)).sum()),
   lgb=str(lgb.__version__))
 stamp=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 path=operator.DIR/f'fit_{k}.npz';dest=operator.MODEL/'admission'/str(k)
 scores={};files=[]
 for mode in FAMILIES:
  trainx,cols=gather(data,z,x,q,j,mode)
  testx,tags=gather(data,z,x,te[ii],jj,mode)
  assert cols==tags
  checks=np.array([1,22,len(ii)-1,2,1],dtype='i4')
  small,_=gather(data,z,x,te[ii[checks]],jj[checks],mode)
  np.testing.assert_array_equal(small,testx[checks])
  out=np.zeros((len(te),POSITIONS,len(OBJECTIVES)),'f2')
  log('calibrating structural roles',k,mode,trainx.shape,testx.shape,round(time.time()-start,1))
  for slot,objective in enumerate(OBJECTIVES):
   model,p=fit_one(mode,objective,trainx,cols,selected,seed,dest,stamp)
   raw=model.predict(testx,raw_score=True,num_threads=THREADS)
   out[ii,jj,slot]=raw
   np.testing.assert_allclose(model.predict(small,raw_score=True,num_threads=THREADS),raw[checks],atol=1.e-10)
   files.extend(p);del model;gc.collect()
  assert np.isfinite(out).all()
  scores[mode]=out
  del trainx,testx;gc.collect()
 output=compressed(path,q=te,ids=data['ids'][te],heads=np.array(OBJECTIVES),**scores)
 done(STEM+str(k),[output,*files],configuration=cfg,signature=stamp,seconds=time.time()-start)
 log('verified structural role transfer',k,sha(output))
def fixture():
 assert not ON_CX3
 rng=np.random.default_rng(81341);n=113
 z=operator.native()
 z['packed']=z['packed'][:n];z['reverse']=z['reverse'][:n]
 z['extra']=np.stack([rng.choice(np.flatnonzero(z['eligible']),operator.EXTRA,replace=False)for _ in range(n)]).astype('i2')
 z['support']=rng.integers(0,50,(TGT,2));z['prior']=rng.random((TGT,6));z['present']=rng.random(n)>.09;z['extra'][~z['present']]=-1
 v=rng.normal(size=(n,operator.SIZE,len(operator.MODELS0),len(operator.VARS))).astype('f2')
 for k in range(4):
  rev=z['reverse'][:,k]
  native0=np.where(rev>=0,take(z['packed'],rev),-1)
  ids,idx=expand(native0,z,k)
  np.testing.assert_array_equal(ids,np.where(idx>=0,take(np.column_stack((z['packed'],z['extra'])),idx),-1))
 y=np.zeros_like(ids,'i1');y[::2,1]=1;y[::3,4]=-1;y[-24:]=0;y[ids<0]=0
 data=dict(ids=ids,idx=idx,x=rng.normal(size=(n,72,len(COLUMNS))).astype('f2'),te=np.arange(n-24,n),groups=np.arange(n),y=y)
 sel=native.sample0(data);q,j=sel['q'],sel['j']
 for mode in FAMILIES:
  x,names=gather(data,z,v,q,j,mode)
  sample=np.array([1,7,6,11,5,1]);small,tags=gather(data,z,v,q[sample],j[sample],mode)
  np.testing.assert_array_equal(x[sample],small)
  for objective in OBJECTIVES:
   m,_=fit_one(mode,objective,x,names,sel,722,operator.CACHE/'trial','trial',trial=True)
   np.testing.assert_allclose(m.predict(small,raw_score=True,num_threads=THREADS),m.predict(x,raw_score=True,num_threads=THREADS)[sample],atol=1.e-10)
  print('verified',mode,x.shape)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else train(SLOT-1)

