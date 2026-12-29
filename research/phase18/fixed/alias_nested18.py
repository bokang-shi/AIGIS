"""Nested transfer of reconciled evidence and sparse local chemistry.

The training labels and each native molecular feature exclude the held fold.
Cross-fit candidate addresses are verified before each fit. New proposals
cannot depend on any fold's native slate, except for exact duplicate removal
after nomination. Every arm uses the same training sample, seed and targets.
"""
from series_bridge18 import *
from features import NATIVE
import alias_votes18 as archive
A=archive
COLUMNS=tuple(dict.fromkeys(list(NATIVE)+['record','initial','first','sort','attention_implied','state_implied','adjust_implied']))
MODES=('base','annotated','sham','projected','rotated')
SIZE=72+A.NN
STEM='alias_fit_'
RELEVANT=('features','bench','series_bridge18','alias_votes18','alias_projection18','alias_nested18')
def verification():
 desc=json.loads(A.RECORD.read_text())
 cfg=desc['configuration']
 assert desc['key']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 assert desc['held_labels']==0 and cfg['code']==sha(HERE/'alias_votes18.py')and cfg['projection']==sha(A.PREVIOUS)
 assert cfg['registration']==sha(A.FILE)==A.PINS[A.FILE.name]and desc['files'][A.WFILE.name]==sha(A.WFILE)
 assert cfg['positions']==A.NN and cfg['variants']==list(A.ARMS)and cfg['features']==list(A.FIELDS)
 assert cfg['context']==list(A.CONTEXT)and desc['matrix']==sha(A.EMAT)
 x=np.load(A.EMAT,mmap_mode='r')
 assert x.shape==tuple(desc['shape'])==(N,99+A.NN,len(A.ARMS),len(A.FIELDS))and x.dtype==np.float16
 z=read(A.WFILE,'support','extra','context')
 z.update(read(A.FILE,'packed','reverse','eligible'))
 ref=read(BANK/'bank_later.npz','fold','ok')
 np.testing.assert_array_equal(z['eligible'],ref['ok'])
 validate(z['extra'],z['eligible'],pad=True)
 assert z['extra'].shape==(N,A.NN)and z['context'].shape==(N,len(A.ARMS),len(A.CONTEXT))
 z['fold']=ref['fold']
 return z,x
def positions(original,z,k):
 rev=z['reverse'][:,k]
 np.testing.assert_array_equal(np.where(rev>=0,take(z['packed'],rev),-1),original)
 extra=z['extra']
 ids=np.empty((len(original),SIZE),'i2');ids[:,:72]=original
 idx=np.empty_like(ids);idx[:,:72]=rev
 idx[:,72:]=np.arange(99,99+A.NN)
 for start in range(0,len(original),512):
  s=slice(start,start+512)
  exists=(extra[s,:,None]==original[s,None,:]).any(2)
  ids[s,72:]=np.where(exists,-1,extra[s])
 idx[ids<0]=-1
 validate(ids,z['eligible'],pad=True)
 assert (idx>=0).sum()==(ids>=0).sum()
 return ids,idx
def target(ids,fold,k):
 outcome=np.zeros(ids.shape,'i1')
 keys=np.where(ids>=0,np.arange(len(ids),dtype='i8')[:,None]*TGT+ids,-1)
 for key,sign in [('pos',1),('neg',-1)]:
  value=read(BANK/'bank_later.npz',key)[key]
  value=np.sort(value[fold[value//TGT]!=k])
  assert not np.any(fold[value//TGT]==k)
  idx=np.searchsorted(value,keys).clip(max=len(value)-1)
  match=value[idx]==keys
  assert not outcome[match].any()
  outcome[match]=sign
 assert not outcome[fold==k].any()and not outcome[ids<0].any()
 return outcome
def package(k,z):
 data=load_native(k)
 original=data['ids'];names=data['names']
 ids,idx=positions(original,z,k)
 y=target(ids,z['fold'],k)
 np.testing.assert_array_equal(y[:,:72],data['y'])
 np.testing.assert_array_equal(np.flatnonzero(z['fold']==k),data['te'])
 data.update(x=data['x'][:,:,[names.index(i)for i in COLUMNS]],y=y,ids=ids,idx=idx,names=list(COLUMNS))
 return data
def sample0(data):
 ids=data['ids'];valid=ids>=0
 held=np.zeros(len(ids),bool);held[data['te']]=True
 hard=data['y']!=0
 for term in ('order','mol_cut'):
  values=data['x'][:,:,COLUMNS.index(term)].astype('f')
  order=np.argsort(-np.where(valid[:,:72],values,-1.e6),axis=1,kind='stable')[:,:8]
  hard[np.arange(len(ids))[:,None],order]=True
 hard[:,72:80]=True
 rand=np.random.default_rng(SEED0+141).random(ids.shape,dtype=np.float32)
 q,j=np.where((hard|(rand<.054))&valid&~held[:,None])
 assert not np.intersect1d(q,data['te']).size
 assert not np.intersect1d(data['groups'][q],data['groups'][data['te']]).size
 weights=np.where(hard[q,j],1.,1/.054).astype('f');weights/=weights.mean()
 return dict(q=q,j=j,target=data['y'][q,j],weight=weights)
def layout(mode):
 assert mode in MODES
 fields=list(A.BASE_FIELDS)
 if mode!='base':fields+=list(A.FAKE if mode=='sham'else A.REAL)
 keys=['similarity','radial']
 if mode=='projected':keys+=['projection','volume']
 elif mode=='rotated':keys+=['rotation','permuted']
 return keys,fields
def gather(data,z,matrix,q,j,mode):
 keys,fields=layout(mode)
 units=np.asarray([A.ARMS.index(t)for t in keys])
 select=np.asarray([A.FIELDS.index(t)for t in fields])
 extra=['nominal_anchor','nominal_gap','evidence_gain','observed_balance']
 if mode!='base':extra+=['correction','corrected_anchor','corrected_gap','conflict_shift']
 names=list(COLUMNS)+['native_slot','log_historical']
 names.extend(arm+'_'+s for arm in keys for s in fields+list(A.CONTEXT)+extra)
 assert len(set(names))==len(names)
 top=np.argmax(np.where(data['ids'][:,:72]>=0,data['x'][:,:,COLUMNS.index('order')],-np.inf),axis=1)
 pos=data['idx'][np.arange(len(top)),top]
 assert (pos>=0).all()
 n=len(q);length=len(COLUMNS)
 values=np.empty((n,len(names)),'f')
 for start in range(0,n,24576):
  s=slice(start,start+24576)
  ii=q[s];jj=j[s];address=data['idx'][ii,jj];t=data['ids'][ii,jj]
  assert (address>=0).all()and (t>=0).all()
  origin=jj<72
  values[s,:length]=np.where(origin[:,None],data['x'][ii,np.minimum(jj,71)],0.)
  values[s,length]=origin
  values[s,length+1]=np.log1p(z['support'][t])
  channels=matrix[ii,address][:,units][:,:,select].astype('f')
  anchor=matrix[ii,pos[ii]][:,units][:,:,select].astype('f')
  context=z['context'][ii][:,units]
  nominal=channels[:,:,0];top0=anchor[:,:,0]
  addition=[top0,nominal-top0,nominal-nominal[:,1:2],channels[:,:,1]-channels[:,:,2]]
  if mode!='base':
   corrected=channels[:,:,-1];base=anchor[:,:,-1]
   addition.extend((corrected-nominal,base,corrected-base,channels[:,:,-3]-channels[:,:,-2]))
  block=np.concatenate((channels,context,np.stack(addition,axis=2)),axis=2)
  values[s,length+2:]=block.reshape(len(ii),-1)
 assert np.isfinite(values).all()
 return values,names
def worker(k):
 assert ON_CX3 and k in range(4)
 tic=time.time();z,matrix=verification();data=package(k,z)
 train=sample0(data);q,j=train['q'],train['j']
 te=data['te'];ii,jj=np.where(data['ids'][te]>=0)
 seed=SEED0+k*8011
 details=dict(outer=k,bank=sha(BANK/'bank_later.npz'),native=data['sources'],held_labels=0,source=sha(A.RECORD),
    workers={name:sha(HERE/(name+'.py'))for name in RELEVANT},modes=list(MODES),heads=list(OBJECTIVES),
    entries=len(q),test=len(te),sample=digest(np.column_stack((q,j))),labels=digest(train['target']),
    groups=digest(np.unique(data['groups'][q])),held=digest(np.unique(data['groups'][te])),
    ids=digest(data['ids']),extra=int((jj>=72).sum()),extra_measured=int(((j>=72)&(train['target']!=0)).sum()),
    extra_active=int(((j>=72)&(train['target']==1)).sum()),seed=seed,lightgbm=lgb.__version__)
 signature=hashlib.sha256(json.dumps(details,sort_keys=True).encode()).hexdigest()
 folder=MODELS/'breadth/concordance'/str(k)
 path=A.WHERE/f'fit_{k}.npz'
 files=[];scores={}
 for mode in MODES:
  trainx,names=gather(data,z,matrix,q,j,mode)
  valx,keys=gather(data,z,matrix,te[ii],jj,mode)
  assert keys==names
  check=np.array([3,4,0,3,5])
  small,_=gather(data,z,matrix,te[ii[check]],jj[check],mode)
  np.testing.assert_array_equal(small,valx[check])
  out=np.zeros((len(te),SIZE,len(OBJECTIVES)),'f2')
  log('preparing',mode,trainx.shape,valx.shape,'seconds',round(time.time()-tic,1))
  for m,task in enumerate(OBJECTIVES):
   head,artifacts=fit_one(mode,task,trainx,names,train,seed,folder,signature)
   v=head.predict(valx,raw_score=True,num_threads=THREADS)
   np.testing.assert_allclose(head.predict(small,raw_score=True,num_threads=THREADS),v[check],atol=1.e-10)
   out[ii,jj,m]=v
   files.extend(artifacts)
   del head;gc.collect()
   log('validated model',mode,task,round(time.time()-tic,1))
  assert np.isfinite(out).all()
  scores[mode]=out
  del trainx,valx;gc.collect()
 output=compressed(path,ids=data['ids'][te],q=te,heads=np.array(OBJECTIVES),**scores)
 done(STEM+str(k),[output,*files],configuration=details,signature=signature,elapsed=round(time.time()-tic,1))
 log('verified',k,sha(output))
def fixture():
 assert not ON_CX3
 rng=np.random.default_rng(418313)
 n=96
 ids=np.stack([rng.choice(TGT,99+A.NN,replace=False)for i in range(n)]).astype('i2')
 ids[::2,101]=ids[::2,11]
 ids[1::2,20]=-1
 reverse=np.repeat(np.broadcast_to(np.arange(72),(n,1,72)),4,axis=1).astype('i2')
 reverse[1::2,:,20]=-1
 z=dict(packed=ids[:,:99],reverse=reverse,eligible=np.ones(TGT,bool),support=rng.integers(0,5000,TGT),
    extra=ids[:,99:],context=rng.random((n,len(A.ARMS),len(A.CONTEXT))).astype('f'))
 p,idx=positions(ids[:,:72],z,0)
 assert (p[::2,74]<0).all()and (p[1::2,20]<0).all()
 y=np.zeros(p.shape,'i1');y[::2,1]=1;y[::3,4]=-1;y[-24:]=0
 data=dict(ids=p,idx=idx,x=rng.normal(size=(n,72,len(COLUMNS))).astype('f2'),te=np.arange(n-24,n),groups=np.arange(n),y=y)
 matrix=rng.normal(size=(n,99+A.NN,len(A.ARMS),len(A.FIELDS))).astype('f2')
 train=sample0(data);q,j=train['q'],train['j'];sign='synthetic'
 for mode in MODES:
  x,names=gather(data,z,matrix,q,j,mode)
  sub=np.array([7,2,1,3,2])
  small,test=gather(data,z,matrix,q[sub],j[sub],mode)
  np.testing.assert_array_equal(x[sub],small)
  for name in OBJECTIVES:
   h,_=fit_one(mode,name,x,names,train,4183,A.TMP/'trials',sign,trial=True)
   np.testing.assert_allclose(h.predict(small,raw_score=True,num_threads=THREADS),h.predict(x,raw_score=True,num_threads=THREADS)[sub],atol=1.e-10)
  log('fixture',mode,x.shape)
if __name__=='__main__':
 if '--fixture'in sys.argv:fixture()
 else:worker(SLOT-1)
