"""Nested calibration of bond, conformer and matched-control evidence.

Full historical signed chemistry is restricted to the original development
question. Every outer role is held out of all calibration targets and native
feature generation. No reporter panel or other measured-only file is opened.
"""
from series_bridge18 import *
import alias_nested18 as native
import spatial_attach18 as structure
V=structure
FAMILIES={
 'base':(),
 'graph':('graph',),
 'first':('first',),
 'ensemble':('ensemble',),
 'matched':('matched',),
 'combined':('graph','ensemble'),
 'null':('graph','matched'),
 'innovation':('graph','innovation'),
 'exchange':('graph','rearranged'),
 'complete':('graph','ensemble','innovation')}
POSITIONS=72+V.EXTRA
STEM='spatial_fit_'
COLUMNS=native.COLUMNS
SOURCES=('bench','features','series_bridge18','alias_nested18','spatial_nested18','spatial_attach18')
def registration():
 record=json.loads(V.TRACE.read_text());cfg=record['configuration']
 assert record['labels']==0 and record['files'][V.MERGE.name]==sha(V.MERGE)
 assert cfg['matrix']==sha(V.VALUES)and cfg['base']==V.ADDRESS_PIN
 assert cfg['code']==sha(HERE/'spatial_attach18.py')and cfg['new']==V.EXTRA and tuple(cfg['roles'])==V.KEYS
 z=V.rig();z.update(read(V.MERGE))
 assert tuple(z['keys'])==V.KEYS and tuple(z['receiver_fields'])==V.NAMES
 z['fold']=read(BANK/'bank_later.npz','fold')['fold']
 x=np.load(V.VALUES,mmap_mode='r')
 assert x.shape==tuple(cfg['shape'])==(N,V.WIDTH,len(V.KEYS),2,len(V.NAMES))
 assert z['extra'].shape==(N,V.EXTRA)and np.all((z['extra']>=0)==z['present'][:,None])
 assert z['support'].shape==(TGT,2)
 validate(z['extra'],z['eligible'],pad=True)
 return z,x
def expand(ids,z,k):
 rev=z['reverse'][:,k]
 np.testing.assert_array_equal(np.where(rev>=0,take(z['packed'],rev),-1),ids)
 extra=z['extra'];n=len(ids)
 positions=np.zeros((n,POSITIONS),'i2')
 positions[:,:72]=rev;positions[:,72:]=np.arange(V.PRIMARY,V.WIDTH)
 expanded=np.column_stack((ids,extra))
 for start in range(0,n,500):
  sl=slice(start,min(start+500,n))
  duplicated=(extra[sl,:,None]==ids[sl,None,:]).any(2)
  expanded[sl,72:]=np.where(duplicated,-1,extra[sl])
 positions[expanded<0]=-1
 assert np.all((expanded>=0)==(positions>=0))
 validate(expanded,z['eligible'],pad=True)
 return expanded,positions
def prepare(z,k):
 data=load_native(k)
 expanded,index=expand(data['ids'],z,k)
 y=native.target(expanded,z['fold'],k)
 np.testing.assert_array_equal(y[:,:72],data['y'])
 assert not y[data['te']].any()
 names=data['names']
 data.update(x=data['x'][:,:,[names.index(s)for s in COLUMNS]],names=list(COLUMNS),ids=expanded,idx=index,y=y)
 return data
COMMON=('native_slot','valid_shape','atoms','active_coverage_count','weak_coverage_count','active_coverage','weak_coverage')
SIGN=('peak','three','density','tail','concentration','deficit','spread')
CONTRAST=('contrast','density_gap','tail_gap','specificity','balance','difference','source_gap','anchor',
 'anchor_pressure','best_match','scale','mass','effective')
def layout(mode):
 return list(COLUMNS)+list(COMMON)+[key+'_'+item for key in FAMILIES[mode]for item in
    (tuple(prefix+'_'+name for prefix in ('active','weak')for name in SIGN)+CONTRAST)]
def geometry(v,context,anchor,supported):
 peak,width,mass,effective=np.moveaxis(context,-1,0)
 peak=peak[:,:,None];width=width[:,:,None].clip(.04)
 mx,third,dens,tail=np.moveaxis(v,-1,0)
 ok=supported[:,None,:]>0
 d=np.where(ok,((mx-peak)/width).clip(-24.,0.),-24.)
 details=[mx,third,dens,tail,(mx-third).clip(0),d,(mx-third)/width]
 # A zero feature with absent support is accompanied by the coverage flag.
 details=np.stack(details,axis=-1).reshape(len(v),v.shape[1],-1)
 contrast=np.where(ok.all(-1),d[:,:,0]-d[:,:,1],0.)
 gap=dens[:,:,0]-dens[:,:,1]
 additional=tail[:,:,0]-tail[:,:,1]
 prior=(.76*mx[:,:,0]+.24*third[:,:,0]-peak[:,:,0])/width[:,:,0]
 ratio=np.where(ok[:,:,1],np.logaddexp(0.,-3.*contrast),0.)
 score=2.04*prior+.22*dens[:,:,0]+.10*tail[:,:,0]-.41*ratio
 score=np.where(ok[:,:,0],score.clip(-32.,12.),-32.)
 differ=score-score[:,:1]
 anchor0=(mx[:,:,0]-anchor[:,:,0,0])/width[:,:,0]
 extra=np.stack((contrast,gap,additional,ratio,score,differ,anchor0,anchor[:,:,0,0],anchor[:,:,0,2],
      peak[:,:,0],width[:,:,0],np.log1p(mass),np.log1p(effective)),axis=2)
 return np.concatenate((details,extra),axis=2).reshape(len(v),-1)
def gather(data,z,matrix,q,j,mode):
 name=layout(mode)
 assert len(set(name))==len(name)
 keys=FAMILIES[mode]
 select=[V.KEYS.index(k)for k in keys]
 m=len(q);n=len(COLUMNS)
 top=np.argmax(np.where(data['ids'][:,:72]>=0,data['x'][:,:,COLUMNS.index('order')],-np.inf),axis=1)
 pos=data['idx'][np.arange(len(top)),top]
 assert (pos>=0).all()
 values=np.empty((m,len(name)),'f')
 for first in range(0,m,12768):
  sl=slice(first,min(first+12768,m))
  i=q[sl];h=j[sl];target=data['ids'][i,h];address=data['idx'][i,h]
  valid=z['present'][i]
  assert (target>=0).all()and (address>=0).all()
  old=h<72
  values[sl,:n]=np.where(old[:,None],data['x'][i,np.minimum(71,h)],0.)
  support=z['support'][target]
  values[sl,n:n+len(COMMON)]=np.column_stack((old,valid,z['physical'][i,1],np.log1p(support),support>0))
  if not select:continue
  v=matrix[i,address][:,select].astype('f')
  anchor=matrix[i,pos[i]][:,select].astype('f')
  ctx=z['context'][i][:,select].astype('f')
  extra=geometry(v,ctx,anchor,support)
  values[sl,n+len(COMMON):]=np.where(valid[:,None],extra,0.)
 assert np.isfinite(values).all()
 return values,name
def worker(k):
 assert ON_CX3 and 0<=k<4
 start=time.time();z,x=registration()
 data=prepare(z,k)
 selected=native.sample0(data)
 q,j=selected['q'],selected['j']
 te=data['te'];ii,jj=np.where(data['ids'][te]>=0)
 seed=SEED0+8011*k
 config=dict(outer=k,inputs=sha(V.TRACE),bank=sha(BANK/'bank_later.npz'),sources=data['sources'],
   code={name:sha(HERE/(name+'.py'))for name in SOURCES},
   features=FAMILIES,order=list(FAMILIES),objectives=list(OBJECTIVES),seed=seed,
   training=digest(np.column_stack((q,j))),target=digest(selected['target']),
   training_groups=digest(np.unique(data['groups'][q])),held_groups=digest(np.unique(data['groups'][te])),
   ids=digest(data['ids']),samples=len(q),original_queries=len(te),eligible_queries=int(z['present'][te].sum()),
   held_labels=0,external_placements=int((jj>=72).sum()),new_active=int(((selected['target']==1)&(j>=72)).sum()),
   new_weak=int(((selected['target']==-1)&(j>=72)).sum()),lgb=str(lgb.__version__))
 digest0=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
 path=V.FULL/f'fit_{k}.npz';dest=V.STATS/'admission'/str(k)
 scores={};files=[]
 for mode in FAMILIES:
  trainx,columns=gather(data,z,x,q,j,mode)
  testx,tags=gather(data,z,x,te[ii],jj,mode)
  assert columns==tags
  checks=np.array([1,22,len(ii)-1,2,1],dtype='i4')
  small,_=gather(data,z,x,te[ii[checks]],jj[checks],mode)
  np.testing.assert_array_equal(small,testx[checks])
  out=np.zeros((len(te),POSITIONS,len(OBJECTIVES)),'f2')
  log('independent calibration',mode,trainx.shape,testx.shape,round(time.time()-start,1))
  for slot,objective in enumerate(OBJECTIVES):
   model,p=fit_one(mode,objective,trainx,columns,selected,seed,dest,digest0)
   y=model.predict(testx,raw_score=True,num_threads=THREADS)
   out[ii,jj,slot]=y
   np.testing.assert_allclose(model.predict(small,raw_score=True,num_threads=THREADS),y[checks],atol=1.e-10)
   files.extend(p);del model;gc.collect()
  assert np.isfinite(out).all()
  scores[mode]=out
  del trainx,testx;gc.collect()
 output=compressed(path,q=te,ids=data['ids'][te],heads=np.array(OBJECTIVES),**scores)
 done(STEM+str(k),[output,*files],configuration=config,signature=digest0,seconds=time.time()-start)
 log('verified spatial fit',k,sha(output))
def fixture():
 assert not ON_CX3
 n=126;rng=np.random.default_rng(811342)
 ids=np.stack([rng.choice(TGT,V.WIDTH,replace=False)for i in range(n)]).astype('i2')
 ids[::2,101]=ids[::2,11];ids[1::2,17]=-1;ids[10,V.PRIMARY:]=-1
 reverse=np.repeat(np.broadcast_to(np.arange(72),(n,1,72)),4,axis=1).astype('i2')
 reverse[1::2,:,17]=-1
 z=dict(packed=ids[:,:V.PRIMARY],reverse=reverse,eligible=np.ones(TGT,bool),support=rng.integers(0,15,(TGT,2)),
   extra=ids[:,V.PRIMARY:],context=rng.random((n,len(V.KEYS),len(V.CUES))).astype('f'),
   physical=rng.random((n,7)).astype('f'),present=(ids[:,V.PRIMARY]>=0))
 positions,idx=expand(ids[:,:72],z,0)
 assert (positions[::2,74]<0).all()and (positions[1::2,17]<0).all()and (positions[10,72:]<0).all()
 y=np.zeros_like(positions,'i1');y[::2,1]=1;y[::3,4]=-1;y[-24:]=0
 data=dict(ids=positions,idx=idx,x=rng.normal(size=(n,72,len(COLUMNS))).astype('f2'),te=np.arange(n-24,n),groups=np.arange(n),y=y)
 matrix=rng.random((n,V.WIDTH,len(V.KEYS),2,len(V.NAMES))).astype('f2')
 sel=native.sample0(data);q,j=sel['q'],sel['j']
 for mode in FAMILIES:
  x,names=gather(data,z,matrix,q,j,mode)
  ix=np.array([1,7,6,11,5,1])
  small,tags=gather(data,z,matrix,q[ix],j[ix],mode)
  np.testing.assert_array_equal(x[ix],small)
  assert not x[q==10,len(COLUMNS)+len(COMMON):].any()
  for objective in OBJECTIVES:
   m,_=fit_one(mode,objective,x,names,sel,722,V.CACHE/'models','trial',trial=True)
   np.testing.assert_allclose(m.predict(small,raw_score=True,num_threads=THREADS),m.predict(x,raw_score=True,num_threads=THREADS)[ix],atol=1.e-10)
  print('validated',mode,x.shape)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else worker(SLOT-1)
