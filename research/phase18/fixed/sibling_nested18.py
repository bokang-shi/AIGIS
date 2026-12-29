"""Out-of-group paired reporting and selectivity calibration.

The native 72 addresses exclude each recipient and the assigned outer fold.
The 24 independent additions and every chemical pair score come from the
frozen historical banks. No chemistry group, family deficit, test frequency
or retained top-ten order enters these calibration models.
"""
from series_bridge18 import *
import alias_nested18 as native
import sibling_attach18 as operator
COLUMNS=native.COLUMNS
PRIMARY=('pca','report','interaction')
MODES={
 'base':((),'local',False),
 'pca':(('pca',),'local',False),
 'projection':(('report',),'local',False),
 'reassigned':(('scrambled',),'local',False),
 'nonlinear':(('interaction',),'local',False),
 'pooled':(PRIMARY,'global',False),
 'swapped':(PRIMARY,'swapped',False),
 'combined':(PRIMARY,'local',False),
 'sham':(PRIMARY,'local',True)}
FAMILIES={k:tuple(s)+(g,'sham'if r else'observed')for k,(s,g,r)in MODES.items()}
STEM='sibling_nested_'
COMMON=('original_position','exposure','effective','association_rate','sign_rate','opponent','opponent_rank',
  'voting_weight','opponent_peak','opponent_edge','opponent_count')
CONTRASTS=('report','activity','sign','panel','wins','leader_report','leader_activity',
   'residual','relative','report_gain','verified','baseline','comparison','baseline_activity','baseline_win')
POSITIONS=72+operator.EXTRA
SOURCES=('bench','features','series_bridge18','alias_nested18','sibling_project18','sibling_solver18','sibling_attach18','sibling_nested18')
def registration():
 record=json.loads(operator.TRACE.read_text());cfg=record['configuration']
 assert cfg['outcomes']==0 and cfg['scope']=='original_only'
 assert all(record['files'][p.name]==sha(p)for p in (operator.CANDIDATES,operator.RAW))
 assert cfg['code']==sha(HERE/'sibling_attach18.py')and cfg['molecule']==operator.PINS[operator.FILE.name]
 assert cfg['width']==operator.EXTRA and cfg['parent']==sha(operator.RECORD)
 assert tuple(cfg['views'])==operator.VIEWS and tuple(cfg['conditions'])==operator.GEOMETRY and tuple(cfg['fields'])==operator.VARIABLES
 assert cfg['features']==sha(operator.MATRIX)
 x=np.load(operator.MATRIX,mmap_mode='r')
 assert x.shape==tuple(cfg['shape'])==(N,operator.SIZE,len(operator.VIEWS),len(operator.GEOMETRY),len(operator.VARIABLES))
 z=operator.native();z.update(read(operator.CANDIDATES))
 assert z['support'].shape==(TGT,)and z['extra'].shape==(N,operator.EXTRA)
 validate(z['extra'],z['eligible']);validate(z['competitors'],z['eligible'])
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
def describe(mode):
 cols=list(COLUMNS)+list(COMMON)
 views,operator0,_=MODES[mode]
 for view in views:cols.extend(view+'_'+operator0+'_'+tag for tag in CONTRASTS)
 assert len(set(cols))==len(cols)
 return cols
def summaries(y,anchor,sham):
 m,a,t,s,u,v,b,h=np.moveaxis(y,-1,0)
 panel=u if sham else s
 mixed=.5*a+.20*m+.10*t+.20*(v-.5)
 selected=mixed+.26*panel
 other=anchor[:,:,1]
 values=(m,a,t,panel,v,b,h,a-m,selected,m-anchor[:,:,0],a-other,anchor[:,:,0],h-anchor[:,:,6],other,anchor[:,:,5])
 return np.stack(values,axis=-1).reshape(len(y),-1)
def gather(data,z,matrix,q,j,mode):
 cols=describe(mode);requested,geo,shuffle=MODES[mode]
 selected=[operator.VIEWS.index(key)for key in requested]
 metric=operator.GEOMETRY.index(geo)
 top=np.argmax(np.where(data['ids'][:,:72]>=0,data['x'][:,:,COLUMNS.index('order')],-np.inf),axis=1)
 pos=data['idx'][np.arange(len(top)),top]
 assert np.all(pos>=0)
 m=len(q);n=len(COLUMNS)
 x=np.empty((m,len(cols)),'f')
 for first in range(0,m,12000):
  sl=slice(first,min(first+12000,m));i=q[sl];h=j[sl]
  t=data['ids'][i,h];lookup=data['idx'][i,h]
  assert np.all(t>=0)and np.all(lookup>=0)
  old=h<72
  x[sl,:n]=np.where(old[:,None],data['x'][i,np.minimum(h,71)],0.)
  rivals=z['competitors'][i]==t[:,None];present=rivals.any(1)
  weight=z['opposition'][i]
  rank=np.where(present,1+rivals.argmax(1),0)
  x[sl,n:n+len(COMMON)]=np.column_stack((old,np.log1p(z['support'][t]),np.log1p(z['mass'][t]),
     z['rates'][t,1:3],present,rank,(weight*rivals).sum(1),weight[:,0],weight[:,-1],
     1./np.sum(weight*weight,1).clip(min=.01)))
  if not requested:continue
  y=matrix[i,lookup][:,selected,metric].astype('f')
  anchor=matrix[i,pos[i]][:,selected,metric].astype('f')
  x[sl,n+len(COMMON):]=summaries(y,anchor,shuffle)
 assert np.isfinite(x).all()
 return x,cols
def train(k):
 assert ON_CX3 and 0<=k<4
 start=time.time();z,x=registration();data=prepare(z,k)
 selected=native.sample0(data)
 q,j=selected['q'],selected['j']
 te=data['te'];ii,jj=np.where(data['ids'][te]>=0)
 seed=SEED0+8011*k
 cfg=dict(outer=k,inputs=sha(operator.TRACE),bank=sha(BANK/'bank_later.npz'),sources=data['sources'],
   code={name:sha(HERE/(name+'.py'))for name in SOURCES},features=FAMILIES,order=list(FAMILIES),
   objectives=list(OBJECTIVES),seed=seed,training=digest(np.column_stack((q,j))),target=digest(selected['target']),
   training_groups=digest(np.unique(data['groups'][q])),held_groups=digest(np.unique(data['groups'][te])),
   ids=digest(data['ids']),samples=len(q),original_queries=len(te),held_labels=0,external_placements=int((jj>=72).sum()),
   new_active=int(((selected['target']==1)&(j>=72)).sum()),new_weak=int(((selected['target']==-1)&(j>=72)).sum()),
   lgb=str(lgb.__version__))
 stamp=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
 path=operator.SIBLING/f'fit_{k}.npz';dest=operator.STORE/'admission'/str(k)
 scores={};files=[]
 for mode in FAMILIES:
  trainx,cols=gather(data,z,x,q,j,mode)
  testx,tags=gather(data,z,x,te[ii],jj,mode)
  assert cols==tags
  checks=np.array([1,22,len(ii)-1,2,1],dtype='i4')
  small,_=gather(data,z,x,te[ii[checks]],jj[checks],mode)
  np.testing.assert_array_equal(small,testx[checks])
  out=np.zeros((len(te),POSITIONS,len(OBJECTIVES)),'f2')
  log('calibrating paired receptors',k,mode,trainx.shape,testx.shape,round(time.time()-start,1))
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
 log('verified paired receptor transfer',k,sha(output))
def fixture():
 assert not ON_CX3
 rng=np.random.default_rng(81341);n=113
 z=operator.native()
 z['packed']=z['packed'][:n];z['reverse']=z['reverse'][:n]
 for key,size in [('extra',operator.EXTRA),('competitors',operator.K)]:
  z[key]=np.stack([rng.choice(np.flatnonzero(z['eligible']),size,replace=False)for _ in range(n)]).astype('i2')
 z['support']=rng.integers(0,50,TGT);z['mass']=rng.random(TGT);z['rates']=rng.random((TGT,len(operator.CHANNELS)))
 z['opposition']=rng.random((n,operator.K));z['opposition']/=z['opposition'].sum(1,keepdims=True)
 v=rng.normal(size=(n,operator.SIZE,len(operator.VIEWS),len(operator.GEOMETRY),len(operator.VARIABLES))).astype('f2')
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

