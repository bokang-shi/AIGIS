"""Unconditional proposals and query-specific paired decision features.

The historical pair classifiers score all 2117 eligible receptors. A common
ballot across real, reassigned and unsupervised methods defines extra slots.
The native packed addresses are used only to gather calibrated evidence.
"""
from sibling_solver18 import *
NATIVE=99
EXTRA=24
SIZE=NATIVE+EXTRA
TRACE=REPORT/'sibling_attach.json';CANDIDATES=SIBLING/'supplement.npz';RAW=SIBLING/'raw.npz';MATRIX=CACHE/'addresses.npy'
def check(view):
 packet,path,card=files(view)
 record=json.loads(card.read_text())
 spec=record['configuration']
 assert spec['file']==sha(HERE/'sibling_solver18.py')and spec['projection']==sha(RECORD)and spec['view']==view
 assert spec['cohort']=='original_only'and spec['exposed_queries']==0
 assert record['signature']==hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
 assert tuple(spec['geometry'])==GEOMETRY and tuple(spec['channels'])==VARIABLES and tuple(spec['methods'])==QUERIES
 assert record['files'][packet.name]==sha(packet)and record['grid']==sha(path)
 x=np.load(path,mmap_mode='r')
 assert x.shape==tuple(record['shape'])==(N,2117,len(GEOMETRY),len(VARIABLES))
 data=read(packet)
 assert data['top'].shape==(N,len(GEOMETRY),len(QUERIES),24)
 assert data['opponents'].shape==(N,K)
 assert np.allclose(data['weights'].sum(1),1.)
 assert np.array_equal(data['opponents'],data['receptor'][data['prior']])
 return x,data,sha(card)
def native():
 assert sha(FILE)==PINS[FILE.name]
 z=read(FILE,'eligible','packed','reverse')
 assert z['eligible'].sum()==2117 and z['packed'].shape==(N,NATIVE)and z['reverse'].shape==(N,4,72)
 validate(z['packed'],z['eligible'],pad=True)
 return z
def neighbors(orders):
 # Equal treatment of all representation and class-covariance choices.
 # Ties break by the registered legacy target index.
 depth=orders.shape[-1];n=len(orders)
 rows=np.arange(n,dtype='i8').reshape((n,)+(1,)*(orders.ndim-1))
 key=(rows*TGT+orders).ravel()
 scale=3./(3.+np.arange(depth))
 w=np.broadcast_to(scale,orders.shape)
 totals=np.bincount(key,weights=w.ravel(),minlength=TGT*n).reshape(n,TGT)
 order=np.argsort(-np.round(totals,10),axis=1,kind='stable')[:,:EXTRA]
 assert (take(totals,order)>0).all()
 return order.astype('i2')
def scatter(z,other,x,receivers):
 pos=np.full(TGT,-1,'i4')
 pos[receivers]=np.arange(len(receivers))
 ids=np.column_stack((z,other))
 addr=pos[ids]
 valid=ids>=0
 assert np.all(addr[valid]>=0)
 q,j=np.nonzero(valid)
 y=np.zeros((*ids.shape,len(x),len(GEOMETRY),len(VARIABLES)),'f2')
 for i,field in enumerate(x):y[q,j,i]=field[q,addr[q,j]]
 return y
def priors(p,ix):
 n=len(ix)
 rate=np.zeros((TGT,p['rates'].shape[-1]),'f')
 counts=np.zeros(TGT,'i4');mass=np.zeros(TGT,'f')
 t=p['receptor'];rate[t]=p['rates'];counts[t]=p['support'];mass[t]=p['mass']
 return dict(support=counts,mass=mass,rates=rate,extra=ix,competitors=p['opponents'],opposition=p['weights'])
def attach():
 assert ON_CX3
 time0=time.time();z=native();data=[check(v)for v in VIEWS]
 values,records,proof=zip(*data)
 p=records[0];receivers=np.flatnonzero(z['eligible'])
 for item in records:
  for key in p:
   if key=='top':continue
   np.testing.assert_array_equal(item[key],p[key])
  np.testing.assert_array_equal(item['receptor'],receivers)
  validate(item['top'].reshape(-1,24),z['eligible'])
 validate(p['opponents'],z['eligible'])
 shape=(N,SIZE,len(VIEWS),len(GEOMETRY),len(VARIABLES))
 temp=MATRIX.with_suffix('.tmp.npy')
 dest=np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=shape)
 extra=np.empty((N,EXTRA),'i2')
 orders=np.stack([r['top']for r in records],axis=1)
 for i in range(0,N,128):
  sl=slice(i,min(N,i+128));extra[sl]=neighbors(orders[sl])
  dest[sl]=scatter(z['packed'][sl],extra[sl],[v[sl]for v in values],receivers)
 test=[30,N-1,15,1,30]
 np.testing.assert_array_equal(extra[test],neighbors(orders[test]))
 verify=scatter(z['packed'][test,::-1],extra[test],[v[test]for v in values],receivers)
 np.testing.assert_array_equal(verify[:,:NATIVE][:,::-1],dest[test,:NATIVE])
 np.testing.assert_array_equal(verify[:,NATIVE:],dest[test,NATIVE:])
 for i,v in enumerate(values):
  formulas=grades(v[test].astype('f'))
  for f,y in enumerate(formulas):
   for h in range(len(GEOMETRY)):
    rank=receivers[np.argsort(-y[:,:,h],axis=1,kind='stable')[:,:24]]
    np.testing.assert_array_equal(rank,orders[test,i,h,f])
 assert np.isfinite(dest).all()
 dest.flush();del dest;temp.replace(MATRIX)
 validate(extra,z['eligible'])
 compressed(CANDIDATES,**priors(p,extra))
 compressed(RAW,top=orders[...,:10],views=np.array(VIEWS),conditions=np.array(GEOMETRY),scores=np.array(QUERIES))
 cfg=dict(code=sha(Path(__file__)),solvers=list(proof),parent=sha(RECORD),molecule=PINS[FILE.name],scope='original_only',
     outcomes=0,features=sha(MATRIX),views=VIEWS,conditions=GEOMETRY,fields=VARIABLES,width=EXTRA,shape=list(shape))
 done(TRACE.stem,[CANDIDATES,RAW],configuration=cfg,seconds=time.time()-time0)
 log('signed sibling delivery and cohort-blind order',shape)
def fixture():
 assert not ON_CX3
 z=native()
 rng=np.random.default_rng(SEED)
 n=32;receivers=np.flatnonzero(z['eligible'])
 x=[rng.normal(size=(n,len(receivers),len(GEOMETRY),len(VARIABLES))).astype('f2')for _ in VIEWS]
 orders=np.stack([np.stack([np.stack([receivers[np.argsort(-f[:,:,i],axis=1)[:,:24]]
    for f in grades(v.astype('f'))],axis=1)for i in range(len(GEOMETRY))],axis=1)for v in x],axis=1)
 assert orders.shape==(n,len(VIEWS),len(GEOMETRY),len(QUERIES),24)
 choices=neighbors(orders);validate(choices,z['eligible'])
 ix=np.array([31,4,8,31])
 np.testing.assert_array_equal(neighbors(orders[ix,::-1]),choices[ix])
 a=scatter(z['packed'][:n],choices,x,receivers)
 b=scatter(z['packed'][ix,::-1],choices[ix],[v[ix]for v in x],receivers)
 np.testing.assert_array_equal(a[ix,:NATIVE][:,::-1],b[:,:NATIVE])
 np.testing.assert_array_equal(a[ix,NATIVE:],b[:,NATIVE:])
 for i,v in enumerate(x):
  np.testing.assert_array_equal(v[np.arange(n)[:,None],np.searchsorted(receivers,choices)],a[:,NATIVE:,i])
 print('verified pairwise receptor order and candidate address',a.shape)
if __name__=='__main__':fixture()if '--fixture'in sys.argv else attach()

