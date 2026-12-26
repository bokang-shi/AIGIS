"""Independent receptor-effect transfers on the current ranked ten.

Public API: posterior_order(ids, current, baseline_logit, correction, admission).
All four matrices refer to a single query or batch of independent queries.
The order and admission boundary are exact at zero correction. Unknown
addresses and all of their old ranks are immutable on this path.
"""
import numpy as np

NAMES=('equal','entity','shared','rewired','dense')
LABELS=('report','sign','mass')
METRICS=('report','sign','factor','mass')
def at(a,ix):return np.take_along_axis(a,ix,axis=1)
def posterior_order(ids,current,baseline_logit,correction,admission=False):
 ids=np.asarray(ids);current=np.asarray(current)
 z=np.asarray(baseline_logit,dtype='d');d=np.asarray(correction,dtype='d')
 if ids.ndim==1:return posterior_order(ids[None],current[None],z[None],d[None],admission)[0]
 n,m=ids.shape
 assert 1<=m and current.shape==(n,10)and ids.shape==z.shape==d.shape
 assert np.isfinite(z).all()and np.isfinite(d).all()
 for x in (ids,current):
  assert x.dtype.kind in 'iu'and (x>=0).all()and (np.diff(np.sort(x.astype('i8'),axis=1),axis=1)>0).all()
 match=current[:,:,None]==ids[:,None,:]
 known=match.any(2);displayed=match.any(1)
 number=known.sum(1)
 native=np.argsort(-z,axis=1,kind='stable')
 prior=np.empty_like(native)
 np.put_along_axis(prior,native,np.broadcast_to(np.arange(m),native.shape),axis=1)
 # Current addresses first, in their actual displayed order. Other candidates
 # are then added by the nuisance model's ordering within this same query.
 key=np.where(displayed,match.argmax(1),10+prior)
 original=np.argsort(key,axis=1,kind='stable')
 ordered=at(ids,original)
 latent=at(z,native)
 scores=latent+at(d,original)
 if not admission:scores=np.where(np.arange(m)[None,:]<number[:,None],scores,-np.inf)
 reorder=np.argsort(-scores,axis=1,kind='stable')
 ranked=at(ordered,reorder)
 i,j=np.where(known)
 indexed=known.cumsum(1)[i,j]-1
 result=current.copy();result[i,j]=ranked[i,indexed]
 assert np.array_equal(result[~known],current[~known])and np.all(np.diff(np.sort(result,axis=1),axis=1)>0)
 if not admission:np.testing.assert_array_equal(np.sort(result,axis=1),np.sort(current,axis=1))
 return result
def product(report,sign):
 # Exact log odds of sigmoid(report) × sigmoid(sign).
 return -np.logaddexp(np.logaddexp(-report,-sign),-report-sign)
def correction(base,change):
 r,s,m=base;dr,ds,dm=change
 initial=product(r,s)
 return {'report':(initial,product(r+dr,s)-initial),'sign':(initial,product(r,s+ds)-initial),
    'factor':(initial,product(r+dr,s+ds)-initial),'mass':(m,dm)}
def project(packet,arm,permutation=None,conservative=False):
 which=NAMES.index(arm);target=packet['target']
 if permutation is not None:
  assert arm=='entity'and not conservative
  target=packet['shuffle'][permutation][target]
 theta=packet['posterior'][:,which]
 if conservative:
  sd=packet['spread'][:,which]
  theta=np.sign(theta)*np.maximum(0.,np.abs(theta)-sd)
 return theta[:,target]
def direct(ids,logit):
 return at(ids,np.argsort(-logit,axis=1,kind='stable')[:,:10])
def held(packet,current):
 ids=packet['ids'];base=packet['forecast']
 actions={}
 factors=correction(base,np.zeros_like(base))
 for name in ('factor','mass'):
  prior,offset=factors[name]
  for entry in (False,True):np.testing.assert_array_equal(posterior_order(ids,current,prior,offset,entry),current)
  actions['pooled__direct_'+name]=direct(ids,prior)
 for arm in NAMES:
  info=correction(base,project(packet,arm))
  for tag in ('factor','mass'):
   p,d=info[tag]
   actions[arm+'__direct_'+tag]=direct(ids,p+d)
   actions[arm+'__admit_'+tag]=posterior_order(ids,current,p,d,True)
   actions[arm+'__order_'+tag]=posterior_order(ids,current,p,d)
  if arm=='entity':
   for tag in ('report','sign'):
    p,d=info[tag]
    actions[arm+'__order_'+tag]=posterior_order(ids,current,p,d)
    actions[arm+'__admit_'+tag]=posterior_order(ids,current,p,d,True)
  if arm in ('entity','shared'):
   shrunk=correction(base,project(packet,arm,conservative=True))
   for tag in ('factor','mass'):
    p,d=shrunk[tag]
    actions[arm+'__supported_'+tag]=posterior_order(ids,current,p,d,True)
 assert len(actions)==40
 return actions
def reassignment(packet,current,index):
 ids=packet['ids'];base=packet['forecast']
 controls=correction(base,project(packet,'entity',index))
 result={}
 for tag in ('factor','mass'):
  p,d=controls[tag]
  result['admit_'+tag]=posterior_order(ids,current,p,d,True)
  result['order_'+tag]=posterior_order(ids,current,p,d)
 return result
def fixture():
 r=np.random.default_rng(184)
 ids=np.stack([r.choice(30,18,replace=False)for j in range(100)]).astype('i2')
 current=np.stack([r.choice(30,10,replace=False)for j in range(100)]).astype('i2')
 ids[0]=np.arange(18);current[0]=np.arange(18,28)
 ids[1]=np.arange(18);current[1]=np.arange(10)
 ids[2]=np.arange(18);current[2]=np.arange(17,27)
 z=r.normal(size=ids.shape).round(1)
 d=r.normal(size=ids.shape)
 for offer in [False,True]:
  np.testing.assert_array_equal(posterior_order(ids,current,z,z*0.,offer),current)
  actual=posterior_order(ids,current,z,d,offer)
  for j in range(len(ids)):
   pred=posterior_order(ids[j],current[j],z[j],d[j],offer)
   np.testing.assert_array_equal(pred,actual[j])
   # Independent scalar interpretation, including ties in nuisance odds.
   known=[int(t)for t in current[j]if t in ids[j]]
   sorted_slots=sorted(range(len(ids[j])),key=lambda i:-z[j,i])
   order=known+[int(ids[j,i])for i in sorted_slots if ids[j,i]not in known]
   adjusted={v:z[j,sorted_slots[i]]+d[j,list(ids[j]).index(v)]for i,v in enumerate(order)}
   selected=sorted(order if offer else known,key=lambda i:-adjusted[i])[:len(known)]
   expected=current[j].copy();expected[np.isin(current[j],known)]=selected
   np.testing.assert_array_equal(pred,expected)
 q=r.normal(size=(2,500));p=np.prod(1./(1.+np.exp(-q)),axis=0)
 np.testing.assert_allclose(np.log(p/(1.-p)),product(*q),atol=1.e-12)
 print('independent and scalar controls passed for 200 cases')
if __name__=='__main__':fixture()
