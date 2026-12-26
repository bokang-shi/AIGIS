"""Label-free per-parent competition among screened historical and conditional nominations."""
import numpy as np

N=20429
BASES=('refine','strict','supplement')
VOTERS=BASES+('specific',)
HISTORY=('original','solo','standard','shared','shared_static','time_conditional')
ROLE=('reference','continuous','uncertain','pressure','historical','activation')
STEPS=tuple(range(-2,3))
BODY=('combined','free','no_strict','no_temporal','unadjusted','no_response','refine','strict')
def insist(ok,why):
 if not ok:raise ValueError(why)
def take(x,indices):return np.take_along_axis(x,indices,axis=1)
def logistic(x):return np.exp(-np.logaddexp(0.,-x))
def check_ids(x,n,mask):
 insist(x.ndim==2 and len(x)==n and x.dtype.kind in 'iu'and x.min()>=0 and x.max()<N and mask[x].all(),'role')
 insist(np.all(np.diff(np.sort(x.astype('i4'),axis=1),axis=1)>0),'duplicate')
def match(ids,table):
 eq=ids[:,:,None]==table[:,None,:]
 present=eq.any(2)
 return np.where(present,eq.argmax(2)+1,0)
def first_rank(r):
 return np.where(r>0,1.7/(r+.7),0.)
def unique_positions(x):
 j=np.argsort(x,axis=1,kind='stable');a=take(x,j)
 enabled=(a>=0)&np.column_stack((np.ones(len(x),bool),a[:,1:]!=a[:,:-1]))
 keep=np.zeros_like(enabled);np.put_along_axis(keep,j,enabled,axis=1)
 return keep
def validate(known,compatible,p):
 n=len(p['refine'])
 insist(known.shape==compatible.shape==(N,)and known.dtype==compatible.dtype==bool,'axis')
 insist(known.sum()==1593 and compatible.sum()==1353 and not (compatible&~known).any(),'incompatible historical role')
 insist(0<n<=1024,'batch')
 for k in ('refine','strict','specific','queue'):
  x=p[k];insist(x.shape==(n,10),'ten')
  check_ids(x,n,~known if k=='queue'else known)
 h=p['supplement'];insist(h.shape==(n,10)and h.dtype.kind=='i'and h.min()>=-1 and h.max()<N,'service projection')
 insist(compatible[h[h>=0]].all()and np.array_equal(unique_positions(h),h>=0),'ineligible historical identity')
 for k in ('confidence','specific_confidence','priority','response'):
  x=p[k];insist(np.isfinite(x).all()and x.shape==((n,)if 'confidence'in k else (n,10)),'aligned scores')
 insist((np.diff(p['priority'],axis=1)<=0).all(),'temporal priority')
 insist(p['safe'].shape==(n,)and p['safe'].dtype==bool and p['safe'].all()and p['matches'].shape==(n,3)and
        p['matches'].dtype==bool and not p['matches'].any(),'caller must exclude unresolved historical chemistry')
 for k in HISTORY:
  insist(p[k].shape==(n,12),'history')
  check_ids(p[k],n,~known)
def design(known,compatible,p):
 validate(known,compatible,p)
 ids=np.column_stack([p[k]for k in BASES]).astype('i4');allowed=unique_positions(ids)
 prior=compatible[ids.clip(min=0)]&(ids>=0)
 bins={k:match(ids,p[k])for k in VOTERS}
 # Count only actual projected temporal votes. An unresolved legacy row contributes no support.
 tr=bins['supplement']
 priority=take(p['priority'],(tr-1).clip(min=0)).astype('f8')
 response=take(p['response'],(tr-1).clip(min=0)).astype('f8')
 confidence=p['confidence'].astype('f8');second=p['specific_confidence'].astype('f8')
 direct=.68*confidence+.32*second
 older=p['priority'].astype('f8')
 lead=tr[:,0]
 mapped=prior[:,0]
 margin=older[:,0]-older[:,1]
 source=first_rank(bins['strict'][:,0])
 chemical=first_rank(bins['specific'][:,0])
 # Eligibility and evidence are different states. Missing comparators receive no positive or negative weight.
 time=np.where(mapped,first_rank(lead),.5)
 exposed=np.clip(direct-.48,-2.5,3.4)
 service=np.clip(older[:,0]+np.log(20.),-3.5,3.5)
 strength=np.clip(p['response'][:,0].astype('f8')-np.log(2.),-2.5,2.5)
 support=np.clip(np.log(1.+margin)-np.log(2.),-1.2,1.8)
 agreement=1.6*(time-.5)+.42*(source-.5)+.25*(chemical-.5)
 temporal=service+.55*strength+.42*support
 cover=np.where(mapped,temporal,exposed)
 # The maximum-uncertainty case is disagreement between two apparently strong historical mechanisms.
 dispersion=.35*np.abs(cover-exposed)+.4*np.abs(confidence-second)
 mass=.57*exposed+.43*cover
 queue=p['queue']
 votes={k:first_rank(match(queue,p[k]))for k in HISTORY}
 growth=np.clip(votes['shared']-votes['shared_static'],-.6,.95)
 fresh=(.48*votes['time_conditional']+.24*votes['standard']+.28*growth)
 report=.55*votes['solo']+.45*votes['original']
 transfer=(fresh[:,0]-.2)+.35*(report[:,0]-.35)
 reference=1.6*exposed
 continuous=1.5*mass+.55*agreement
 pressure=continuous-.72*transfer
 spread=np.sqrt(1.+.42*dispersion**2)
 logits=dict(reference=reference,continuous=continuous,uncertain=continuous/spread,pressure=pressure/spread,
    historical=1.42*cover+.7*agreement,activation=reference+.72*agreement+.47*strength-.48*transfer)
 # Every direct role score is conditional on historical support. None scores a structurally absent row as weak.
 return dict(ids=ids,allowed=allowed,covered=prior,r=bins,sign=response,priority=priority,source=logits,
   queue=queue,report=report,fresh=fresh,spread=spread,agreement=agreement,exposure=exposed)
def direct_scores(c,mode):
 ref,strict,temp,specific=[first_rank(c['r'][k])for k in VOTERS]
 if mode=='refine':return ref
 if mode=='strict':return strict
 has=c['r']['supplement']>0
 signed=np.where(has,.73+.37*logistic(c['sign']),1.)
 if mode=='no_response':signed=np.ones_like(signed)
 anchor=.49*ref+.09*specific
 if mode=='no_strict':anchor+=.15*ref
 else:anchor+=.15*strict
 if mode=='no_temporal':score=anchor+.27*ref
 else:
  score=anchor+.27*temp*signed
  if mode!='unadjusted':score=score/np.where(c['covered'],1.,np.sqrt(.73))
 # Primary direct lead remains in the union even if the other sources have no opportunity.
 if mode=='no_strict':score=np.where((temp>0)|(ref>0),score,0.)
 if mode=='no_temporal':score=np.where((strict>0)|(ref>0),score,0.)
 if mode!='free':score[:,0]=np.maximum(score[:,0],score.max(1)+1.e-3)
 return score
def ranked(c,mode):
 score=direct_scores(c,mode)
 keep=c['allowed']&(score>0)
 insist((keep.sum(1)>=10).all(),'body incomplete')
 d=np.argsort(-np.where(keep,score,-1.),axis=1,kind='stable')[:,:10]
 merit=take(score,d);support=take(c['r']['supplement'],d)
 t=np.arange(1.,11.)[None,:]
 # A reward is conditional on within-role position. The overlap term changes the curvature of marginal credit.
 direct=t**-1.65*(.50+.50*merit/merit[:,:1]*t**.72)
 seen=(support>0).astype('f8')
 if mode not in ('refine','strict','no_temporal'):direct*=.97+.03*seen
 direct=np.minimum.accumulate(direct,axis=1)
 direct=direct/direct[:,:1]
 unfamiliar=t**-1.48*(.89+.16*c['fresh']+.06*c['report'])
 unfamiliar=np.minimum.accumulate(unfamiliar,axis=1)
 unfamiliar=unfamiliar/unfamiliar[:,:1]
 queue=np.broadcast_to(np.arange(30,40)[None,:],d.shape)
 return np.column_stack((d,queue)).astype('u1'),np.column_stack((np.log(direct),np.log(unfamiliar)))
def collect(body,cost,logit,scale=0):
 n=len(body);scores=cost.copy()
 scores[:,:10]+=np.clip(logit[:,None]-np.log(2.)*scale,-10.,10.)
 ix=np.argsort(-scores,axis=1,kind='stable')[:,:10]
 return take(body,ix)
def run(c):
 body,score=ranked(c,'combined')
 for name,odds in c['source'].items():
  for i in STEPS:yield name+'_'+str(i),collect(body,score,odds,i)
 for base in BODY:
  if base=='combined':continue
  b,s=ranked(c,base)
  for k in ('uncertain','pressure'):
   yield k+'__'+base,collect(b,s,c['source'][k])
 for key in ('combined','refine','strict','no_temporal','no_strict','free','unadjusted','no_response'):
  b,s=ranked(c,key)
  yield 'direct__'+key,b[:,:10]
 yield 'unfamiliar',body[:,10:]
 yield 'reference__no_temporal',collect(*ranked(c,'no_temporal'),c['source']['reference'])
 yield 'neutral',collect(body,score,0.*c['source']['reference'])
def predict(known,compatible,inputs,*,evidence='pressure',log2_cost=0,body='combined'):
 """Return a ten-receptor list for every eligible query. No cross-query operations."""
 insist(body in BODY and evidence in ROLE and np.isfinite(log2_cost),'unknown historical method')
 c=design(known,compatible,inputs)
 first,scores=ranked(c,body);choice=collect(first,scores,c['source'][evidence],log2_cost)
 return take(np.column_stack((c['ids'],c['queue'])),choice)

