"""Re-score every eligible reviewed target and emit tiny donor routing tables.

This exporter uses the committed historical fit. The fitted heads see only
the nine relation channels and six reciprocal summaries. Every conditional
alternative competes under the identical global exposure offset. For
alternative raw biological scales, an empirical within-donor quantile map
matches the learned co-activity scale without looking at test outcomes.
"""
from partner_fit18 import *
SIZE=32
BASIS=('coactive','report','recovery','similarity','sequence','exposure','unweighted','multiview','screened','matched')
def same_scale(value,ref):
 # Match the score quantiles. Equal scores use the median of their occupied
 # reference ranks so a receptor-index tie cannot create artificial evidence.
 n,m=value.shape
 calibrated=np.empty_like(value)
 for row in range(n):
  z=value[row]
  _,inverse,count=np.unique(z,return_inverse=True,return_counts=True)
  upper=np.cumsum(count)-1
  mid=upper-(count-1)//2
  calibrated[row]=ref[row,mid][inverse.ravel()]
 return calibrated
def relabel(s):
 support=s.mm.sum(1)
 bins=np.argsort(support,kind='stable')
 rng=np.random.default_rng(195292)
 out=np.arange(s.k)
 # Reassign whole lists within supported donor breadth strata. No learned
 # score is changed and no donor can retain its own row.
 for part in np.array_split(bins,10):
  seq=s.sequence[s.d[part]]
  for __ in range(100):
   order=rng.permutation(len(part))
   ids=part[order]
   replacement=np.roll(ids,1)
   if np.all(s.sequence[s.d[ids]]!=s.sequence[s.d[replacement]]):break
  else:raise RuntimeError('Sequence-randomized control')
  out[ids]=replacement
 assert np.array_equal(np.sort(out),np.arange(s.k))and(np.arange(s.k)!=out).all()
 return out
def generate(s,source):
 card=sm.load(source/'ready.json')
 assert card['fit_code']==sm.sha(H/'partner_fit18.py')and card['input_code']==sm.sha(H/'partner_input18.py')
 assert card['version']==lgb.__version__
 for k,h in card['files'].items():assert sm.sha(source/k)==h
 heads={k:lgb.Booster(model_file=str(source/(k+'.txt')))for k in TASKS}
 for k,v in heads.items():assert v.feature_name()==list(FIELDS) and v.num_trees()==card['model'][k]['trees']
 registry=relations(s);p=peak(s,registry);exposure,count=historical_prior(s)
 assert card['proof']==s.proof
 m=sm.read(DATE/f'presence/{s.name}.npz','full','coverage')
 uplift=.62*count+.85*m['full']-.65*m['coverage']
 discount=2.1*exposure+.40*count
 extrinsic=discount+2.5*uplift
 available=np.flatnonzero(s.group!=2)
 ids={k:np.empty((s.k,SIZE),'i2')for k in BASIS}
 original=sm.read(source/'partners.npz','dominant','dominant_logits','untrained','untrained_logits','donors')
 sm.same(s.d,original['donors'])
 lo=original['dominant_logits'].astype('f')+2.5*uplift[original['dominant']]
 li=original['untrained_logits'].astype('f')+uplift[original['untrained']]
 ids['screened']=np.take_along_axis(original['dominant'],np.argsort(-lo,axis=1,kind='stable')[:,:SIZE],1)
 ids['multiview']=np.take_along_axis(original['untrained'],np.argsort(-li,axis=1,kind='stable')[:,:SIZE],1)
 for a in range(0,s.k,24):
  sl=slice(a,a+24)
  z=encoding(s,registry,p,sl,available)
  h=combine(scores(heads,z),z)
  rating=h['positive']
  ref=np.sort(rating,axis=1)
  # The primary list retains true co-activity evidence. Its controls use
  # only the report head, only individually fixed similarities or the same
  # exposure prior by itself.
  offset=extrinsic[available]
  vals=dict(coactive=rating+offset,report=same_scale(h['study'],ref)+offset,
       recovery=same_scale(h['recovery'],ref)+offset,
       similarity=same_scale(6.*h['similarity']+2.7*h['reciprocal'],ref)+offset,
       sequence=same_scale(h['sequence'],ref)+offset,
       exposure=np.broadcast_to(offset,rating.shape),unweighted=rating)
  for name,x in vals.items():
   j=np.argsort(-x,axis=1,kind='stable')[:,:SIZE]
   ids[name][sl]=available[j]
  # Numerical provenance test on the unrestricted ranking before adjustment.
  # The highest stored score must agree after binary16 quantization.
  x=rating+2.1*exposure[available]+.40*count[available]
  orig=original['dominant'][sl]
  assert np.array_equal(available[np.searchsorted(available,orig)],orig)
  actual=np.take_along_axis(x,np.searchsorted(available,orig),axis=1)
  sm.same(actual.astype('f2'),original['dominant_logits'][sl])
  assert np.all(actual[:,0]>=x.max(1)-.0001)
  if a%168==0:marker(s.name,a+len(x))
 permutation=relabel(s)
 ids['matched']=ids['coactive'][permutation]
 assert len(set(map(tuple,ids['exposure'])))==1
 for key,v in ids.items():
  assert not (s.group[v]==2).any() and v.min()>=0 and v.max()<N
  assert np.all(np.diff(np.sort(v,axis=1),axis=1)>0)
 return ids,sm.stamp(permutation)

def export(name):
 folder=OUT/name
 record=folder/'routing.json'
 table=folder/'routing.npz'
 if record.is_file():
  card=sm.load(record)
  assert card['export']==sm.sha(H/'partner_export18.py') and card['sha256']==sm.sha(table)
  assert card['fit']==sm.sha(folder/'ready.json')
  marker(name,'verified',sm.sha(record));return
 s=training(name)
 routes,perm=generate(s,folder)
 sm.save(table,**routes,donors=s.d,direct=s.group==2,axis_sha256=sm.AXIS,fit_sha256=SOURCES[name])
 sm.dump(record,dict(export=sm.sha(H/'partner_export18.py'),fit=sm.sha(folder/'ready.json'),
      bank=SOURCES[name],task=name,axis=sm.AXIS,guard=sm.GATE,sha256=sm.sha(table),
      permutation=perm,rows=s.k,identities={k:sm.stamp(v)for k,v in routes.items()}))
 marker(name,'committed',sm.sha(record),table.stat().st_size)

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('names',nargs='+',choices=tuple(SOURCES))
 args=p.parse_args()
 for name in args.names:export(name);gc.collect()
