"""Record every 2025 forecast and issued model pin before importing outcomes."""
from fit_earlier import *
import allocation as route
MODELS='6f28f99dbbb44c5c157736701080a289e72dbee10cb44a2717f01127e7286a0b'
PRIMARY='adapt_main_-0.5'
FIXED='fixed_calibrated'
REF='fixed_raw'
def load():
 meta=c.item(c.pinned(OUT/'models.json',MODELS));c.insist(meta['settings']==base())
 release0=release()
 for file in ('union_core','leader_core','first_core','opportunity_core'):
  c.pinned(OLDER/(file+'.py'),release0['files']['code/union_place/'+file+'.py']['sha256'])
 estimators={}
 for key,stamp in meta['fits'].items():
  score=c.item(c.pinned(OUT/(key+'.json'),stamp))
  path=c.pinned(OUT/(key+'.txt'),score['sha256'])
  predictor=lgb.Booster(model_file=str(path))
  c.insist(predictor.num_trees()==score['used']and predictor.feature_name()==score['features'])
  estimators[key]=predictor
 return estimators,meta
def lock():
 return dict(models=MODELS,driver=c.sha(Path(__file__)),operator=c.sha(CODE/'allocation.py'),
             inference=c.sha(CODE/'INFERENCE.md'),script=c.sha(CODE/'source_tables.py'),model=base())
def selected(v):
 keep=c.read(c.pinned(REAL/'rarity/eligibility.npz',MASK),'origin','arm','primary','component_disjoint','transitive_all_keys')
 for key in ('origin','arm'):c.same(v.tl[key],keep[key])
 c.same(v.tl['test'],keep['transitive_all_keys'])
 take=np.flatnonzero(keep['primary'])
 c.insist((v.tl['first'][take]==2025).all()and not v.tl['train'][take].any())
 return take,{k:x[take]for k,x in keep.items()}
def flatten(v,j):return np.column_stack([v.x[k][j]for k in ('refine','strict','supplement','queue')])
def main():
 start=lock();v=tables();models,names=load()
 ids,meta=selected(v);n=len(ids);data={};cal={};role={}
 matrix=flatten(v,ids)
 for step in range(0,n,512):
  sl=slice(step,step+512);index=ids[sl]
  preds,diagnostic,allocation=route.run(packet(v,index),models,names)
  for code,addr in preds.items():
   if code not in data:data[code]=np.empty((n,10),'u1')
   data[code][sl]=addr
  for key in ('conditional','reported','positive','share'):
   if key not in cal:cal[key]=np.empty((n,30),'f')
   cal[key][sl]=diagnostic[key]
  for key,x in allocation.items():
   if key not in role:role[key]=np.empty(n,'f')
   role[key][sl]=x
  if step%6144==0:c.stamp('issued',step,len(data))
 expected=['log2_'+str(k)for k in route.COSTS]
 baseline=c.read(older('portable.npz'),*expected,'direct')
 c.same(route.core.take(matrix,data['direct_raw']),baseline['direct'][ids])
 for level in route.COSTS:
  key='order_original_'+str(level)
  c.same(route.core.take(matrix,data[key]),baseline['log2_'+str(level)][ids])
 c.same(data[REF],data['order_original_-0.5'])
 c.same(data[FIXED],data['adapt_original_-0.5'])
 proof={};control=route.core.take(matrix,data[REF])
 for code,addr in data.items():
  c.insist(addr.min()>=0 and addr.max()<40)
  y=route.core.take(matrix,addr);c.valid(y)
  c.same(addr<30,v.known[y])
  mask=addr>=30;c.same(addr[mask],(mask.cumsum(1)+29)[mask])
  if code.startswith('fixed_'):c.same(v.known[y],v.known[control])
  if code=='fixed_within':c.same(np.sort(y),np.sort(control))
  if code.startswith('direct_'):c.insist(v.known[y].all())
  proof[code]=c.digest(y.astype('i2'))
 sampled=0
 pairs=np.array([0,32,0,211,329,661,7789,15001,len(ids)-1])
 for j in [pairs]+[pairs[i:i+1]for i in range(len(pairs))]:
  p=packet(v,ids[j]);raw,signals,rules=route.run(p,models,names)
  for code,z in raw.items():c.same(z,data[code][j]);sampled+=z.size
  c.same(route.predict(p,models,names),route.core.take(matrix[j],data[PRIMARY][j]))
 p=OUT/'issued.npz';q=OUT/'estimates.npz'
 c.save(p,dict(index=ids,**meta,**data));c.save(q,dict(index=ids,**cal,**role))
 c.write(p.with_suffix('.json'),dict(contract=start,forecast=proof,data=c.sha(p),expected=c.sha(q),
   field_candidates=sorted(cal),fields_queries=sorted(role),sampled=sampled,method=PRIMARY,control=REF,
   bytes=p.stat().st_size+q.stat().st_size))
 c.stamp('frozen',c.sha(p.with_suffix('.json')),len(proof),sampled,p.stat().st_size+q.stat().st_size)
if __name__=='__main__':main()

