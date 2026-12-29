from compete_opportunity import *
import union_delivery18 as api
AXIS_CODE='fe3dc817b9f7f867dcf7f15feba5e3f2d0903c25b4b4fa569e36d3a2625d7e7b'
SUMMARY='2d7d8252d08793153c67ebb506bc277a33acb7abccecb4d673e3d06faf014ce1'
SELECTION='d8e106df5c308ea754b0efae0858fce456b43f783d73e0f5098e332247307efa'
POINTS=(-2.,-1.,-.5,0.,.5,1.)
MAIN=-.5
PREFIX='log2_'
def code(k):return PREFIX+str(k)
def build():
 sample=c.item(c.pinned(OUT/'roles_metrics.json',SUMMARY))
 c.insist(sample['receipt']==SELECTION)
 c.pinned(CODE_UNION/'union_delivery18.py',AXIS_CODE)
 u=warmed(SELECTION)
 return u
def material(u,j):
 present=('refine','specific','strict','specific_confidence','confidence','queue','supplement','safe','matches','response','priority',*api.HISTORY)
 packet={k:u.x[k][j]for k in present}
 packet.update({k:u.x[z][j]for k,z in zip(api.BOARD,prereg.STEPS)})
 return packet
def minimum(u,v,cost=MAIN):
 return api.rank(u.x['known'],u.x['compatible'],v,u.rarity,cost=cost)
def pin_api():
 return dict(api=AXIS_CODE,source=SUMMARY,code=c.sha(Path(__file__)),rules=c.sha(CODE_UNION/'VERIFY.md'))
def shuffled(u,j):
 t=material(u,j)
 t['refine']=t['refine'].copy();t['refine'][:,0]=t['refine'][:,1];yield t
 t=material(u,j);t['strict']=u.x['queue'][j];yield t
 t=material(u,j);t['strict_all_prior_sure']=u.x['shared'][j,:10];yield t
 t=material(u,j);t['queue']=t['strict'];yield t
 t=material(u,j);t['safe']=np.zeros_like(t['safe']);yield t
 t=material(u,j);t['matches']=np.ones_like(t['matches']);yield t
 t=material(u,j);t['priority']=t['priority'][:,::-1];yield t
 t=material(u,j);t['shared_static']=t['shared_static'][:,:10];yield t
 t=material(u,j);t['response']=np.zeros_like(t['response'])+np.inf;yield t
 t=material(u,j);t['supplement']=t['supplement'].copy();t['supplement'][:,0]=-2;yield t
 t=material(u,j);t['supplement']=t['queue'];yield t
 t=material(u,j);t['confidence']=t['confidence'][:,None];yield t
 t=material(u,j);t['specific']=np.zeros_like(t['specific'])+20429;yield t
def main():
 u=build();n=len(u.bank);present=np.arange(n)
 results={code(k):np.empty((n,10),'i2')for k in POINTS};held=0
 full=u.x['known'];balanced=u.x['compatible']
 # Replay the compact standalone scorer on every row. Test score perturbation
 # and float64 inputs separately, outside the signed nominal forecast.
 rng=np.random.default_rng(872711);drift={k:0 for k in ('fp64','abs_1e-5','abs_1e-3','fp16')}
 if tuple(api.HISTORY)!=('shared','shared_static','time_conditional','standard','original','solo'):raise ValueError('history')
 for a in range(0,n,672):
  sel=slice(a,a+672)
  x=material(u,sel);prior=None
  for price in POINTS:
   y=minimum(u,x,price);c.valid(y)
   if price in CURVE:
    c.same(y,orders(u,'robust_'+str(price),'union',sel));held+=y.size
   results[code(price)][sel]=y
   roles=~full[y];c.same(y[roles],x['queue'][np.arange(10)[None,:]<roles.sum(1)[:,None]])
   if prior is not None:c.insist((prior<=roles.cumsum(1)).all(),'nonmonotone displacement')
   prior=roles.cumsum(1)
   fp=full[y];c.same(y[fp],live.take(u.bank[sel],u.bodies['union'][sel])[np.arange(10)[None,:]<fp.sum(1)[:,None]])
  ref=results[code(MAIN)][sel]
  for key in drift:
   v=x.copy()
   for name in ('priority','response','confidence','specific_confidence'):
    old=x[name]
    if key=='fp64':q=old.astype('f8')
    if key=='fp16':q=old.astype('f2').astype('f')
    if key.startswith('abs_'):
     mag=float(key[4:]);q=old+rng.uniform(-mag,mag,old.shape)
     if name=='priority':q=np.minimum.accumulate(q,axis=1)
    v[name]=q
   drift[key]+=int((minimum(u,v)!=ref).any(1).sum())
  if a%13440==0:c.stamp('replayed',a)
 sample=rng.choice(present,40,replace=False)
 sample=np.r_[sample,[0,1,2443,37981,0,n-1,n-1]]
 singles=0
 for j in [sample]+[sample[i:i+1]for i in range(len(sample))]:
  for price in POINTS:
   z=minimum(u,material(u,j),price);c.same(z,results[code(price)][j]);singles+=z.size
 rejected=0
 for bad in shuffled(u,sample):
  try:minimum(u,bad)
  except ValueError:rejected+=1
  else:raise RuntimeError('invalid input accepted')
 c.insist(rejected==13)
 rows={k:u.x[k]for k in ('arm','origin')}
 fields=['direct','unfamiliar',*ANCHORS]
 rows.update(direct=live.take(u.bank,u.bodies['union']).astype('i2'),unfamiliar=u.x['queue'])
 rows.update({k:u.x[k]for k in ANCHORS})
 rows.update(results);ids=np.arange(n)
 checks=0
 for name in (*fields,*results):
  k=rows[name];m=~full[k];counts=m.sum(1);prefix=np.arange(10)[None,:]<counts[:,None]
  c.same(k[m],rows['unfamiliar'][prefix])
  y=k.copy();y[m]=u.px[ids,counts][prefix]
  c.same(np.sort(y),np.sort(k));c.same(y[~m],k[~m]);c.same(~full[y],m)
  protected=(u.rarity[k]>0)&m
  j=np.nonzero(protected)
  c.insist(np.all((y[j[0]]==k[j][:,None]).argmax(1)<=j[1]),'deadline displacement')
  rows['semantic_'+name]=y;checks+=int(m.sum())
 p=OUT/'portable.npz'
 c.save(p,rows)
 info=dict(qualification=pin_api(),fields=sorted(rows),data=c.sha(p),bytes=p.stat().st_size,parity=held,isolation=singles,
   negative=rejected,deadline=checks,variation=drift,known=int(full.sum()),eligible=int(balanced.sum()))
 c.write(p.with_suffix('.json'),info)
 c.stamp('verified',c.sha(p.with_suffix('.json')),info)
if __name__=='__main__':main()

