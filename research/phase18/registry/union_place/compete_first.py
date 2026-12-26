from score_leader import *
import first_core as focused
EARLY='0fbe188dfb736427ece4331996f57b555c9e4a4422a6add0bb43d2aaa2c69742'
def pin():
 prior=c.item(c.pinned(OUT/'leader_metrics.json',EARLY))
 c.insist(prior['source']==LEADS)
 c.pinned(CODE_UNION/'score_leader.py',prior['code'])
 return dict(source=EARLY,driver=c.sha(Path(__file__)),method=c.sha(CODE_UNION/'first_core.py'),design=c.sha(CODE_UNION/'SKEW.md'))
def set_up(u,j):return u.x['known'],u.x['compatible'],prereg.rows(u.x,j),u.rarity
def estimates(u,j):return focused.run(*focused.select(*set_up(u,j)))
def freeze():
 inputs=pin();u=upgraded();n=len(u.bank)
 forecasts={}
 for start in range(0,n,640):
  j=slice(start,start+640)
  for key,index in estimates(u,j):
   if key not in forecasts:forecasts[key]=np.empty((n,10),'u1')
   forecasts[key][j]=index
  if start%12800==0:c.stamp('forecast',start)
 proofs={}
 for key,slots in forecasts.items():
  y=live.take(u.bank,slots);c.valid(y)
  m=slots>=30;c.same(~u.x['known'][y],m);c.same(slots[m],(m.cumsum(1)+29)[m])
  proofs[key]=c.digest(y.astype('i2'))
 c.same(forecasts['none_-1.0'],u.ids['conflict_-1.0'])
 testing=0
 for j in [np.array([0,1,119,1,n-1,35002]),np.array([1772]),np.array([8011])]:
  for key,a in estimates(u,j):c.same(a,forecasts[key][j]);testing+=a.size
  c.same(focused.forecast(*set_up(u,j)),live.take(u.bank[j],forecasts['joint_-1.0'][j]))
 p=OUT/'first.npz';c.save(p,forecasts)
 c.write(p.with_suffix('.json'),dict(inputs=inputs,proof=proofs,data=c.sha(p),testing=testing,bytes=p.stat().st_size))
 c.stamp('frozen',c.sha(p.with_suffix('.json')),len(proofs),p.stat().st_size)
def improved(receipt):
 meta=c.item(c.pinned(OUT/'first.json',receipt))
 c.insist(pin()==meta['inputs'])
 u=upgraded()
 keys=list(meta['proof'])
 out=c.read(c.pinned(OUT/'first.npz',meta['data']),*keys)
 for name,addr in out.items():
  c.insist(c.digest(live.take(u.bank,addr).astype('i2'))==meta['proof'][name])
 u.ids.update({'head_'+k:v for k,v in out.items()})
 u.routed=tuple('head_'+k for k in keys)
 return u
def evaluate(receipt):
 u=improved(receipt);r=qcap.imports()
 data={}
 for name in PANELS:
  a=signed(r,u,name);scores={}
  for k in u.routed:scores[k]=profile(r,a,u,k,role_order(u,a,k))
  data[name]=dict(identity=r.signature(a.d),cohort=a.t.summary,records=scores)
  c.stamp('scored',name,len(scores))
 p=OUT/'first_metrics.json'
 c.write(p,dict(source=receipt,panels=data))
 c.stamp('evaluated',c.sha(p));view(data)
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='score':evaluate(sys.argv[2])
 else:raise ValueError('expected freeze or score')

