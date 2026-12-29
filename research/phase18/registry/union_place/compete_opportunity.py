from compete_first import *
import opportunity_core as opportunity
PROPOSAL='144d150df796db60c705768db709cdf6c9647f65ea1dfdc652e6efea2ff613ca'
SCORE='d52cebad84c4b87323c946c29257e1813860fd93f23268f1692aa1f05b0cd860'
CHECK='d51d475e12fec94ecb275fb80ba63a382f6de91dd019242a5f10110226dd22f3'
CURVE=(-1.,-.5,0.)
def pinned():
 c.insist(c.item(c.pinned(OUT/'first_metrics.json',SCORE))['source']==PROPOSAL)
 return dict(inputs=PROPOSAL,scores=SCORE,prior=CHECK,driver=c.sha(Path(__file__)),script=c.sha(CODE_UNION/'opportunity_core.py'),plan=c.sha(CODE_UNION/'OPPORTUNITY.md'))
def request(u,j):
 k,m,x,rates=set_up(u,j)
 return k,m,{**x,'sparing':u.x['sparing'][j]},rates
def batch(u,j):
 k,m,x,rates=request(u,j)
 card,bodies,fields=opportunity.stronger(k,m,x,rates)
 layout={}
 for name,rule in opportunity.adjusted(fields).items():
  for scale in CURVE:layout[name+'_'+str(scale)]=opportunity.layout(fields,rule,scale)
 return bodies,layout
def freeze_new():
 desc=pinned();u=improved(PROPOSAL);n=len(u.bank);series={}
 old=c.read(c.pinned(c.SAVE/'direct.npz',CHECK),'origin','original','head')
 for i in range(0,n,640):
  j=slice(i,i+640);bodies,config=batch(u,j)
  for key,val in {**bodies,**config}.items():
   if key not in series:series[key]=np.empty((n,10),'u1')
   series[key][j]=val
  if i%12800==0:c.stamp('forecast',i)
 for k in ('joint','direction'):
  c.same(series[k+'_-0.5'],u.ids['head_'+k+'_-0.5'])
 a=~u.x['arm'];c.same(old['origin'],u.x['origin'][a]);c.same(old['original'],u.x['refine'][a])
 c.same(live.take(u.bank[a],series['blend'][a]),old['head'])
 proof={}
 for k,v in series.items():
  order=live.take(u.bank,v);c.valid(order)
  proof[k]=c.digest(order.astype('i2'))
  if k in bodies:
   frozen=~u.x['compatible'][u.x['refine']];c.same(order[frozen],u.x['refine'][frozen]);c.insist(u.x['known'][order].all())
  else:
   a=v>=30;c.same(a,~u.x['known'][order]);c.same(v[a],(a.cumsum(1)+29)[a])
 tests=0
 for j in [np.array([0,1772,97,0,8454,n-1]),np.array([300]),np.array([15100])]:
  direct,g=batch(u,j)
  for k,v in {**direct,**g}.items():c.same(v,series[k][j]);tests+=v.size
  c.same(opportunity.forecast(*request(u,j)),live.take(u.bank[j],opportunity.admit(g['pricing_-0.5'],direct['union'])))
 name=OUT/'roles.npz';c.save(name,series)
 out=name.with_suffix('.json')
 c.write(out,dict(qualification=desc,data=c.sha(name),proofs=proof,choices=sorted(config),bodies=sorted(bodies),
  checked=tests,bytes=name.stat().st_size,original=int(old['head'].size)))
 c.stamp('frozen',c.sha(out),len(proof),name.stat().st_size)
def warmed(receipt):
 z=c.item(c.pinned(OUT/'roles.json',receipt));c.insist(z['qualification']==pinned())
 u=improved(PROPOSAL)
 keys=list(z['proofs']);values=c.read(c.pinned(OUT/'roles.npz',z['data']),*keys)
 for k,v in values.items():c.insist(c.digest(live.take(u.bank,v).astype('i2'))==z['proofs'][k])
 u.positions={k:values[k]for k in z['choices']}
 u.bodies={k:values[k]for k in z['bodies']}
 return u
def orders(u,name,pool,ix):
 if name=='only':ids=u.bodies[pool][ix]
 else:ids=opportunity.admit(u.positions[name][ix],u.bodies[pool][ix])
 return live.take(u.bank[ix],ids)
def assess(receipt):
 u=warmed(receipt);r=qcap.imports();data={}
 for name in PANELS:
  a=signed(r,u,name)
  records={};bodies={}
  for choice in u.positions:
   records[choice]=profile(r,a,u,choice,orders(u,choice,'union',a.ix))
  if name=='supported_late':
   for choice in ('only','joint_-0.5','breadth_-0.5','pricing_-0.5','direction_-0.5'):
    bodies[choice]={}
    for k in u.bodies:
     arr=orders(u,choice,k,a.ix)
     bodies[choice][k]=profile(r,a,u,choice,arr)
  data[name]=dict(cohort=a.t.summary,identity=r.signature(a.d),records=records,bodies=bodies)
  c.stamp('scored',name,len(records))
 p=OUT/'roles_metrics.json'
 c.write(p,dict(receipt=receipt,panels=data));c.stamp('done',c.sha(p))
 view(data)
 print('body    ante    joint    breadth    pricing    direction')
 for k in u.bodies:print(k,*[round(q[k]['scores']['map10'],6)for q in bodies.values()])
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze_new()
 elif sys.argv[1]=='score':assess(sys.argv[2])
 else:raise ValueError('expected freeze or score')

