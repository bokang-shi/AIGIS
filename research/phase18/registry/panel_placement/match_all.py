"""Complete stored parity of the standalone helper, plus the matched all-supported control."""
from challenge import *
from reconstruct import reconstruct
from apply import service,cut,rss
from extend import guard
import temporal_placement18 as helper
HELP='494be8288e7eb9388861bb7a7b6737650796e1d52fa2a14d135c85f1dcd77d81'
def proof():
 safe_placement()
 return dict(service=EXT,procedure=sha(HERE/'STRICT.md'),source=sha(Path(__file__)),helper=sha(pinned(Path(helper.__file__),HELP)))
def stress(m,d):
 failures=[]
 ix=np.r_[np.linspace(0,len(d.origin)-1,16,dtype='i4'),[1,7,7,1]]
 orders=cut(d.orders,ix);refine=d.direct[ix];forecast=cut(d.forecast,ix)
 def reject(key,body=refine,original=orders,packet=forecast,**options):
  try:helper.apply(m,body,original,packet,**options)
  except ValueError:failures.append(key)
  else:raise ValueError('failed to reject '+key)
 reject('mismatch',body=refine[:,::-1])
 invalid=refine.copy();invalid[:,0]=-1;reject('negative',body=invalid)
 invalid=refine.copy();invalid[:,0]=invalid[:,1];reject('duplicate',body=invalid)
 invalid=refine.copy();invalid[:,0]=np.flatnonzero(~m.known)[0];reject('support',body=invalid)
 reject('bad policy',rule='empty')
 reject('bad mask',eligible=np.zeros(len(ix),'i1'))
 reject('history projection',packet={**forecast,'supplement':np.full_like(forecast['supplement'],-2)})
 reject('unclear alias',packet={**forecast,'safe':np.zeros(len(ix),bool)})
 reject('no order',original={})
 reject('negative unsupported address',packet={**forecast,'legacy':np.full_like(forecast['legacy'],-1)})
 reject('missing molecule',body=refine[:-1])
 allalias={**forecast,'safe':np.zeros(len(ix),bool),'matches':np.ones((len(ix),3),bool)}
 exact=0
 for rule in helper.RULES:
  unchanged=helper.apply(m,refine,orders,allalias,rule=rule)
  mapped=helper.apply(m,refine,orders,forecast,rule=rule)
  flag=np.arange(len(ix))%3==0
  mixed=helper.apply(m,refine,orders,forecast,rule=rule,eligible=flag)
  for k in ORDERS:
   same(unchanged[k],orders[k]);same(mixed[k][~flag],orders[k][~flag]);same(mixed[k][flag],mapped[k][flag])
  for i in range(len(ix)):
   one=slice(i,i+1)
   out=helper.apply(m,refine[one],cut(orders,one),cut(forecast,one),rule=rule)
   for k in ORDERS:same(out[k],mapped[k][one]);exact+=out[k].size
 return dict(rejected=failures,singleton=exact,masks=exact,aliases=exact)
def match(m,d):
 targets={}
 with np.load(SAVE/(d.name+'_service.npz'),allow_pickle=False)as p,np.load(SAVE/(d.name+'_extension.npz'),allow_pickle=False)as v:
  same(p['origin'],d.origin);same(v['origin'],d.origin)
  for rule in helper.RULES:
   targets[rule]={k:(p[k]if rule=='protected'else v[k+'__'+rule])for k in ORDERS}
 count=0
 for start in range(0,len(d.origin),256):
  sl=slice(start,start+256)
  originals=cut(d.orders,sl)
  b=d.direct[sl];before={k:v.copy()for k,v in originals.items()}
  packet=cut(d.forecast,sl)
  for rule,expected in targets.items():
   got=helper.apply(m,b,originals,packet,rule=rule)
   for k in ORDERS:
    same(got[k],expected[k][sl]);same(originals[k],before[k]);count+=got[k].size
 info=stress(m,d)
 stamp('parity',d.name,count,info,'peak',rss())
 return dict(positions=count,**info)
def all_supported(m,d):
 insist(d.name=='supported_late')
 body=d.direct;panel=d.forecast
 merged=m.replace(body,body,panel)
 d.orders={'every':body}
 controls,ix=reconstruct(d,m,'every',merged)
 growth={'original':body,'combined':merged}
 for k,values in controls.items():
  if k=='strict_padding':same(values,merged)
  else:growth[k]=values
 growth['response']=guard.apply(body,body,panel,m.axes,m.known,m.compatible,'third','observed')
 growth['strict']=d.facts['strict_restricted']
 growth['strict_combined']=d.reference['strict_restricted']
 for start in range(0,len(body),256):
  sl=slice(start,start+256)
  out=helper.apply(m,body[sl],{'every':body[sl]},cut(panel,sl))
  same(growth['head'][sl],out['every'])
 for k,v in growth.items():
  valid(v,m.known)
  if not k.startswith('strict'):same(v[~m.compatible[body]],body[~m.compatible[body]])
 p=SAVE/'direct.npz';save(p,dict(origin=d.origin,swap=ix.astype('i4'),**growth))
 return dict(data=sha(p),shape=list(body.shape),cases=list(growth),bytes=p.stat().st_size)
def main():
 inputs=proof();m=service(tables());allchecks={}
 for k in CASES:
  d=material(m,k)
  allchecks[k]=match(m,d)
  if k=='supported_late':direct=all_supported(m,d)
 p=SAVE/'match_all.json'
 write(p,dict(inputs=inputs,complete=allchecks,direct=direct))
 stamp('all checked',sha(p),'peak',rss())
if __name__=='__main__':main()

