"""Pilot exposure correction, biological support and alternative placement."""
from partner_stack18 import *
from partner_rules18 import existing,displace,keep_positions,outer,masked,take,audit
from score18 import _pair_rank,_query_metrics
def evidence(name,obj):
 prior=sm.read(DATE/f'presence/{name}.npz','full','coverage','early','annotations','fit_sha256')
 hist=sm.read(DATE/f'reference/{name}.npz','selection_count','fit_sha256')
 meta=sm.load(OUT/name/'ready.json')['proof']
 assert str(prior['fit_sha256'])==str(hist['fit_sha256'])==SOURCES[name]
 assert sm.sha(DATE/f'presence/{name}.npz')==meta['presence'] and sm.sha(DATE/f'reference/{name}.npz')==meta['reference']
 seen=np.bincount(obj.ids['dominant'][:,:10].ravel(),minlength=N)
 n=np.log1p(hist['selection_count']).astype('f')
 e=prior['full'];b=prior['coverage'];old=prior['early']
 return dict(frequency=n,opportunities=e,rarity=n-.72*np.log1p(seen).astype('f'),
    historical=.5*n+e,balanced=.62*n+.85*e-.65*b,early=.6*n+.86*old-.52*b,
    propensity=.78*n+1.2*e-.85*b-.55*np.log1p(seen),
    calls=old+e+.85*b,overlap=np.log1p(seen),neutral=np.zeros(N,'f'))
def candidate_study(obj,q,name):
 proposals=evidence(name,obj)
 choices={}
 for arm,bank in [('one','dominant'),('raw','positive'),('bio','untrained')]:
  source=obj.ids[bank];weights=obj.score[bank].astype('f')
  j=np.arange(len(source))[:,None]
  prior=np.log1p(np.arange(source.shape[1]))[None,:]
  for code,u in proposals.items():
   for method,gamma in [('soft',1.),('hard',2.5)]:
    if arm!='one'and code not in ('historical','balanced','propensity'):continue
    if code=='neutral' and method=='hard':continue
    score=weights+.0*prior+gamma*u[source]
    order=np.argsort(-score,axis=1,kind='stable')[:,:30]
    choices[arm+'_'+method+'_'+code]=take(source,order)
 return choices

def profile(s,q,combo,d,obj):
 base=combo['depth_four'];alt=combo['corrected'];src=q['driver']
 choices=candidate_study(obj,src,s.name)
 cases=s.scopes['held_only']
 t=s.t[cases];p=s.q[cases];y=s.y[cases]
 prior=_pair_rank(base,p,t)
 ref=_pair_rank(q['nominees'],p,t)
 axis=sm.read(REG/'full/axis.npz','acc')['acc']
 rows=[];o=observations(s)
 x,hit,sign,best,position,strongest=existing(base,s.direct,q['u'],q['c'])
 risk=hit*(.54+.75*sign)*np.where(x,1.,1.18)+.037/position**1.08
 lock=(x&(x.cumsum(1)==1))|(~x&((~x).cumsum(1)==1))
 for k,table in choices.items():
  order=table[src]
  offer=masked(base,order)
  r=_pair_rank(offer,p,t)
  assert not np.any((prior>0)&(r>0))
  for budget in [2,4,8]:
   active=(r>0)&(r<=budget)&(y==1)
   h=np.bincount(t[active],minlength=N)
   top=np.argsort(-h)
   rows.append(dict(method=k,budget=budget,active=int(active.sum()),weak=int(((r>0)&(r<=budget)&(y==0)).sum()),
     lead=str(axis[top[0]]),n=int(h[top[0]]),after=int(h[top[1:]].sum()),outside=int((active&(ref==0)).sum()),
     Tlow=int((active&(best[p,1]<.05)).sum()),Tstrong=int((active&(best[p,1]>.18)).sum())))
 tsv(OUT/'prot0/rescale.tsv',rows)
 df=pd.DataFrame(rows)
 for m in (2,4,8):
  print('slots',m)
  print(df[df.budget==m].nlargest(7,'active').to_string(index=False))
 return choices
if __name__=='__main__':
 s,ctrl,q,obj,info=query('prot0',True)
 profile(s,q,ctrl,info,obj)
