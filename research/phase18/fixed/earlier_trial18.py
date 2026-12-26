"""Historical benchmark parity, single-route comparators and opportunities.

No newer prediction enters the earlier benchmark. The later development
orders remain the same for every pooled difference reported here.
"""
from earlier_register18 import *
from rank_functions18 import difference
from winner_axis18 import references,OLD
def metrics0(a,rankings,scope):
 earlier=a['orig']
 old=metrics(a,earlier)
 full=bank(True)
 registered,ids=references()
 later=registered['observed__enter']
 extend=lambda x:np.vstack((later,x))
 expected=metrics(full,extend(earlier))
 assert abs(expected['map10'][full['n']>0].mean()-.7577923104863856)<1.e-12
 summary=[];subgroups=[]
 for name,x in rankings.items():
  validate(x,a['ok'])
  m=metrics(a,x)
  summary.append(difference(a,m,old,name,'original',np.ones(E,bool),'earlier'))
  summary.append(difference(full,metrics(full,extend(x)),expected,name,'observed',np.ones(ALL,bool),'pooled'))
  for s,keep in scope.items():
   if np.any(keep):subgroups.append(difference(a,m,old,name,'original',keep,s))
 return summary,subgroups
def scopes(a,z):
 return dict(clean=z['clean'],historical=z['access'],distant=a['sim']<.50,novel=a['sim']<.35,
       multiple=a['n']>1,single=a['n']==1,measured_weak=a['nw']>0,
       sparse=(a['signed'][:,a['sparse']]>0).any(1),kinase=(a['signed'][:,a['family']=='Kinase']>0).any(1),
       **{f'fold{k}':a['fold']==k for k in range(4)})
def opportunities(a,z,views=None):
 orders=a['orig']
 actual=metrics(a,orders)
 signal=labels(a,orders)
 native=labels(a,z['native'])
 selected=(signal>0).sum(1)
 available=(native>0).sum(1).clip(max=10)
 uncovered=np.maximum(a['n']-available,0)
 denominator=a['n']
 assert (available>=selected).all()
 gaps=dict(ordering=selected/denominator-actual['map10'],admission=(available-selected)/denominator,
   nomination=(denominator.clip(max=10)-available)/denominator,over_budget=np.maximum(denominator-10,0)/denominator)
 assert np.allclose(actual['map10']+sum(gaps.values()),1.)
 rows=[]
 for scope,mask in {'all':np.ones(E,bool),**scopes(a,z)}.items():
  total=mask.sum()
  if not total:continue
  r=dict(scope=scope,queries=total,groups=len(np.unique(a['groups'][mask])),active=denominator[mask].sum(),weak=a['nw'][mask].sum(),
    misses=(~(signal[mask,0]>0)).sum(),weak_first=(signal[mask,0]<0).sum(),
    within_ten=((selected>0)&(signal[:,0]<=0)&mask).sum(),
    within_46=((available>0)&(selected==0)&mask).sum(),not_available=((available==0)&mask).sum(),
    active_outside=uncovered[mask].sum(),current=actual['map10'][mask].mean())
  for k,v in gaps.items():
   r[k]=v[mask].sum();r[k+'_pooled_effect']=v[mask].sum()/18164
  if views is not None:
   union=np.zeros((E,TGT),bool);ii=np.arange(E)[:,None]
   for x in views.values():union[ii,x]=True
   extra=((a['signed']>0)&union).sum(1).clip(max=10)
   r['union_recovered']=(mask&(available==0)&(extra>0)).sum()
  rows.append(r)
 return rows
def load_inputs():
 paths=files();manifest=json.loads(CHECK.read_text())
 assert manifest['code']==sha(HERE/'earlier_register18.py') and manifest['pins']==PINS
 assert manifest['files'][EXPORT.name]==sha(EXPORT)
 d=read(EXPORT)
 a=earlier_bank()
 np.testing.assert_array_equal(select(d['native'],d['activation'],d['ranking']+d['boost']),a['orig'])
 return a,d,paths
def run():
 a,z,paths=load_inputs()
 alternatives={'original':a['orig']}
 old=read(paths['early_order.npz'],'solo','balanced','high','shuffled')
 for name,c in old.items():alternatives['study_'+name]=c[S]
 for name in ('prior','witness','leader','solo'):
  trace=read(paths['start_'+name+'.npz'],'ids','value')
  np.testing.assert_array_equal(trace['ids'][S],z['native'])
  v=trace['value'][S]
  alternatives['existing_'+name]=select(z['native'],v[:,:,0],v[:,:,1])
 np.testing.assert_array_equal(alternatives['existing_solo'],alternatives['study_solo'])
 for model in ('broad','general','heads'):
  label='rank_'+model
  alternatives['earlier_'+model]=read(BANK/'bank_dev.npz',label)[label][S]
 peaks=opportunities(a,z,alternatives)
 scores,parts=metrics0(a,alternatives,scopes(a,z))
 stem='earlier_original'
 done(stem,[table(stem+'_'+key,t)for key,t in [('comparators',scores),('subgroups',parts),('opportunity',peaks)]],
    identities=sha(CHECK),hold=OLD,source=sha(Path(__file__)),frozen=sha(EXPORT),
    note='Single-query archived paths only. Different earlier models are historical references. Mixed-vintage development. No implication of an independent or time-forward result.')
 print(peaks[0])
 for r in scores:
  if r['scope']=='earlier':print(r['policy'],*[round(r[k],7)for k in ('map10','map10_delta','active_delta','weak_delta')])
if __name__=='__main__':run()

