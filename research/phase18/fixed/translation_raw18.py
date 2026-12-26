"""Historical source transfer, full-axis diagnostic before integration.

All measured signs are queried only after the corresponding predictions,
nominees and input identities are sealed. This report never influences a fit.
"""
from rank_functions18 import *
import translation_attach18 as att
from series_paths18 import digest
DIRECT=[('channel','measured'),('channel','binary'),('channel','reassigned'),('binary','measured'),('reassigned','measured')]
def choices(z):
 r=json.loads(att.TRACE.read_text())
 assert r['models']==[sha(att.fit.meta(h))for h in att.VARIANTS]and r['source']==sha(HERE/'translation_attach18.py')
 assert r['files'][att.ALLCAND.name]==sha(att.ALLCAND)and r['held_labels']==0
 m=read(att.ALLCAND)
 for name in ('packed','reverse'):np.testing.assert_array_equal(m[name],z[name])
 assert tuple(m['arms'])==att.VARIANTS and tuple(m['roles'])==att.ROUTES and tuple(m['columns'])==att.EVIDENCE
 return m
def original(z,m,a):
 base=(RUN/'inputs/fixed'if ON_CX3 else OUT)/'scores.npz'
 assert sha(base)=='aac6555922b53e7e34a1889aff83751e3cf8776d1857e1663ce91a76ed31ce18'
 ids=read(base,'ids')['ids'];rev=m['reverse'][np.arange(N),a['fold']]
 old=take(m['packed'],rev)
 np.testing.assert_array_equal(np.where(rev>=0,old,-1),ids)
 validate(ids,a['ok'],pad=True)
 return ids
def raw_scores(m,a,idx,sources):
 orders={};width=att.EXTEND;axis=m['axis']
 for i,arm in enumerate(att.VARIANTS):
  for j,policy in enumerate(att.ROUTES):orders[arm+'__'+policy]=m['top'][:,i,j,:10]
 metrics0={key:metrics(a,o)for key,o in orders.items()}
 full=np.ones(N,bool);legacy=metrics(a,a['orig'])
 sparse=(a['signed'][:,a['sparse']]>0).any(1)
 masks={'all':full,'sparse':sparse,'distant':a['sim']<.5,'novel':a['sim']<.35,
  'multiple':a['n']>1,'kinase':(a['signed'][:,a['family']=='Kinase']>0).any(1)}
 rates=[];comparisons=[]
 for key,metric in metrics0.items():
  arm,policy=key.split('__')
  rates.append(difference(a,metric,legacy,key,'legacy',full,'all'))
  rivals=[v+'__'+policy for u,v in DIRECT if arm==u]
  if policy=='mixture':rivals.extend(arm+'__'+v for v in att.ROUTES[:-1])
  for ref in rivals:
   for scope,mask in masks.items():
    if scope!='all'and not(policy=='mixture'and arm=='channel'):continue
    comparisons.append(difference(a,metric,metrics0[ref],key,ref,mask,scope))
 supplied=[]
 for name,x in [('primary',idx)]+[(f'consensus_{k}',m['extra'][:,:k])for k in (10,24,48,72,96,width)]+[(u+'__'+v,m['top'][:,i,j])for i,u in enumerate(att.VARIANTS)for j,v in enumerate(att.ROUTES)]:
  validate(x,a['ok'],pad=name=='primary')
  novel=np.ones_like(x,bool)
  for i in range(0,N,1024):novel[i:i+1024]=~(x[i:i+1024,:,None]==idx[i:i+1024,None,:]).any(2)
  lab=labels(a,x)
  for s,mask in masks.items():
   if s!='all'and not name.startswith('consensus_'):continue
   known=(lab>0)&novel;weak=(lab<0)&novel;positive=a['n']>0
   hits=(labels(a,idx)>0).sum(1);all_hits=hits+known.sum(1)
   supplied.append(dict(method=name,scope=s,queries=int(mask.sum()),positives=int((mask&positive).sum()),
     active=int((lab[mask]>0).sum()),weak=int((lab[mask]<0).sum()),extra=int(novel[mask].sum()),
     extra_active=int(known[mask].sum()),extra_weak=int(weak[mask].sum()),
     primary_active=int(hits[mask].sum()),total_active=int(all_hits[mask].sum()),
     gained_queries=int((mask&(hits==0)&(all_hits>0)).sum()),
     total_supported=int((mask&(all_hits>0)).sum()),oracle10=float((all_hits[mask&positive].clip(max=10)/a['n'][mask&positive]).mean())))
 signs=[];q,t=np.where(a['signed']!=0);y=a['signed'][q,t]>0
 lookup=np.full(TGT,-1,'i4');lookup[axis]=np.arange(len(axis));where=lookup[t];assert (where>=0).all()
 measured={arm:block[q,2,where]for arm,block in zip(att.VARIANTS,sources)}
 for scope,keep in [('all',full[q]),('already_nominated',(idx[q]==t[:,None]).any(1)),('unproposed',~(idx[q]==t[:,None]).any(1)),('sparse',a['sparse'][t]),
   ('kinase',a['family'][t]=='Kinase'),('distant',a['sim'][q]<.5),('novel',a['sim'][q]<.35)]:
  signals={name:s[keep]for name,s in measured.items()}
  signs.extend(compare_predictions(signals,DIRECT,y[keep],q[keep],t[keep],a['groups'],scope))
 return dict(scores=rates,comparisons=comparisons,signs=signs,supply=supplied)
def run():
 assert ON_CX3
 start=time.time()
 z,bank0,q,receipts=att.verify();m=choices(z);a=bank();ids=original(z,m,a)
 rows=raw_scores(m,a,ids,q);files=[table('translation_raw_'+k,v)for k,v in rows.items()]
 done('translation_raw',files,attachment=sha(att.TRACE),models=receipts,bank=sha(BANK/'bank_later.npz'),
     cohort=sha(att.RECEIPT),source=sha(Path(__file__)),seconds=time.time()-start,labels='development diagnostic only',
     warning='Original source transfer. Historical B contains positives only and W labels are coarse proxies. Direct component comparison only.')
 log('transfer results',max(rows['scores'],key=lambda r:r['map10']))
if __name__=='__main__':run()
