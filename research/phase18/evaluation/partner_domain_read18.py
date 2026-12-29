"""Opportunity among unsupported nominees with no Pfam to a historical donor.

These restricted scores are NOT mixed-catalogue predictions.
"""
from partner_evaluate18 import *
from partner_service18 import donor_credit,aggregate
from score18 import _pair_rank,_query_metrics
def domain_source(name):
 root=OUT/name
 verified=root/'domain/ready.json'
 d=sm.load(verified)
 assert d['code']==sm.sha(H/'partner_domain18.py')and d['lock']==audit()
 assert d['guard']==sm.GATE and d['axis']==sm.AXIS and d['arm']==name
 assert d['source']==sm.sha(root/'ready.json')
 for k,v in d['files'].items():assert sm.sha(verified.parent/k)==v
 file=verified.parent/'domain.npz'
 z=sm.read(file,'group','donors','axis_sha256','fit_sha256',*d['ids'])
 assert str(z['axis_sha256'])==sm.AXIS and str(z['fit_sha256'])==SOURCES[name]
 g=z['group'];donors=z['donors']
 sm.same(np.sort(donors),np.flatnonzero(g==2))
 assert d['recipient_count']==(g==0).sum()
 for k,v in d['ids'].items():
  assert sm.stamp(z[k])==v and z[k].shape==(len(donors),48)
  assert (g[z[k]]==0).all()
  assert (np.diff(np.sort(z[k],axis=1),axis=1)>0).all()
 return g,donors,{k:z[k]for k in d['ids']},sm.sha(verified)
def pooled(array,ix,mass):
 n=len(ix)
 ranking=np.empty((n,12),'i2')
 for j in range(0,n,640):
  sl=slice(j,j+640)
  pool=array[ix[sl,:6],:24]
  w=mass[sl,:6,None]/np.arange(1.,25.)[None,None,:]**.82
  ranking[sl]=aggregate(pool,w,len(pool),12)[0]
 return ranking
def assessment(name):
 g,d,inputs,proof=domain_source(name)
 obj,ids,v,z,receipt=source(name)
 s=verify(name,obj,z,receipt)
 sm.same(d,obj.d);sm.same((g==2),s.direct)
 q,donor=obj.eligible(ids,v)
 scores=donor['positive']
 o=np.argsort(-scores,axis=1,kind='stable')
 ix=np.take_along_axis(q,o,1)
 mass=np.take_along_axis(scores,o,1)
 sm.same(ix[:,0],obj.first(ids,v))
 # No routing by outcome class, molecule source or evaluation roster.
 eligible=g[s.t]==0
 Q=s.q[eligible];t=s.t[eligible];y=s.y[eligible]
 assert len(Q)>0 and y.any()
 print(name,'unlinked',np.unique(g[s.t],return_counts=True),'active',np.bincount(g[s.t],weights=s.y))
 names=assets()[1]['acc'];ref=_pair_rank(z['ids'],Q,t)
 usable=g[z['ids']]==0
 stable=np.argsort(~usable,axis=1,kind='stable')[:,:48]
 base=np.where(np.take_along_axis(usable,stable,1),np.take_along_axis(z['ids'],stable,1),-1)
 incoming=_pair_rank(base,Q,t);approved=usable.sum(1)
 rows=[]
 def assess(k,array):
  hit=_pair_rank(array,Q,t)
  m=_query_metrics(s.n,Q,y,hit)
  ap=m['map10_all'][m['active']>0]
  for dep in (1,3,10,32,48):
   if dep>array.shape[1]:continue
   goal=(y==1)&(hit>0)&(hit<=dep)
   original=(y==1)&(incoming>0)&(incoming<=dep)
   rejected=(y==0)&(hit>0)&(hit<=dep)
   gain=goal&~original
   rise=level(N,t[gain]);fav=np.argsort(-rise,kind='stable')
   first=int(rise[fav[0]])
   rows.append(dict(panel=s.name,rule=k,depth=dep,original_complete=count(approved>=dep),positive=len(ap),active=count(y),weak=count(y==0),
      MAP10=ap.mean(),A=count(goal),W=count(rejected),added=count(gain),lost=count(original&~goal),
      outside160=count(goal&(ref==0)),targets=len(np.unique(t[goal])),top=names[fav[0]]if first else'',first=first,
      residual=count(gain)-first,next=names[fav[1]]if rise[fav[1]]else'',second=int(rise[fav[1]])))
 assess('receiver_160_filtered',base)
 for k,table in inputs.items():
  assess(k,table[ix[:,0]])
  if k in ('disjoint','report','pooled','balanced','dated','direct','specific','affinity'):
   assess('vote_'+k,pooled(table,ix,mass))
 frame=pd.DataFrame(rows)
 print(frame[frame.depth==10].sort_values('MAP10',ascending=False).round(6)[['rule','MAP10','A','W','added','lost','targets','outside160','top','first','next','second']].to_string(index=False))
 f=OUT/name/'domain/assessment.tsv';tsv(f,rows)
 sm.dump(f.with_suffix('.json'),dict(inputs=proof,receipt=receipt,code=sm.sha(H/'partner_domain_read18.py'),
     scoring=sm.sha(H/'score18.py'),queries=s.n,sha=sm.sha(f)))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('names',nargs='+',choices=tuple(SOURCES))
 for name in p.parse_args().names:assessment(name);gc.collect()
