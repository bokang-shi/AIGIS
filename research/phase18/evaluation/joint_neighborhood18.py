"""Replay a real input perturbation on fixed, previously committed query features."""
from joint_full_dry18 import *
import joint_lineage18 as lineage
import joint_context18 as context
import joint_context_vote18 as intervention
from joint_broad_identity18 import canonical
from pathlib import Path
import json
ART=Path.home()/'Documents/Ballester-runtime/aigis/phase18_2026-12-25'
REMOTE=ART/'remote'
SUB=REMOTE/'private-results/smokeRelated1.json'
WHOLE=REMOTE/'publication/results/market/ensemble-af5af7fab2f44bfe/orders.json'
def fixture():
 r=jsonread(L/'integrated/raw.json')
 m=L/'integrated/raw.npz'
 assert r['scores']==sha(m)
 live=read(m)
 assert sha(ROOT/'test.json')==RECIPE and sha(ROOT/'fixture.npz')==jsonread(ROOT/'test.json')['fixture']
 x=read(ROOT/'fixture.npz')
 library()
 service=Complete.__new__(Complete);service.version='exercise'
 service.acc=x['acc'];service.known=x['known'];service.rules=policy
 contract=jsonread(HERE/'joint_supported_models.json')
 service.direct=SimpleNamespace(inverse={k:j for j,k in enumerate(service.acc)},fit=Response(L/'fit',contract['heads'],1),library=Base(service.acc,service.known))
 service.discovery=independent(D/'first_study',threads=1)
 assert list(live['query_id'])==[v['query_id']for v in lab(ROOT/'input.tsv')]
 x=dict(x,ids=live['ids'],features=live['features'],positions=live['positions'],views=live['first'])
 batch=prepare(service,x,np.arange(len(live['query_id'])))
 for k in ('solo','ballot'):np.testing.assert_array_equal(live[k],batch[k])
 return service,x,list(live['query_id'])
def evaluate(service,x,lookup,items):
 selected=np.array([lookup.index(i['query_id'])for i in items])
 batch=prepare(service,x,selected)
 z=service.analyze(batch)
 anchor,orders,trace,b=z
 compare=np.array([[service.direct.inverse[t]for t in row['base']]for row in items])
 print('whole parity',len(items),int((orders['broad_spare']!=compare).sum()))
 np.testing.assert_array_equal(orders['broad_spare'],compare)
 return dict(selected=selected,items=items,anchor=anchor,orders=orders,trace=trace,batch=b)
def predict(source,focus,service):
 raw=source['batch'];trace=source['trace'];orders=source['orders']
 reps,group,_=canonical(*raw['entries'][1:])
 inverse=np.full(len(group),-1,'i4');inverse[reps]=np.arange(len(reps))
 shadow=group[focus]
 p=trace['peers'][focus]
 near=np.where(p<0,-1,inverse[p])
 assert np.array_equal(p<0,near<0)
 sim=trace['weights'][focus]
 a=raw['positions'][reps]
 history=lineage.history(a[:,0],a[:,1],raw['ballot'][reps],raw['solo'][reps],service.known,None,control='exact')
 early=np.asarray([[service.direct.inverse[t]for t in source['anchor']['early'][i]['order']]for i in focus])
 first=raw['ballot'][focus];solo=raw['solo'][focus]
 roles=lineage.predict(history,orders['correct'][focus],orders['broad'][focus],early,first,solo,
    trace['confidence'][focus],near,sim,shadow,batch=32)
 slate=dict(correct=orders['correct'][focus],broad=orders['broad'][focus],first=first,
    exact_rank=roles['rank'],exact_visible=roles['visible'],exact_preserve=roles['preserve'])
 pool=context.reduce_bank(raw['views'][reps],service.known)
 v,z=context.predict(context.reduce_bank(raw['views'][focus],service.known),context.reference(pool),near,sim,shadow,batch=32)
 return slate,v,z
def cross(a,b,known):
 return intervention.place(known,a[0],b[1],b[2],np.ones(len(a[0]['broad']),bool))
def diff(x,y):
 return dict(rows=int((x!=y).any(1).sum()),positions=int((x!=y).sum()),membership=int((np.sort(x,1)!=np.sort(y,1)).any(1).sum()))
def summary():
 service,x,lookup=fixture()
 short=jsonread(SUB)['results'];long=jsonread(WHOLE)['broad_spare_peers_deadline']
 u=evaluate(service,x,lookup,short);w=evaluate(service,x,lookup,long)
 i=np.arange(len(short));j=np.array([w['selected'].tolist().index(k)for k in u['selected']])
 for name in ('correct','broad','agreement','broad_spare'):
  print(name,diff(u['orders'][name],w['orders'][name][j]))
 for k in ('direct','confidence','weights'):
  print('drift',k,np.max(np.abs(u['trace'][k]-w['trace'][k][j])))
 a=predict(u,i,service);b=predict(w,j,service)
 for m in a[0]:print(m,diff(a[0][m],b[0][m]))
 for key in ('agreement','broad_spare'):
  matrix={}
  for name,left,right in [('SS',a,a),('SL',a,b),('LS',b,a),('LL',b,b)]:
   matrix[name]=cross(left,right,service.known)[key]
  np.testing.assert_array_equal(matrix['SS'],u['orders'][key])
  np.testing.assert_array_equal(matrix['LL'],w['orders'][key][j])
  for use in ('SS','SL','LS'):
   print(key,use,'to LL',diff(matrix[use],matrix['LL']),'from SS',diff(matrix['SS'],matrix[use]))
if __name__=='__main__':summary()

