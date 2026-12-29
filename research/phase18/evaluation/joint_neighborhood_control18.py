"""Check semantic replay and the effect of non-voters without reading outcomes."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'engine'))
from joint_neighborhood18 import *
from joint_voter_scope18 import refocus
from semantic_runtime18 import Transfer,torch
import series_rare_api18 as rare
from series_rare_replay18 import VIEWS,CLOCK,TORCH
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def state():
 service,x,lookup=fixture()
 live=read(L/'integrated/raw.npz')
 rates=ART/'publication/models/market/rates.npz'
 views=ART/'registry/union_place/inputs.npz'
 assert sha(rates)==CLOCK and sha(views)==VIEWS
 assert sha(ART/'publication/journal/route_embeddings_v1.json')==TORCH
 v=read(views,'shared','standard')
 h=read(rates,'known','site_counts','cover_standard_counts')
 np.testing.assert_array_equal(h['known'],service.known)
 prior=rare.prepare(h['site_counts'],h['cover_standard_counts'])
 app=Transfer(ART/'publication/models/transfer/route_embeddings_v1',service.known)
 e=app.project(live['dense'],live['molecular'],live['fields'])
 return SimpleNamespace(service=service,x=x,lookup=lookup,factors=e,prior=prior,
   shared=v['shared'][x['index'],:3],standard=v['standard'][x['index'],:3])
def delivery(s,b,decision,origin,focus):
 anchors,orders,trace,_=decision
 ref,groups,_=canonical(*b['entries'][1:])
 ctx=dict(peers=trace['peers'][focus],weights=trace['weights'][focus],origin=focus,reps=ref,
   group=groups,shared=s.shared[origin],standard=s.standard[origin])
 def policy_head(k):
  root=orders[k][focus]
  active=rare.predict(root,~s.service.known,s.factors,ctx['shared'][focus],ctx['standard'][focus],
    s.prior,origin=origin[focus],context=ctx)
  return dict(base=root,final=active['peers_deadline'])
 return {k:policy_head(k)for k in ('agreement','broad_spare')}
def example(s,items,focus,check=True):
 service,x,lookup=s.service,s.x,s.lookup
 origin=np.array([lookup.index(i['query_id'])for i in items])
 b=prepare(service,x,origin)
 decision=service.analyze(b)
 out={}
 for scope in ('whole','component','voters'):
  d=decision if scope=='whole'else refocus(service,decision,scope=scope)
  out[scope]=delivery(s,b,d,origin,focus)
  if check and scope=='whole':
   for attr,key in [('base','base'),('order','final')]:
    y=np.asarray([[service.direct.inverse[t]for t in items[i][attr]]for i in focus])
    np.testing.assert_array_equal(out[scope]['broad_spare'][key],y)
 return out
def check_pair(s):
 short=jsonread(SUB)['results'];long=jsonread(WHOLE)['broad_spare_peers_deadline']
 i=np.arange(len(short))
 j=np.array([[k['query_id']for k in long].index(a['query_id'])for a in short])
 u=example(s,short,i);w=example(s,long,j)
 for scope in u:
  for key in u[scope]:
   for v in u[scope][key]:
    print(scope,key,v,diff(u[scope][key][v],w[scope][key][v]),flush=True)
    if scope!='whole':np.testing.assert_array_equal(u[scope][key][v],w[scope][key][v])
    np.testing.assert_array_equal(u[scope][key][v],u['whole'][key][v])
 return u,w
if __name__=='__main__':check_pair(state())

