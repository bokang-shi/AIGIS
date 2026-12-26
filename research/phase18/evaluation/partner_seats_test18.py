"""Exploratory independent routing without changes to any direct target."""
from partner_domain_read18 import *
from score18 import _pair_rank,_query_metrics
from partner_seats18 import PartnerRoles
import pandas as pd
def endpoints(name,extended=False):
 s,bank,ctrl,ids,v,u,c,slate,proof=control(name,'extended'if extended else 'base')
 g,d,z,route=domain_source(name)
 root=OUT/name
 p=(root/'routing.npz');a=(root/'domain/domain.npz')
 model=PartnerRoles(p,a,sm.load(p.with_suffix('.json'))['sha256'],sm.load(a.parent/'ready.json')['files'][a.name],SOURCES[name],g)
 sm.same(model.known,s.direct)
 for k in z:sm.same(model.unlinked[k],z[k])
 for k in bank.tables:sm.same(model.main.tables[k],bank.tables[k])
 return s,model,ctrl,(ids,v,u,c),slate,dict(inputs=proof,extra=route)
def subset(s,base,v,mask):
 q=s.q[mask];t=s.t[mask];y=s.y[mask]
 curr=_pair_rank(v,q,t);ref=_pair_rank(base,q,t)
 change=(curr>0).astype(int)-(ref>0)
 z=_query_metrics(s.n,q,y,curr);d=_query_metrics(s.n,q,y,ref)
 good=z['active']>0
 if not good.any():return np.nan,np.nan,0,0
 return z['map10_all'][good].mean(),(z['map10_all'][good]-d['map10_all'][good]).mean(),int(change[y==1].sum()),int(change[y==0].sum())
def explore(name,extended=False):
 s,m,ctrl,args,slate,proof=endpoints(name,extended)
 modes=['depth_four'] if extended else ['preserve_full_high_both','corrected']
 g=m.g
 cap=assets()[1]['acc'];x=observations(s)
 clean=exposures.held_opposite(s)[1]['cross_component_unseen']
 removal=(level(s.n,s.q[(s.y==1)&(cap[s.t]=='P03951')])==0)[s.q]
 rows=[]
 def include(key,role,arm,method,z):
  base=ctrl[key]
  q=metrics0(s,z,x)
  a,b,ac,w=subset(s,base,z,clean)
  y,gap,change,bad=subset(s,base,z,removal)
  p=_pair_rank(z,s.q,s.t);r=_pair_rank(base,s.q,s.t)
  diff=level(N,s.t,((p>0).astype(int)-(r>0))*(s.y==1))
  lead=int(np.argmax(abs(diff)))
  rows.append(dict(panel=name,incoming=key,role=role,rule=arm,policy=method,
    moved=count((z!=base).any(1)),**q,clean_a=ac,clean_w=w,clean_map=a,clean_delta=b,without_a=change,without_w=bad,without_map=y,without_delta=gap,
    lead=cap[lead]if diff[lead]else'',effect=int(diff[lead]),others=int(diff.sum()-diff[lead])))
 for key in modes:
  base=ctrl[key]
  historical=key=='preserve_full_high_both'
  u=args[:2]if historical else args
  inp=m.inputs(base,*u)
  include(key,-1,'incoming','original',base)
  # No swapping between absence and linkage to a donor Pfam.
  for role in (0,1):
   methods=('prior','sharp','one','second')
   if not historical:methods=('scored','eligible','tail','sharp','one')
   pools=['coactive','report','multiview','similarity','exposure','matched']if role else sorted(m.unlinked)
   for rule in pools:
    for method in methods:
     z=m.place(base,inp,role,rule,method)
     include(key,role,rule,method,z)
   marker(name,key,'role',role)
   data=pd.DataFrame([row for row in rows if row['incoming']==key and row['role']==role])
   print(data.sort_values('map10',ascending=False).head(5)[['rule','policy','map10','A','W','dual','clean_a','clean_w','clean_delta','without_a','without_delta','lead','effect','others']].round(6).to_string(index=False))
 f=OUT/name/'domain'/('extended.tsv'if extended else 'base.tsv')
 tsv(f,rows)
 sm.dump(f.with_suffix('.json'),dict(inputs=proof,output=sm.sha(f),
     code={k:sm.sha(H/k) for k in ('partner_domain_read18.py','partner_seats18.py','partner_seats_test18.py')}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('names',nargs='+',choices=tuple(SOURCES))
 p.add_argument('--extended',action='store_true');opt=p.parse_args()
 for name in opt.names:explore(name,opt.extended);gc.collect()
