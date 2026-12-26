"""Which role contributes a measured weak interaction when the other is active?"""
from rank_guard_ci18 import *

def components(s,x,v):
 rank=sc._pair_rank(v,s.q,s.t)[x.p]
 hit=rank>0
 j=x.unit
 def seen(mask):return level(x.n,j[hit&mask])>0
 wd=seen(x.direct&~x.active)
 wt=seen(~x.direct&~x.active)
 ad=seen(x.direct&x.active)
 at=seen(~x.direct&x.active)
 return dict(direct_bad=(x.d==0)&wd&at,transfer_bad=(x.u==0)&wt&ad,dual=ad&at)

def role_sources(s,x,v,ref,role,active):
 t=s.t[x.p]
 r=sc._pair_rank(v,s.q,s.t)[x.p];old=sc._pair_rank(ref,s.q,s.t)[x.p]
 hit=r>0;past=old>0
 own=x.direct==role
 def seen(mask):return level(x.n,x.unit[hit&mask])>0
 def old_seen(mask):return level(x.n,x.unit[past&mask])>0
 other=seen(~own&x.active)
 ok=x.known&other
 eligible=(x.d if role else x.u)
 good=ok&((eligible>0)==active)
 crit=own&(x.active==active)
 before=old_seen(crit);now=seen(crit)
 base_other=old_seen(~own&x.active)
 keep=good&now&~(before&base_other)
 mask=crit&hit&keep[x.unit]
 r0=r[mask]
 ii=s.q[x.p[mask]]
 side_rank=(s.direct[v]==role).cumsum(1)[ii,r0-1]
 def summarize(z):return count(level(x.n,x.unit[mask][z])>0)
 return dict(units=count(keep),already_own=count(keep&before),already_complement=count(keep&base_other),
     single=count(keep&(level(x.n,x.unit[mask])==1)),first=summarize(side_rank==1),
     head=summarize(r0==1),second=summarize(side_rank==2),beyond=summarize(side_rank>=3))

def compare_one(s,x,a,b,method,base):
 first=components(s,x,a);ref=components(s,x,b)
 rows=[]
 for which,role in (('direct_bad',True),('transfer_bad',False),('dual',None)):
  active=role is None
  ok=x.dual if active else x.known
  qa=x.q[ok];study=x.study[ok]
  docs=inverse(study);w=1./np.bincount(docs)[docs]
  hit=first[which][ok];old=ref[which][ok]
  delta=hit.astype(float)-old
  per,p_lo,p_hi=cluster(delta,x.component[ok],w)
  for direct in (True,False):
   if role is not None and role!=direct:continue
   item=role_sources(s,x,a,b,direct,active)
   assert item['units']==count(hit&~old)
   rows.append(dict(panel=s.name,method=method,reference=base,criterion=which,direct=int(direct),documents=len(np.unique(study)),
       queries=len(np.unique(qa)),observations=len(qa),current=count(hit),prior=count(old),increase=count(hit&~old),decrease=count(old&~hit),
       equal_paper=float(w@hit/w.sum()),change=per,lo=p_lo,hi=p_hi,**item))
 return rows
def main():
 m=signature();card=sm.load(H/'guard_parity.json');rows=[]
 for name in HELD:
  s,d,inputs=data(name,m);x=observations(s)
  orders=ledger(s,d,inputs,card)
  for a,b in [('teacher','breadth'),('teacher','omission'),('guard_fixed','teacher'),
       ('guard_fixed','breadth'),('guard_fixed','omit_guard_fixed'),('guard_active','breadth')]:
   rows+=compare_one(s,x,orders[a],orders[b],a,b)
  del s,d,x,orders;gc.collect()
 path=H/'guard_direction.tsv';tsv(path,rows)
 logjson(H/'guard_direction_sources.json',dict(guard=GATE_SHA,axis=FULL,results=sha(path),parity=sha(H/'guard_parity.json'),
   code=sha(Path(__file__)),scorer=sha(H/'rank_guard_ci18.py')))
if __name__=='__main__':main()
