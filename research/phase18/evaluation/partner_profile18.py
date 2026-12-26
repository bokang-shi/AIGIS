"""First historical partner chance and complementarity checks on prot0 only."""
from partner_emit18 import *
from score18 import _pair_rank,_query_metrics
def probed(name):
 assert name=='prot0'
 obj,ids,v,d,receipt=source(name)
 ix=obj.first(ids,v)
 s=verify(name,obj,d,receipt)
 mask=s.scopes['held_only'];q=s.q[mask];t=s.t[mask];y=s.y[mask]
 ref=_pair_rank(d['ids'],q,t)
 axis=sm.read(REG/'full/axis.npz','acc')['acc']
 rows=[]
 def trace(key,x,where):
  n=len(q)
  hit=_pair_rank(x,q,t)
  for tag,new in [('all',np.ones(n,bool)),('new',ref==0),('deep',(~((ref>0)&(ref<=12))))]:
   for size in (1,3,10,32):
    active=new&(hit>0)&(hit<=size)&(y==1)
    weak=new&(hit>0)&(hit<=size)&(y==0)
    cases=np.bincount(t[active],minlength=N)
    rejected=np.bincount(t[weak],minlength=N)
    best=np.argsort(-cases,kind='stable')
    leads=','.join(f'{axis[j]}={cases[j]}/{rejected[j]}'for j in best[:5]if cases[j])
    rows.append(dict(name=name,rule=key,anchor=where,scope=tag,depth=size,active=int(active.sum()),
       weak=int(weak.sum()),targets=int((cases>0).sum()),without_two=int(cases[best[2:]].sum()),
       ratio=active.sum()/max(1,(weak.sum()+active.sum())),leaders=leads))
    if tag=='new'and size==10:print(where,key,int(active.sum()),int(weak.sum()),'w/o top2',rows[-1]['without_two'],leads)
 for key in ('dominant','historical','untrained','positive','specific','sequence','support','popular'):
  trace(key,obj.ids[key][ix,:32],'one')
  trace(key,read(s,receipt,key)[0],'several')
 path=OUT/name/'profile.tsv'
 tsv(path,rows)
 sm.dump(path.with_suffix('.json'),dict(code=sm.sha(H/'partner_profile18.py'),inputs=receipt,
   predictions=sm.sha(OUT/name/'projection/proof.json'),output=sm.sha(path)))
if __name__=='__main__':probed('prot0')
