"""Paired retrieval on signed development co-assays with role-aware denominators.

Study-specific results use one observation per study, query and target,
with both roles measured in that study. Unmeasured occupancies retain their
positions. No outcome is passed to an inference function.
"""
from pair_results18 import *
from types import SimpleNamespace

def observations(s):
 p=s.report_pair
 _,idx=np.unique(sc._groups(p,s.study),return_index=True)
 p=p[idx];docs=s.study[idx]
 unit=sc._groups(s.q[p],docs)
 _,rep=np.unique(unit,return_index=True);n=len(rep)
 row=s.q[p[rep]];origin=docs[rep]
 direct=s.direct[s.t[p]]
 a=s.y[p]==1;w=~a
 d=level(n,unit[direct]);u=level(n,unit[~direct])
 y=level(n,unit[direct&a]);z=level(n,unit[~direct&a])
 known=(d>0)&(u>0)
 dual=(y>0)&(z>0)
 assert np.all(dual<=known)
 both=(level(s.n,row[dual])>0)
 sm.same(both,level(s.n,s.q[dual_active(s)])>0)
 component=s.component[row]
 assert len(np.unique(np.column_stack([origin,component]),axis=0))==len(np.unique(origin))
 assert len(np.unique(np.column_stack([origin,s.fold[row]]),axis=0))==len(np.unique(origin))
 return SimpleNamespace(p=p,unit=unit,study=origin,q=row,component=component,n=n,active=a,direct=direct,
   known=known,dual=dual,d=y,u=z,n_direct=d,n_held=u,both=both,any_role=(y>0)|(z>0))

def quantities(s,x,v):
 p=x.p;u=x.unit;a=x.active;d=x.direct;n=x.n
 rank=sc._pair_rank(v,s.q,s.t)[p]
 hit=rank>0
 def seen(z):return level(n,u[hit&z])
 ad=seen(a&d);au=seen(a&~d);wd=seen(~a&d);wu=seen(~a&~d)
 measures=sc._query_metrics(n,u,s.y[p],rank)
 both=(ad>0)&(au>0)
 mixed=(ad+wd>0)&(au+wu>0)
 false=mixed&((wd+wu)>0)
 # A second outcome flags returning both roles when one has measured weak
 # evidence and no known active for that role.
 oneweak=((x.d==0)&(wd>0)&(au>0))|((x.u==0)&(wu>0)&(ad>0))
 return dict(both=both.astype('f8'),AP=measures['map10_all'],active=ad+au,weak=wd+wu,
      measured_both=mixed.astype('f8'),includes_weak=false.astype('f8'),one_weak=oneweak.astype('f8'),
      D_A=ad,T_A=au,D_W=wd,T_W=wu)

def cluster(y,group,weights,seed=83044,iters=2800):
 # Exchangeable positive weights apply to whole linked components.
 g=inverse(group);w=np.asarray(weights,'f8')
 num=level(int(g.max()+1),g,y*w);den=level(int(g.max()+1),g,w)
 rng=np.random.default_rng(seed);samples=[]
 for begin in range(0,iters,128):
  a=rng.standard_exponential((min(iters-begin,128),len(den)))
  samples.append((a@num)/(a@den))
 lo,hi=np.quantile(np.concatenate(samples),[.025,.975])
 return num.sum()/den.sum(),lo,hi

def contrast(s,x,test,ref,option,base):
 rows=[]
 for tag,eligible,metrics in [('dual',x.dual,('both','AP','active','weak')),
   ('both_measured',x.known,('both','weak','one_weak','measured_both','includes_weak')),
   ('studied_any',x.any_role,('AP','active','weak'))]:
  q=x.q[eligible];study=x.study[eligible];g=x.component[eligible]
  ur=inverse(q);sr=inverse(study);ns=len(np.unique(sr));nq=len(np.unique(ur))
  for metric in metrics:
   a=test[metric][eligible];b=ref[metric][eligible]
   if not np.isfinite(a+b).all():raise ValueError((s.name,tag,metric))
   delta=a-b
   if tag=='dual'and metric=='both':
    a0=(level(s.n,q,a)[x.both]>0).astype(float)
    b0=(level(s.n,q,b)[x.both]>0).astype(float)
    point,lo,hi=cluster(a0-b0,s.component[x.both],np.ones(nq))
    recovered=int(a0.sum());original=int(b0.sum())
    gains=int((a0>b0).sum());losses=int((a0<b0).sum())
   else:
    point,lo,hi=cluster(delta,g,1./level(nq,ur)[ur])
    recovered=original=gains=losses=''
   w=1./level(ns,sr)[sr]
   paper,p_lo,p_hi=cluster(delta,g,w)
   study_delta=level(ns,sr,w*delta)
   j=int(np.argmax(abs(study_delta)))
   omission=(study_delta.sum()-study_delta[j])/(ns-1)
   rows.append(dict(panel=s.name,scope=tag,metric=metric,policy=option,reference=base,
       groups=len(np.unique(g)),studies=ns,queries=nq,study_queries=len(q),
       actual=recovered,control=original,gains=gains,losses=losses,
       query_change=point,query_low=lo,query_high=hi,
       study_mean=float(a@w/ns),study_control=float(b@w/ns),study_change=paper,study_low=p_lo,study_high=p_hi,
       studies_up=count(study_delta>1.e-10),studies_down=count(study_delta< -1.e-10),
       largest_doc=int(np.unique(study)[j]),largest_doc_delta=study_delta[j],study_without_doc=omission))
 return rows

def leverage(s,x,test,ref,option,base,acc):
 a=level(s.n,x.q[x.dual],test['both'][x.dual])>0
 b=level(s.n,x.q[x.dual],ref['both'][x.dual])>0
 assert not np.any((a|b)&~x.both)
 delta=a.astype(int)-b.astype(int)
 m=dual_active(s)&(s.y==1)
 results=[]
 for role,mask in [('direct',s.direct[s.t]),('transfer',~s.direct[s.t])]:
  ok=m&mask
  t=s.t[ok];q=s.q[ok]
  assert len(np.unique(q))==x.both.sum()
  leverage0=level(AXIS,t,delta[q]/level(s.n,q)[q])
  assert np.isclose(leverage0.sum(),delta.sum())
  ordered=np.flatnonzero(level(AXIS,t))
  ordered=ordered[np.argsort(-np.abs(leverage0[ordered]),kind='stable')]
  include=x.both.copy()
  for i,key in enumerate(ordered[:5]):
   take=q[t==key]
   include[take]=False
   rest,t0,t1=cluster(delta[include],s.component[include],np.ones(include.sum()))
   results.append(dict(panel=s.name,policy=option,reference=base,role=role,rank=i+1,target=str(acc[key]),
      cases=len(take),share_adjusted_contribution=leverage0[key],contribution=int(delta[take].sum()),
      shifts_in=int((delta[take]>0).sum()),shifts_out=int((delta[take]<0).sum()),
      remaining=int(include.sum()),remaining_change=int(delta[include].sum()),
      remaining_delta=rest,lo=t0,hi=t1))
 return results


def strict(s,x,methods):
 masks=exposures.held_opposite(s)[1]
 records=[]
 for key in ('cross_bank_clean','cross_component_clean','both_banks_unseen','cross_component_unseen'):
  # Every measured held active on a retained query must pass the criterion.
  bad=(~s.direct[s.t])&(s.y==1)&~masks[key]
  clean=level(s.n,s.q[bad])==0
  take=x.dual&clean[x.q]
  active=x.both&clean
  rows=x.q[take];docs=x.study[take]
  paper=inverse(docs);npap=int(paper.max())+1
  sub={k:(level(s.n,rows,v['both'][take])[active]>0).astype(float)for k,v in methods.items()}
  for pol in ['priority','pair_reserve']:
   a='linked_'+pol
   for b in ['breadth','control_'+pol]:
    delta=sub[a]-sub[b]
    v,lo,hi=cluster(delta,s.component[active],np.ones(len(delta)))
    w=1./level(npap,paper)[paper]
    effect,p_lo,p_hi=cluster(methods[a]['both'][take]-methods[b]['both'][take],x.component[take],w)
    records.append(dict(panel=s.name,scope=key,policy=a,reference=b,queries=count(active),groups=len(np.unique(x.component[take])),
      study_queries=count(take),studies=npap,actual=int(sub[a].sum()),control=int(sub[b].sum()),change=int(delta.sum()),
      effect=v,lo=lo,hi=hi,study_effect=effect,study_lo=p_lo,study_hi=p_hi))
 return records

def run(name,m,runs):
 s,ids,b=validated_roster(m,name)
 x=observations(s)
 _,ax,_,_=assets()
 methods={'breadth':quantities(s,x,b)}
 keys=('priority','pair_reserve','joint_head')
 for name0,block in [('linked',1),('control',7)]:
  top=reconstruct(s,m,ids,b,[runs[j]for j in range(block,block+5)])
  for k in keys:methods[name0+'_'+k]=quantities(s,x,top[pr.POLICIES.index(k)])
  del top
 records=[];effects=[]
 for k in keys:
  a='linked_'+k
  for q in ('breadth','control_'+k):
   records+=contrast(s,x,methods[a],methods[q],a,q)
   effects+=leverage(s,x,methods[a],methods[q],a,q,ax['acc'])
 return records,effects,strict(s,x,methods)

def main():
 m=signature()
 runs={i:checked(PAIR_ROOT,i,m)for i in range(1,13)}
 assert all(runs[i][1]['checks']==runs[i+6][1]['checks']for i in range(1,7))
 rows=[];target=[];control=[]
 for name in HELD:
  records,effects,checks=run(name,m,runs)
  control+=checks
  rows+=records;target+=effects
  for r in records:
   if r['scope']=='dual' and r['metric']=='both':
    stamp(name,r['policy'],r['reference'],r['actual'],r['control'],
     'query',*[round(r[k],5)for k in ('query_change','query_low','query_high')],
     'study',*[round(r[k],5)for k in ('study_change','study_low','study_high')])
 fs={}
 for key,data in [('studies',rows),('targets',target),('strict',control),('runs',[x[2]for x in runs.values()])]:
  p=H/f'coactive_{key}.tsv';tsv(p,data);fs[key]=sha(p)
 logjson(H/'coactive_sources.json',dict(inputs=pm.PROJECTION,code=sha(Path(__file__)),
    verifier=sha(H/'pair_results18.py'),evidence=sm.CERT,axis=FULL,guard=GATE_SHA,results=fs))
if __name__=='__main__':main()

