"""Explore the guarded neural decisions with separate support, drug and receptor diagnostics."""
from review18 import *
def study():
 lock=verified('community_recovery')
 assert lock['code']==sha(H/'reissue18.py')and lock['policy']==sha(H/'fusion18.py')and lock['plan']==sha(H/'INTEGRATION.md')
 assert lock['parent']==sha(J/'community_issued.json')
 verified('community_issued')
 orders=read(ROOT/'decisions.npz');row=orders.pop('row')
 init=read(ROOT/'forecasts.npz','row','gated__free','joint__full','circle__free')
 assert np.array_equal(row,init.pop('row'))
 axis=read(A/'full/axis.npz','acc')['acc']
 methods=[];changes=[];impact=[];uncertainty=[];checks=[];split=[]
 for panel,a,keys,previous,challenger in cs.latest():
  j=a.locations;assert np.array_equal(a.lookup,row[j])
  allq=np.ones(a.n,bool);pos=a.count>0
  y=a.y.astype('i4')*2-1
  acc=axis[a.t];flag=keys['newly_measured']|keys['historical_updated']
  e=qa.sample(a.component,pos);w=qa.sample(a.component,allq)
  def rank(ids):return np.where(ids[a.q]==a.t[:,None],np.arange(1,11),11).min(1)
  base=orders['reference'][j];prior=rank(base)
  by={};end=rank(challenger);baseline=rank(previous)
  byname={**orders,**init}
  d=np.bincount(a.q[(y>0)&flag],minlength=a.n)
  clean=~np.isin(np.arange(a.n),a.q[np.isin(acc,['P36222','P08519'])])
  for key,zall in byname.items():
   z=zall[j]
   s=by[key]=cs.metrics(a.q,a.t,y,a.n,a.count,z)
   r=rank(z);delta=(r!=prior)
   one=dict(panel=panel,method=key,n=a.n,positive=pos.sum(),active1=int(s['hit1'].sum()),
     changed=(z!=base).any(1).sum(),first=(z[:,0]!=base[:,0]).sum(),pairs=delta.sum(),
     active_gained=((y>0)&(r<=10)&(prior>10)).sum(),active_lost=((y>0)&(r>10)&(prior<=10)).sum(),
     weak_gained=((y<0)&(r<=10)&(prior>10)).sum(),weak_lost=((y<0)&(r>10)&(prior<=10)).sum(),
     active_proteins=len(np.unique(a.t[(y>0)&(r<=10)])),weak_proteins=len(np.unique(a.t[(y<0)&(r<=10)])))
   for name,b in s.items():one[name]=int(b.sum())if name in ('active','weak','weak1')else b[pos].mean()
   methods.append(one)
   if key in ('gated__primary','silent__guard0','gated__consensus','reference','gated__rescue','gated__tail','gated__free','silent__free','reference__consensus','limited__consensus','gated__protected','gated__strict'):
    for name,ix in [('updated',pos&(d==a.count)),('unchanged',pos&(d==0)),('mixed',pos&(d>0)&(d<a.count)),
      ('no_actives',~pos),('clean',clean),('positive',pos),('all',allq),('multi',a.count>1)]:
     if not ix.any():continue
     q=ix&pos
     split.append(dict(panel=panel,method=key,subgroup=name,n=ix.sum(),positive=q.sum(),groups=len(np.unique(a.component[q])),
        map10=s['map10'][q].mean()if q.any()else None,active1=int(s['hit1'][ix].sum()),active=s['active'][ix].sum(),
        weak=s['weak'][ix].sum(),weak1=int(s['weak1'][ix].sum())))
    for m in np.unique(a.t):
     same=a.t==m
     rec=dict(panel=panel,method=key,acc=axis[m],groups=len(np.unique(a.component[a.q[same]])),reports=len(np.unique(a.paper[a.q[same]])))
     for sign,tag in [(1,'active'),(-1,'weak')]:
      subset=same&(y==sign)
      rec[tag+'_eligible']=subset.sum()
      for k,u in [('return',r),('old',prior),('initial',baseline),('updated',end)]:
       for cut in (1,10):rec[tag+'_'+k+str(cut)]=(subset&(u<=cut)).sum()
     impact.append(rec)
  assert np.allclose(by['reference']['map10'],cs.metrics(a.q,a.t,y,a.n,a.count,base)['map10'])
  for key,stats in by.items():
   comparisons=['reference','silent__guard0']
   if key=='gated__primary':comparisons+=['solo__guard0','exchange__primary','broken__primary','limited__primary','gated__free']
   if key in ('gated__consensus','gated__rescue','gated__tail','gated__strict'):comparisons+=['broken__'+key.split('__')[1],'limited__'+key.split('__')[1]]
   for k in comparisons:
    if k==key:continue
    data=dict(panel=panel,method=key,against=k)
    for col in ('map10','hit1','recall10','active','weak','weak1'):
     sel,t,scale=(allq,w,a.n)if col in ('active','weak','weak1')else(pos,e,1.)
     u=(stats[col]-by[k][col])[sel]
     data.update(zip([col,col+'_low',col+'_high'],qa.range0(u,t,scale)))
    changes.append(data)
  uncertainty+=family(a.component,pos,'reference',by,panel)
  checks.append(dict(panel=panel,scope=a.key,cohort=int(a.n),components=int(len(np.unique(a.component)))))
 tables=dict(fusion=methods,contrasts=changes,attribution=impact,adjustment=uncertainty,strata=split)
 for k,result in tables.items():table(DST/(k+'.tsv'),result)
 write(DST/'extended.json',dict(predictions=sha(J/'community_recovery.json'),code=sha(Path(__file__)),
  earlier=sha(DST/'receipt.json'),checks=checks,tables={k:sha(DST/(k+'.tsv'))for k in tables}))
if __name__=='__main__':
 with threadpool_limits(1):study()
