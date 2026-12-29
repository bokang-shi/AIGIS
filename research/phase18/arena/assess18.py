"""Join only locked forecasts to the existing 2025 development outcomes."""
from paths18 import *
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'community'))
import review18 as core
cs=core.cs;qa=core.qa;DST=H/'results'
def evaluate():
 rec=verified('arena_issued');assert rec['issue']==sha(H/'issue18.py')
 for k,v in rec['weights'].items():
  assert sha(J/(k+'.json'))==v
  verified(k)
 for k,v in dict(plan='PLAN.md',architecture='context18.py',trainer='compete18.py',inputs='bank18.py',data='prepare18.py').items():
  assert rec['upstream'][k]==sha(H/v)
 b=read(R/'arena/available.npz')
 orders=read(R/'arena/forecasts.npz');row=orders.pop('row')
 assert np.array_equal(row,b['row'])and len(row)==rec['rows']==21941 and list(orders)==rec['keys']
 stats=[];effects=[];gains=[];ceil=[];strata=[];family=[];swaps=[];cov=[]
 for panel,a,keys,old,new in cs.latest():
  j=a.locations
  assert np.array_equal(row[j],a.lookup)and np.array_equal(orders['prior'][j],new)
  n=a.n;pos=a.count>0;every=np.ones(n,bool);q=a.q;t=a.t;sg=a.y.astype(int)*2-1
  eq=qa.sample(a.component,pos);ea=qa.sample(a.component,every)
  z0=orders['reference'][j]
  def where(z):return np.where(t[:,None]==z[q],np.arange(1,z.shape[1]+1),z.shape[1]+1).min(1)
  def avail(included,label,policies=True):
   cnt=np.bincount(q[included&(sg>0)],minlength=n)
   r=dict(panel=panel,scope=label,queries=n,positive=pos.sum(),active=(included&(sg>0)).sum(),weak=(included&(sg<0)).sum(),
     active_truth=(sg>0).sum(),weak_truth=(sg<0).sum(),mean_recall=(cnt[pos]/a.count[pos]).mean(),any_hit=(cnt[pos]>0).mean(),
     oracle_map10=(np.minimum(cnt[pos],10)/a.count[pos]).mean())
   if policies:
    for k,sub in keys.items():
     r[k+'_active']=(sub&included&(sg>0)).sum();r[k+'_weak']=(sub&included&(sg<0)).sum()
   ceil.append(r)
  base=where(z0)
  short=b['short'][j];slate=b['slate'][j].reshape(n,-1)
  old18=where(short)<=18;views=where(slate)<=50
  history=np.isin(t,b['earlier']);fresh=np.isin(t,b['fresh'])
  familiar=b['known'];veto=b['veto'][j]
  allwide=history|fresh|views
  assert np.all(~old18|allwide)and np.all(history==familiar[t])
  assert np.all((base>10)|old18)
  for k,yes in [('reference',base<=10),('nominee18',old18),('views',views),('union',views|old18),
      ('wide',allwide),('after_veto',np.where(veto[q],base<=10,allwide)),('complete',np.ones(len(q),bool))]:
   avail(yes,k)
  for k in ('density','context','roles','coarse','blind'):
   r=where(b[k][j])
   for depth in (1,10,18,24,48):
    avail(r<=depth,k+'_'+str(depth),False)
    for test,mask in [('inside18',old18),('other_view',views&~old18),('neither',~views&~old18)]:
     cov.append(dict(panel=panel,method=k,depth=depth,stratum=test,active=(mask&(sg>0)&(r<=depth)).sum(),
       weak=(mask&(sg<0)&(r<=depth)).sum(),active_truth=(mask&(sg>0)).sum(),weak_truth=(mask&(sg<0)).sum()))
  updated=keys['newly_measured']|keys['historical_updated'];cnt=np.bincount(q[(sg>0)&updated],minlength=n)
  subs=dict(all_updated=pos&(cnt==a.count),none_updated=pos&(cnt==0),mixed=pos&(cnt>0)&(cnt<a.count),single=a.count==1,multi=a.count>1,no_active=~pos)
  by={};ranks={};borders={}
  for k,raw in orders.items():
   z=raw[j]
   assert z.shape==(n,10)and (np.diff(np.sort(z,1),axis=1)>0).all()and z.min()>=0 and z.max()<20429
   if k not in ('reference','prior'):
    assert np.array_equal(z[veto],z0[veto])
    if not k.endswith('free'):
     mask=~familiar[z0]
     assert np.array_equal(z[mask],z0[mask])and np.array_equal(familiar[z],~mask)
    if k.endswith('lead'):assert np.array_equal(z[:,0],z0[:,0])
    if k.endswith('tail'):assert np.array_equal(z[:,:5],z0[:,:5])
   r=ranks[k]=where(z)
   by[k]=m=cs.metrics(q,t,sg,n,a.count,z)
   out=~(z[:,:,None]==short[:,None,:]).any(2)
   if '__short__'in k:assert not out.any()
   cur=dict(panel=panel,method=k,queries=n,positive=pos.sum(),changed=(z!=z0).any(1).sum(),leader=(z[:,0]!=z0[:,0]).sum(),
      replaced=(np.sort(z,1)!=np.sort(z0,1)).any(1).sum(),active1=int(m['hit1'].sum()),outside=out.sum(),
      outside_active=((r<=10)&~old18&(sg>0)).sum(),outside_weak=((r<=10)&~old18&(sg<0)).sum(),
      new_seats=(~familiar[z]).sum())
   for name,v in m.items():cur[name]=int(v.sum())if name in ('active','weak','weak1')else v[pos].mean()
   stats.append(cur)
   for key,pick in keys.items():
    for sign in (-1,1):
     sel=pick&(sg==sign)
     if not sel.any():continue
     yes=sel&(r<=10);a0=yes&(base>10);r0=sel&(base<=10)&(r>10)
     gains.append(dict(panel=panel,method=k,group=key,sign=sign,truth=sel.sum(),returned=yes.sum(),gained=a0.sum(),
       lost=r0.sum(),lead=(sel&(r==1)).sum(),proteins=len(set(t[yes])),new_proteins=len(set(t[a0])-set(t[sel&(base<=10)]))))
   for key,sub in subs.items():
    if not sub.any():continue
    f=pos&sub
    strata.append(dict(panel=panel,method=k,subset=key,n=sub.sum(),positive=f.sum(),components=len(np.unique(a.component[sub])),
      map10=m['map10'][f].mean()if f.any()else None,hit1=m['hit1'][f].mean()if f.any()else None,active=m['active'][sub].sum(),
      weak=m['weak'][sub].sum(),weak1=m['weak1'][sub].sum()))
  family+=core.family(a.component,pos,'reference',by,panel)
  for k,m in by.items():
   opp=['reference']
   if '__wide__'in k:opp+=[k.replace('__wide__','__short__')]
   if k.startswith('context__wide__'):opp.extend(k.replace('context',s)for s in ('coarse','blind','density','roles'))
   for ref in opp:
    if ref==k:continue
    cur=dict(panel=panel,method=k,against=ref)
    for name in ('map10','hit1','recall10','active','weak','weak1'):
     mask,sampler,scale=(every,ea,n)if name in ('active','weak','weak1')else(pos,eq,1.)
     v=m[name]-by[ref][name]
     cur.update(zip((name,name+'_low',name+'_high'),qa.range0(v[mask],sampler,scale)))
    effects.append(cur)
    y=ranks[k];p=ranks[ref]
    z=orders[k][j];x=orders[ref][j]
    entered=~(z[:,:,None]==x[:,None,:]).any(2)
    effect=dict(panel=panel,method=k,against=ref,entered=entered.sum(),queries=entered.any(1).sum(),
      first=(z[:,0]!=x[:,0]).sum(),outside=(entered&~(z[:,:,None]==short[:,None,:]).any(2)).sum())
    for sign,name in ((1,'active'),(-1,'weak')):
     yes=(sg==sign);added=yes&(y<=10)&(p>10);lost=yes&(y>10)&(p<=10)
     effect.update({name+'_in':added.sum(),name+'_out':lost.sum(),name+'_first_in':(yes&(y==1)&(p>1)).sum(),
       name+'_first_out':(yes&(y>1)&(p==1)).sum(),name+'_outside':(added&~old18).sum(),name+'_inside_other':(added&~old18&views).sum(),
       name+'_novel':(added&~old18&~views).sum(),name+'_new_genes':len(set(t[added])-set(t[yes&(p<=10)]))})
    swaps.append(effect)
  stamp(panel,n,[(x['method'],round(x['map10'],6),x['active'],x['weak'])for x in stats if x['panel']==panel and
        (x['method']=='reference'or x['method'].endswith('wide__score__fixed'))])
 tables=dict(metrics=stats,paired=effects,coverage=ceil,locations=cov,subgroups=strata,channels=gains,randomization=family,swaps=swaps)
 for k,rows in tables.items():table(DST/(k+'.tsv'),rows)
 write(DST/'receipt.json',dict(code=sha(Path(__file__)),issue=sha(J/'arena_issued.json'),cohort=sha(Path(cs.__file__)),metrics=sha(Path(cs.metrics.__code__.co_filename)),
  paired=sha(Path(qa.__file__)),multiplicity=sha(Path(core.__file__)),reports={k:sha(DST/(k+'.tsv'))for k in tables}))
if __name__=='__main__':
 with threadpool_limits(1):evaluate()
