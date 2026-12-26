"""Only join registered development outcomes to previously locked forecasts."""
from paths18 import *
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'residual'))
import read18 as qa
cs=qa.cs
DST=H/'results'
ROOT=R/'community'
def family(g,pos,method,grid,panel):
 _,j=np.unique(g[pos],return_inverse=True)
 if not len(j):return []
 b=np.stack([np.bincount(j,weights=(grid[k]['map10'][pos]-grid[method]['map10'][pos]))for k in grid],axis=1)
 z=b/np.sqrt((b*b).sum(0,keepdims=True)).clip(1.e-10)
 ref=np.abs(z.sum(0))
 rng=np.random.default_rng(197845)
 out=np.concatenate([np.abs((rng.integers(0,2,(512,len(b)))*2.-1)@z)for _ in range(16)])
 pm=out.max(1)
 rows=[]
 for i,k in enumerate(grid):
  exc=(b[:,i].sum()-b[:,i])/(len(j)-np.bincount(j)).clip(1)
  rows.append(dict(panel=panel,method=k,reference=method,groups=len(b),changed=int((b[:,i]!=0.).sum()),methods=len(grid)-1,
     delta=b[:,i].sum()/len(j),drop_min=exc.min(),drop_max=exc.max(),
     nominal=(1+(out[:,i]>=ref[i]-1.e-9).sum())/8193.,family=(1+(pm>=ref[i]-1.e-9).sum())/8193.))
 return rows
def review():
 v=verified('community_issued')
 for k,h in {**v['models'],**v['extra']}.items():
  assert sha(J/(k+'.json'))==h;verified(k)
 assert v['rules']==sha(H/'DECISIONS.md')and v['policy']==sha(H/'decide18.py')and v['code']==sha(H/'issue18.py')
 assert v['plan']==sha(H/'PLAN.md') and v['pins']['architecture']==sha(H/'net18.py')
 orders=read(ROOT/'forecasts.npz');row=orders.pop('row')
 pool=read(ROOT/'candidates.npz')
 assert len(row)==21941
 met=[];eff=[];hi=[];mov=[];strata=[];perm=[]
 for panel,a,keys,previous,updated in cs.latest():
  j=a.locations
  assert np.array_equal(row[j],a.lookup)
  n=a.n;pos=a.count>0;allq=np.ones(n,bool);sg=a.y.astype('i4')*2-1
  eq=qa.sample(a.component,pos);allb=qa.sample(a.component,allq)
  by={};ranks={}
  def where(t):
   lens=t.shape[1]
   return np.where(t[a.q]==a.t[:,None],np.arange(1,lens+1),lens+1).min(1)
  def subsets():
   yes=keys['newly_measured']|keys['historical_updated']
   cnt=np.bincount(a.q[yes&(sg>0)],minlength=n)
   return {'all_updated':pos&(cnt==a.count),'none_updated':pos&(cnt==0),'mixed':pos&(cnt>0)&(cnt<a.count),
    'single':a.count==1,'multiple':a.count>1,'no_active':~pos}
  chunks=subsets()
  for graph in ['blend','circle','sham']:
   t=pool[graph+'_targets'][j]
   for depth in (10,18,24):
    r=where(t[:,:depth]);yes=r<=depth
    h=np.bincount(a.q[yes&(sg>0)],minlength=n)
    hi.append(dict(panel=panel,graph=graph,width=depth,candidates=(t[:,:depth]>=0).sum(),available=pool[graph+'_valid'][j].sum(),
     active=bool_sum(yes&(sg>0)),weak=bool_sum(yes&(sg<0)),active_total=bool_sum(sg>0),
     recall=(h[pos]/a.count[pos]).mean(),any_active=(h[pos]>0).mean(),
     oracle_mean_ap_at_10=(np.minimum(h[pos],10)/a.count[pos]).mean()))
  anchor=orders['reference'][j]
  base=where(anchor)
  for k,zall in orders.items():
   z=zall[j]
   assert z.shape==(n,10)and z.min()>=0 and z.max()<20429 and (np.diff(np.sort(z,1),axis=1)>0).all()
   stats=by[k]=cs.metrics(a.q,a.t,sg,n,a.count,z)
   r=ranks[k]=where(z)
   diff=(z!=anchor).any(1);lead=(z[:,0]!=anchor[:,0])
   swaps=(np.sort(z,1)!=np.sort(anchor,1)).any(1)
   ok=pool[v['graphs'][k.split('__')[0]]+'_valid'][j]if k!='reference'else allq
   assert np.all(~diff|ok)
   info=dict(panel=panel,method=k,n=n,positive=pos.sum(),changed=diff.sum(),membership=swaps.sum(),leader=lead.sum(),
      active1=int(stats['hit1'].sum()))
   for ep,y in stats.items():info[ep]=int(y.sum())if ep in ('active','weak','weak1')else y[pos].mean()
   info.update(active_in=((sg>0)&(base>10)&(r<=10)).sum(),active_out=((sg>0)&(base<=10)&(r>10)).sum(),
    weak_in=((sg<0)&(base>10)&(r<=10)).sum(),weak_out=((sg<0)&(base<=10)&(r>10)).sum())
   met.append(info)
   if k in ('reference','joint__full','joint__free','solo__full','exchange__full','joint__cost','joint__order','joint__initial'):
    for name,sub in chunks.items():
     if not sub.any():continue
     s=pos&sub
     strata.append(dict(panel=panel,method=k,scope=name,n=sub.sum(),positive=s.sum(),groups=len(np.unique(a.component[sub])),
       map10=stats['map10'][s].mean()if s.any()else None,hit1=stats['hit1'][s].mean()if s.any()else None,
       active=stats['active'][sub].sum(),weak=stats['weak'][sub].sum(),weak1=stats['weak1'][sub].sum()))
    for name,pick in keys.items():
     for sig in (-1,1):
      yes=pick&(sg==sig)
      if not yes.any():continue
      rise=yes&(r<=10)&(base>10);lost=yes&(r>10)&(base<=10)
      mov.append(dict(panel=panel,method=k,group=name,sign=sig,eligible=yes.sum(),retrieved=(yes&(r<=10)).sum(),
       gained=rise.sum(),lost=lost.sum(),first=(yes&(r==1)).sum(),proteins=len(np.unique(a.t[yes&(r<=10)])),
       distinct_new=len(np.unique(a.t[rise])),distinct_lost=len(np.unique(a.t[lost]))))
  perm+=family(a.component,pos,'reference',by,panel)
  for k,b in by.items():
   comp=['reference']
   if k=='joint__full':comp+=['solo__full','exchange__full','silent__full','broken__full','joint__initial','joint__order']
   if k=='attend__full':comp+=['exchange__full']
   for ref in comp:
    if ref==k:continue
    record=dict(panel=panel,method=k,against=ref)
    for name in ['map10','hit1','recall10','active','weak','weak1']:
     count=name in ('active','weak','weak1')
     delta=b[name]-by[ref][name]
     sample,subset,scale=(allb,allq,n)if count else(eq,pos,1.)
     record.update(zip((name,name+'_low',name+'_high'),qa.range0(delta[subset],sample,scale)))
    eff.append(record)
  stamp(panel,n,[round(u['map10'],6)for u in met if u['panel']==panel and u['method']in ('reference','solo__full','joint__full','exchange__full')])
 tables=dict(metrics=met,paired=eff,coverage=hi,transitions=mov,subgroups=strata,randomization=perm)
 for k,a in tables.items():table(DST/(k+'.tsv'),a)
 write(DST/'receipt.json',dict(issue=sha(J/'community_issued.json'),code=sha(Path(__file__)),helpers=sha(Path(qa.__file__)),
  roster=sha(Path(cs.__file__)),tables={k:sha(DST/(k+'.tsv'))for k in tables}))
def bool_sum(x):return int(np.count_nonzero(x))
if __name__=='__main__':
 with threadpool_limits(1):review()
