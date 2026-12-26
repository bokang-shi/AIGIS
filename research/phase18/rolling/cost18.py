"""Respect forecast locks and score protected positions on historical and recent panels."""
from assessment18 import *
from types import SimpleNamespace as NS
def latest():
 sys.path.insert(0,str(HERE.parent/'renewal'))
 import roster18 as u
 sys.path.insert(0,str(u.PAST))
 import assessment as ev
 u.expect('history');u.expect('predictions');u.expect('follow')
 old=read(u.ROOT/'orders.npz','row','reference')
 current=read(u.ROOT/'shield.npz','row','challenger')
 assert np.array_equal(old['row'],current['row'])
 b=ev.signed();q=b.scope[ev.DEFAULT]
 assert np.array_equal(b.ids[q],old['row'])
 exact=NS(ids=b.ids[q],scope={k:v[q]for k,v in b.scope.items()},history=b.history,earlier=b.earlier)
 x=read(u.ROOT/'update.npz','known','targets')
 seen=np.zeros(TARGETS,bool);seen[x['targets']]=True
 for key in ev.PANELS:
  a=ev.population(exact,key)
  assert np.array_equal(a.old,seen[a.t])and np.array_equal(old['row'][a.locations],a.lookup)
  keys=dict(historical_updated=x['known'][a.t]&a.old,historical_unchanged=x['known'][a.t]&~a.old,
         newly_measured=~x['known'][a.t]&a.old,still_unmeasured=~x['known'][a.t]&~a.old)
  yield key,a,keys,old['reference'][a.locations],current['challenger'][a.locations]
def populations():
 info=verified('rolling_reserve')
 assert info['code']==sha(HERE/'protect18.py')and info['plan']==sha(HERE/'PROTECTION.md')
 for day in WINDOWS[1:]:
  x,_,g,q,t,y,keys,reg=population(day)
  v=read(P/day/'preserved.npz')
  assert np.array_equal(v.pop('test'),read(P/day/'issued.npz','test')['test'])
  yield day,g,q,t,y,keys,dict(reference=x['reference'],challenger=x['challenger'],**v)
 z=read(P/'2023_05'/'preserved.npz')
 for panel,a,keys,original,new in latest():
  assert np.array_equal(z['row'][a.locations],a.lookup)
  v={k:f[a.locations]for k,f in z.items()if k!='row'}
  yield panel,a.component,a.q,a.t,a.y*2-1,keys,dict(reference=original,challenger=new,**v)
def score():
 rows=[];shift=[];locations=[];brief=[]
 for day,g,q,t,y,keys,x in populations():
  n=len(g);count=np.bincount(q[y==1],minlength=n);pos=count>0
  z={k:metrics(q,t,y,n,count,order)for k,order in x.items()}
  orig=x['reference'];par=x['challenger']
  def ranking(a):return np.where(a[q]==t[:,None],np.arange(1,11),11).min(1)
  first=ranking(orig);current=ranking(par)
  for k,order in x.items():
   rank=ranking(order);arr=z[k]
   if k=='hold_cold':
    missing=keys['still_unmeasured']&(first<=10)
    assert np.array_equal(first[missing],rank[missing])
   record=dict(period=day,method=k,n=n,positives=pos.sum(),active_truth=(y>0).sum(),weak_truth=(y<0).sum(),
               changed=np.sum((order!=par).any(1)),membership=np.sum((np.sort(order,1)!=np.sort(par,1)).any(1)))
   for name,v in arr.items():record[name]=v.sum()if name in ('active','weak','weak1')else v[pos].mean()
   for label,mask in keys.items():
    for key,f in [('a',mask&(y>0)),('w',mask&(y<0))]:
     record[label+'_'+key]=np.sum(f&(rank<=10))
     if k=='hold_cold':
      locations.append(dict(period=day,role=label,sign=key,truth=f.sum(),original=(f&(first<=10)).sum(),
         current=(f&(current<=10)).sum(),final=(f&(rank<=10)).sum(),
         gained=(f&(rank<=10)&(current==11)).sum(),lost=(f&(rank==11)&(current<=10)).sum()))
   rows.append(record)
   if k in ('reference','challenger'):continue
   lab,idx=np.unique(g[pos],return_inverse=True);idx=idx.ravel();size=np.bincount(idx)
   for b in ('challenger','reference'):
    d=(arr['map10']-z[b]['map10'])[pos]
    s=np.bincount(idx,weights=d)
    sim=[];rng=np.random.default_rng(401891)
    for _ in range(30):
     sample=rng.integers(0,len(s),size=(100,len(s)))
     sim.append(s[sample].sum(1)/size[sample].sum(1))
    lo,hi=np.quantile(np.hstack(sim),[.025,.975])
    shift.append(dict(period=day,method=k,against=b,delta=d.mean(),lo=lo,hi=hi,groups=len(s),
              actives=arr['active'].sum()-z[b]['active'].sum(),weak=arr['weak'].sum()-z[b]['weak'].sum()))
 data=dict(cost=rows,protect_effects=shift,retention=locations)
 for k,arr in data.items():table(DST/(k+'.tsv'),arr)
 write(DST/'protected.json',dict(code=sha(Path(__file__)),forecasts=rec('rolling_reserve'),dependency=sha(HERE/'assessment18.py'),
       inputs=sha(DST/'receipt.json'),tables={k:sha(DST/(k+'.tsv'))for k in data}))
if __name__=='__main__':score()
