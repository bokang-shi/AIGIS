"""Follow-up using the same forward written orders, guard and query definitions."""
from read18 import *
import shield18 as guard
def run():
 if mark('follow').exists():expect('follow');return
 old=expect('predictions');expect('study')
 records=read(ROOT/'orders.npz','row','reference','absence__main','real__main','local__main')
 prior=read(ROOT/'update.npz','known','targets')
 seen=np.zeros(CATALOGUE,bool);seen[prior['targets']]=True
 keys=['reference','absence__main','real__main','local__main']
 args=[records[k]for k in keys]
 rules=guard.decide(prior['known'],seen,*args)
 sub=[5,72,len(args[0])-1,19889,5,0]
 for k,v in guard.decide(prior['known'],seen,*[z[sub]for z in args]).items():
  np.testing.assert_array_equal(v,rules[k][sub])
 dest=ROOT/'shield.npz'
 compressed(dest,row=records['row'],**rules)
 rows=records.pop('row');rules.update(records)
 b=ev.signed();q=b.scope[ev.DEFAULT]
 assert np.array_equal(b.ids[q],rows)
 exact=NS(ids=b.ids[q],scope={k:v[q]for k,v in b.scope.items()},history=b.history,earlier=b.earlier)
 tab=[];subgroups=[];targets=[];comparisons=[]
 acc=read(A/'full/axis.npz','acc')['acc']
 for key in ev.PANELS:
  p=ev.population(exact,key)
  assert np.array_equal(p.old,seen[p.t]) and np.array_equal(rows[p.locations],p.lookup)
  out={k:v[p.locations]for k,v in rules.items()}
  out['direct_calibrated']=ev.orders(b,NS(locations=np.flatnonzero(q)[p.locations],lookup=p.lookup),ev.FIXED)
  z={k:ev.arrays(p,v)for k,v in out.items()};ref=z['reference']
  h=ev.axis(p,p.query|(p.count==0));pair=ev.boot(p.component,h.pos)
  new=np.bincount(p.q[h.hit&~p.old],minlength=p.n)
  old=p.count-new
  # Restrict positive-query strata to those with at least one known active.
  # Weak-only queries remain in all-query counts.
  partitions={'no_recent':(old==0)&p.query,'all_recent':(new==0)&p.query,'mixed':(old>0)&(new>0),'multiple':p.count>1}
  if key=='offaxis':
   g=ev.c.read(ev.source(key),'doc_id','report_doc','q','report_pair')
   papers=g['doc_id'][g['report_doc']].astype('U')
   mapped=g['q'][g['report_pair']];eligible=np.ones(p.n,bool)
   for name,token in [('no_reissue','12325701'),('no_assembly_or_reissue','20250179055')]:
    eligible&=~np.isin(p.ids,mapped[np.char.find(papers,token)>=0])
    partitions[name]=eligible.copy()
  for label,x in z.items():
   stats=ev.metric(p,x,h);stats.update(ev.compare(p,x,ref,h,prior['known']))
   delta=ev.delta((x.ap-ref.ap)[p.query],pair)
   stats.update(weak1=int(np.sum((p.y==0)&(out[label][p.q,0]==p.t))),active1=int(x.hit1.sum()))
   tab.append(dict(panel=key,method=label,**stats,**delta))
   for baseline in ('direct_calibrated','absence__main','real__main'):
    comparisons.append(dict(panel=key,method=label,control=baseline,
       **ev.delta((x.ap-z[baseline].ap)[p.query],pair),a=int(x.active.sum())-int(z[baseline].active.sum()),
        w=int(x.weak.sum())-int(z[baseline].weak.sum())))
   for group,keep in partitions.items():
    if not (keep&p.query).any():continue
    part=ev.axis(p,keep)
    subgroups.append(dict(panel=key,method=label,scope=group,positive=int(part.pos.sum()),**ev.metric(p,x,part),
      **ev.delta((x.ap-ref.ap)[part.pos],ev.boot(p.component,part.pos))))
   for t in np.unique(p.t):
    i=p.t==t
    targets.append(dict(panel=key,method=label,target=acc[t],recent=bool(seen[t]),active=int((h.hit&i).sum()),
       weak=int((h.weak&i).sum()),a=int((x.active&i).sum()),w=int((x.weak&i).sum()),
       first=int((x.active&i&(out[label][p.q,0]==p.t)).sum())))
   stamp(key,label,round(stats['map10'],6),stats['actives'],stats['weak'],stats['new_recovery'])
 files=[dest]
 for tag,t in [('shield',tab),('shield_paired',comparisons),('shield_strata',subgroups),('shield_proteins',targets)]:
  p=ROOT/'assessment'/(tag+'.tsv');table(p,t);files.append(p)
 seal('follow',files,inputs=sha(mark('predictions')),parent=sha(mark('study')),policy=sha(Path(guard.__file__)),
       code=sha(Path(__file__)),strategy=sha(HERE/'SHIELD.md'),interpretation='exploratory, after development outcome inspection')
if __name__=='__main__':
 with threadpool_limits(2):run()
