"""After the forecast lock, score only the 2025 connected-component exclusions."""
from roster18 import *
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(PAST))
import assessment as ev
import decision18 as decision
def evaluate():
 name='study'
 if mark(name).exists():expect(name);return
 hist=expect('history');earlier=expect('screen');lock=expect('predictions')
 assert hist['pins']==PINS and earlier['earlier']==sha(mark('history'))
 assert lock['model']==sha(Path(decision.__file__))and lock['later']==21941
 for arm in decision.MODES:assert lock['inputs'][arm]==sha(mark('fit_'+arm))
 # Existing comparator receipt also predates this entire experiment.
 b=ev.signed();later=read(ROOT/'orders.npz')
 rows=later.pop('row');assert np.array_equal(b.ids[b.scope[ev.DEFAULT]],rows)
 assert not np.intersect1d(rows,np.where(b.history.tl['first']==2024)[0]).size
 known=b.history.known;all24=np.unique(read(ROOT/'update.npz','targets')['targets'])
 evidence=read(ROOT/'neighbour.npz','real_id','unpaired_id')
 # Restrict query addresses before retrieving any eligible evaluation outcomes.
 take=b.scope[ev.DEFAULT]
 exact=NS(ids=b.ids[take],scope={k:v[take]for k,v in b.scope.items()},history=b.history,earlier=b.earlier)
 tab=[];duels=[];strata=[];targets=[];ceiling=[];meta={}
 acc=read(A/'full/axis.npz','acc')['acc']
 for key in ev.PANELS:
  p=ev.population(exact,key)
  assert np.array_equal(p.old,np.isin(p.t,all24))
  assert np.array_equal(p.lookup,rows[p.locations])and p.mask[ev.DEFAULT].all()
  h=ev.axis(p,p.mask[ev.DEFAULT]);meta[key]=dict(count=h.values,receipts=ev.receipts(p))
  exp=(471,282,282,189)if key=='offaxis'else(21470,17884,19266,4927)
  assert (p.n,int(h.pos.sum()),int(h.hit.sum()),int(h.weak.sum()))==exp
  out={k:v[p.locations]for k,v in later.items()}
  out['direct_calibrated']=ev.orders(b,NS(locations=np.flatnonzero(take)[p.locations],lookup=p.lookup),ev.FIXED)
  np.testing.assert_array_equal(out['reference'],b.reference['semantic_log2_-0.5'][p.lookup])
  s={k:ev.arrays(p,v)for k,v in out.items()};base=s['reference']
  ref=ev.metric(p,base,h)
  assert abs(ref['map10']-(.352009 if key=='offaxis'else .629268))<.000001
  assert abs(ev.metric(p,s['direct_calibrated'],h)['map10']-(.352009 if key=='offaxis'else .630800))<.000001
  for method in ('real','unpaired'):
   cand=evidence[method+'_id'][hist['queries']+p.locations]
   assert np.array_equal(cand[:,:10],out['reference'])
   inside=np.any(cand[p.q]==p.t[:,None],axis=1)
   for sign,sel in [('active',h.hit),('weak',h.weak)]:
    a=base.active if sign=='active'else base.weak
    ceiling.append(dict(panel=key,method=method,sign=sign,total=sel.sum(),initial=(sel&a).sum(),
        absent=(sel&~a).sum(),added=(sel&~a&inside).sum(),coverage=(sel&inside).sum(),inside_proteins=np.unique(p.t[sel&inside]).size,
        added_proteins=np.unique(p.t[sel&~a&inside]).size))
  pair=ev.boot(p.component,h.pos)
  new=np.bincount(p.q[h.hit&~p.old],minlength=p.n)
  old=p.count-new
  scopes={'no_recent':(old==0),'all_recent':(new==0),'mixed':(old>0)&(new>0),'multiple':p.count>1}
  if key=='offaxis':
   reg=ev.c.read(ev.source(key),'report_pair','report_doc','doc_id','q','t')
   merged=reg['doc_id'][reg['report_doc']].astype('U')
   exposure=reg['q'][reg['report_pair']]
   omit=np.ones(p.n,bool)
   for group,alias in [('omit_reissue','12325701'),('omit_assembly_too','20250179055')]:
    affected=np.isin(p.ids,np.unique(exposure[np.char.find(merged,alias)>=0]));omit&=~affected
    scopes[group]=omit.copy()
  for label,z in s.items():
   stats=ev.metric(p,z,h)
   delta=ev.delta((z.ap-base.ap)[h.pos],pair)
   stats.update(ev.compare(p,z,base,h,known))
   first=out[label][p.q,0]==p.t
   stats.update(active1=int((first&h.hit).sum()),weak1=int((first&h.weak).sum()),
      old24_hits=int((z.active&p.old).sum()),weak24=int((z.weak&p.old).sum()),unsupported_weak=int((z.weak&~p.old).sum()))
   tab.append(dict(panel=key,method=label,**stats,**delta))
   if label in ('real__main','real__rank','real__weak_cost','real__membership','real__single'):
    for alt in ['direct_calibrated']+[arm+'__'+label.split('__')[1]for arm in decision.MODES if arm!='real']:
     duels.append(dict(panel=key,method=label,control=alt,**ev.delta((z.ap-s[alt].ap)[h.pos],pair),
       active=int(z.active.sum())-int(s[alt].active.sum()),weak=int(z.weak.sum())-int(s[alt].weak.sum())))
   if label not in ('reference','direct_calibrated','real__main','real__rule','real__single','real__weak_cost','real__rank',
     'real__membership','unpaired__main','history__main','exchange__main','absence__main','local__main'):continue
   for scope,keep in scopes.items():
    pos=h.pos&keep
    if not pos.any():continue
    dem=ev.delta((z.ap-base.ap)[pos],ev.boot(p.component,pos))
    part=ev.axis(p,keep)
    strata.append(dict(panel=key,method=label,scope=scope,total=pos.sum(),actives_assayed=part.hit.sum(),
        weak_assayed=part.weak.sum(),**ev.metric(p,z,part),**dem))
   for u in np.unique(p.t):
    sel=p.t==u
    targets.append(dict(panel=key,method=label,target=acc[u],recent=bool(u in all24),
      a=(sel&h.hit).sum(),w=(sel&h.weak).sum(),returned=(sel&z.active).sum(),weak=(sel&z.weak).sum(),active1=(first&sel&h.hit).sum()))
   stamp(key,label,round(stats['map10'],6),stats['actives'],stats['weak'],stats['new_recovery'])
 files=[]
 for k,records in [('metrics',tab),('paired',duels),('coverage',ceiling),('strata',strata),('proteins',targets)]:
  p=ROOT/'assessment'/(k+'.tsv');table(p,records);files.append(p)
 seal(name,files,inputs=sha(mark('predictions')),code=sha(Path(__file__)),old_ledger=ev.SEALED,base=sha(Path(ev.__file__)),
    eligible=meta,control='3000 paired draws by chemistry and study component on positive rows')
if __name__=='__main__':
 with threadpool_limits(2):evaluate()
