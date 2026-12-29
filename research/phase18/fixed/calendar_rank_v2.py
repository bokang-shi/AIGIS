"""Final rank impact of all 18,324 freshly recomputed historical exposures.

Official molecular, spatial and memory heads are fixed at their registered
values. Dose, review, challenge and all final orders are recomputed. Only
the C/P23 supplement is toggled between the original and fresh versions.
"""
from spatial_stack18 import *
from calendar_receipts18 import RECEIPTS
import calendar_repair18 as fix
from series_paths18 import SERIES
GALLERY=SERIES/'original/service_v2'
HEADS=SERIES/'original/heads/bridge'
def evaluation(tag):
 receipt=REMOTE/(tag+'.json');assert sha(receipt)==RECEIPTS[tag]
 return json.loads(receipt.read_text())
def packet(k,q,ids):
 note=REMOTE/f'calendar_verify_v2_{k}.json';j=json.loads(note.read_text());spec=j['configuration']
 assert j['signature']==hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
 assert spec['outer']==k and spec['rows']==len(q)and spec['query_ids']==digest(q)
 assert j['reordered_exact']and j['singleton']==1 and j['reordered']>=24
 assert spec['role']=='original_only'and spec['source']==sha(HERE/'calendar_verify_v2.py')
 assert spec['service']==sha(REMOTE/'calendar_service.json')==fix.RECEIPT
 assert spec['package']==fix.MANIFEST and spec['recovery']==fix.signatures()
 f=GALLERY/f'verify_{k}.npz';assert sha(f)==j['files'][f.name]
 z=read(f,'q','ids','native','distilled','agreement','repeats')
 np.testing.assert_array_equal(z['q'],q);np.testing.assert_array_equal(z['ids'],ids)
 z['base']=z.pop('native')
 matches=z.pop('repeats')
 recalculated=agreement(z,'distilled',np.ones(len(q),bool),ids)['agreement']
 np.testing.assert_array_equal(z['agreement'],recalculated)
 ref=evaluation(f'series_bridge_calendar_{k}')
 before=HEADS/f'calendar_{k}.npz';assert sha(before)==ref['files'][before.name]
 u=read(before,'q','ids','native','distilled')
 np.testing.assert_array_equal(u['q'],q);np.testing.assert_array_equal(u['ids'],ids)
 u['base']=u.pop('native')
 expected=agreement(u,'distilled',np.ones(len(q),bool),ids)['agreement']
 return dict(original=expected,live=recalculated),dict(receipt=sha(note),repeats=matches.sum(0).tolist(),
    values=int(np.sum(ids>=0)),changed=int((expected!=recalculated).sum()),
    maximum=float(np.max(abs(expected-recalculated))),any_repeat=int(matches.any(1).sum()))
def run():
 assert ON_CX3
 t=time.time();a,z,blind,archive,db=setup()
 spatial=registration('spatial',a)
 fixed,old,pin=references()
 original=evaluation('calendar_spatial_stack');assert original['proof']==pin
 f=HEADS/'calendar_spatial_stack.npz';assert sha(f)==original['files'][f.name]
 saved=read(f);assert fingerprint(saved)==original['orders']
 known={m:saved['distilled__ordering__'+m]for m in MEMORY}
 branches={name:np.empty((N,10),'i2')for name in ('original','live')}
 proof={}
 for k in range(4):
  q=np.flatnonzero(a['fold']==k)
  inp,first=verify_fold(spatial,k,a,z,q)
  alternatives,notes=packet(k,q,z['ids'][q])
  proof[str(k)]=dict(spatial=first,**notes)
  e,pre,v=evidence_stage(q,k,z,a,archive,db)
  signal=agreement(inp,'combined',spatial['mask'][q],v['ids'])
  state,left,right=retained(v,archive[0][q],signal['agreement'])
  np.testing.assert_array_equal(through(state,pre,e,left,right)[1],old['combined__ordering'][q])
  for name,extra in alternatives.items():
   branches[name][q]=through(state,pre,e,left,right+.28*extra)[1]
  log('live ordering',k,notes)
 orders=refine(a,branches,fixed,old)
 records=[];diagnostics={};p=bank(True)
 for mode in MEMORY:
  before=orders['original__'+mode];after=orders['live__'+mode]
  np.testing.assert_array_equal(before,known[mode])
  exact=np.all(before==after,axis=1);same=np.all(np.sort(before,1)==np.sort(after,1),axis=1)
  diagnostics[mode]=dict(exact_rows=int(exact.sum()),changed_rows=int((~exact).sum()),changed_sets=int((~same).sum()),
    changed_positions=int(np.sum(before!=after)),affected=np.flatnonzero(~exact)[:50].tolist())
  for ref,base in [('archived',before),('precalendar',fixed['combined__enter']),('adapt_views',a['orig']),('review',a['rank_review'])]:
   name='live__'+mode
   records.append(row(p,name,pooled_later(p,after),pooled_later(p,base),'pooled',refname=ref))
   records.append(row(a,name,after,base,'later',refname=ref))
 log('verified final positions',diagnostics)
 bundle=compressed(GALLERY/'final.npz',**orders)
 done('calendar_rank_v2',[bundle,table('calendar_rank_v2_metrics',records)],proof=proof,recovery=fix.signatures(),reference=RECEIPTS['calendar_spatial_stack'],
    assessor=sha(Path(__file__)),upstream=pin,order=fingerprint(orders),archived=original['orders'],rows=N,
    diagnostics=diagnostics,seconds=time.time()-t,
    note='Grouped development. Only the historical distilled component was freshly regenerated for all 18,324 compounds. Other model inputs are matched archival scores. Earlier 3,532 rankings unchanged.')
if __name__=='__main__':run()

