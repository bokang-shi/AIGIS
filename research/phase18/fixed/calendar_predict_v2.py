"""Compare the 24 raw diagnostic cases without retraining or reserve access."""
from bench import *
from position_check18 import fixture,arguments,controls,agreement,compare,DATA,checked,PANEL0_SHA,CASE
from position_live18 import Candidate,OriginalCandidate
from calendar_live18 import CalendarCandidate,CalendarStage
from calendar_service_v2 import Calendar
import calendar_repair18 as fix
from calendar_receipts18 import RECEIPTS
from series_paths18 import SERIES,PERSIST,compressed
import torch
STORE=PERSIST/'original/service'
MEMBERS=('enter','balanced','screen')
def forecast(identity,live):
 ex=fixture();cfg=arguments();start=time.time()
 def progress(stage):log('calendar stage',stage,round(time.time()-start,1))
 model=Calendar(STORE,receipt=identity,fold=0,threads=THREADS)
 strings=ex['smiles'].tolist()
 progress('full C/P23 archive')
 if live:
  from frozen18 import predictor_init,replay
  index=checked(Path(os.environ['LAST'])/'checkpoint/fold0/panels.json',PANEL0_SHA)
  predictor=predictor_init();tests=replay(predictor)
  assert tests and all(r['identical_ids']and r['identical_dose']for r in tests)
  legacy=predictor._score(strings)
  predictor.with_refinement(index,DATA/'development.npz',DATA/'measured.npy',rerank=True)
  review=predictor._score(strings)
  path=CalendarCandidate(OriginalCandidate(predictor,**cfg),model)
  out=path.predict(strings,progress=progress)
  np.testing.assert_array_equal(legacy.ids,out.legacy);np.testing.assert_array_equal(review.ids,out.review)
  np.testing.assert_array_equal(ex['packed'],out.packed)
  checks=dict(legacy=agreement(ex['legacy'],out.legacy),review=agreement(ex['review'],out.review),upstream=tests)
  for name,idx in [('single',np.array([0])),('reversed',np.arange(len(strings))[::-1])]:
   second=path.predict([strings[i]for i in idx],progress=progress)
   controls0=dict(legacy=agreement(out.legacy[idx],second.legacy),review=agreement(out.review[idx],second.review),
       nominee=agreement(out.original_slots[idx],second.original_slots))
   for key in MEMBERS:
    controls0[key]=agreement(out.orders[key][idx],second.orders[key])
   checks[name]=controls0
   progress('independent '+name)
  checks['gpu_bytes']=torch.cuda.max_memory_allocated()
 else:
  ctx,graph,text,votes=controls(ex)
  path=CalendarStage(Candidate(fold=0,device='cpu',**cfg),model)
  progress('matched native archived features')
  out=path.apply(strings,ctx,graph,text,votes,progress=progress)
  checks=dict(upstream='Archived slate and search-independent control')
 return out,checks,ex,cfg
def run(live):
 assert ON_CX3
 start=time.time();torch.set_num_threads(THREADS)
 rec=REPORT/'calendar_service.json'
 receipt=json.loads(rec.read_text());assert receipt['reports']==RECEIPTS
 identity=receipt['files']['service.json']
 assert sha(rec)==fix.RECEIPT and identity==fix.MANIFEST
 data,checks,ex,cfg=forecast(identity,live)
 prior=compare(ex,data.baseline)
 report=checked(REPORT/'calendar_spatial_stack.json',RECEIPTS['calendar_spatial_stack'])
 stamp=json.loads(report.read_text());q=ex['rows']
 path=SERIES/'original/heads/bridge/calendar_spatial_stack.npz'
 assert sha(path)==stamp['files'][path.name]
 goal=read(path,*['distilled__ordering__'+key for key in MEMBERS])
 old=read(checked(OUT/'spatial/ordered_decisions.npz','386e02e44f9788469dfbace6fb514c9d1a36d6768d66a9d440ac6a0f63fae8e1'),
    *['combined__'+key for key in MEMBERS])
 rows={}
 for key in MEMBERS:
  rows[key]=dict(reference=agreement(goal['distilled__ordering__'+key][q],data.orders[key]),
    prior=agreement(old['combined__'+key][q],data.previous[key]),changes=int((data.orders[key]!=data.previous[key]).any(1).sum()))
 expected=SERIES/'original/heads/bridge/calendar_0.npz'
 meta=json.loads(checked(REPORT/'series_bridge_calendar_0.json',RECEIPTS['series_bridge_calendar_0']).read_text())
 assert sha(expected)==meta['files'][expected.name]
 z=read(expected,'q','ids','native','distilled','heads')
 ii=np.searchsorted(z['q'],q);np.testing.assert_array_equal(z['q'][ii],q)
 match=agreement(z['ids'][ii],data.original_slots);align={}
 if match['same_set']==len(q):
  old_ids=z['ids'][ii]
  valid=old_ids>=0
  delta=(old_ids[:,:,None]==data.original_slots[:,None,:])
  assert np.all(delta.sum(2)[valid]==1)
  address=delta.argmax(2)
  for arm in ('native','distilled'):
   for j,task in enumerate(z['heads']):
    target=z[arm][ii,:,j][valid]
    observed=take(data.pretraining.heads[arm][str(task)],address)[valid]
    err=abs(observed-target)
    align[arm+'_'+str(task)]=dict(count=len(err),changed=int(np.sum(err!=0)),maximum=float(err.max()),p99=float(np.quantile(err,.99)))
 name='calendar_live_v2'if live else'calendar_cpu_v2'
 result=compressed(SERIES/'original/service_v2'/(name+'.npz'),q=q,ids=data.original_slots,
    agreement=data.pretraining.agreement,repeat=data.pretraining.identity_match,
    admitted=data.admitted,before_review=data.before_review,reviewed=data.reviewed,
    **data.orders,**{'previous_'+k:v for k,v in data.previous.items()})
 done(name,[result],scope='24 preselected software diagnostics. No biological endpoint estimates.',
   recovery=fix.signatures(),service=identity,calendar=sha(rec),receipt=sha(report),source=sha(Path(__file__)),integration=sha(HERE/'calendar_live18.py'),
   case=CASE,checks=checks,comparisons=rows,original=prior,matched_heads=align,nominees=match,
   spatial=cfg['spatial_digest'],memory=cfg['memory_digest'],repeats=data.pretraining.identity_match.sum(0).tolist(),
   seconds=time.time()-start)
 log('calendar experimental integration',rows,checks)
 if live:
  for key in ('single','reversed'):
   for target in ('legacy','review',*MEMBERS):
    current=checks[key][target]
    assert current['positions']==current['entries'],(key,target,current)
if __name__=='__main__':run('--live'in sys.argv)

