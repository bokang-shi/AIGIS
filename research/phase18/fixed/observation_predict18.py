"""24 raw molecular diagnostics for the original study correction.

The CPU path uses archived upstream molecular and nomination features.
The optional GPU test invokes the unmodified public predictor for those
inputs. Neither path reads query outcomes or reserved evaluation evidence.
"""
from bench import *
from position_check18 import fixture,arguments,controls,agreement,compare,DATA,checked,PANEL0_SHA,CASE
from position_live18 import Candidate,OriginalCandidate
from calendar_live18 import CalendarCandidate,CalendarStage
from calendar_service_v2 import Calendar
import calendar_repair18 as fix
from observation_live18 import StudyStage,StudyCandidate
from observation_service18 import Response,sources
from series_paths18 import PERSIST,compressed
import winner_axis18 as axis
import torch
SUPPORT=PERSIST/'original/service'
HEAD=MODELS/'observed/service'
NOTE=REPORT/'observation_service.json'
REFERENCE='86062d3663d504845d520ad240e19003e3f287bebc6c0e57028a63f5b763f5d9'
def forecast(live):
 start=time.time()
 def progress(text):log('diagnostic',text,round(time.time()-start,2))
 ex=fixture();cfg=arguments();strings=ex['smiles'].tolist()
 assert sha(REPORT/'calendar_service.json')==fix.RECEIPT
 info=json.loads(NOTE.read_text())
 assert info['reference']==REFERENCE and info['code']==sources()and info['queries']==0
 old=Calendar(SUPPORT,receipt=fix.MANIFEST,fold=0,threads=THREADS)
 model=Response(HEAD,receipt=info['files']['service.json'],fold=0,threads=THREADS)
 progress('study support')
 if live:
  from frozen18 import predictor_init,replay
  index=checked(Path(os.environ['LAST'])/'checkpoint/fold0/panels.json',PANEL0_SHA)
  predictor=predictor_init();tests=replay(predictor)
  assert tests and all(v['identical_ids']and v['identical_dose']for v in tests)
  legacy=predictor._score(strings)
  predictor.with_refinement(index,DATA/'development.npz',DATA/'measured.npy',rerank=True)
  reviewed=predictor._score(strings)
  pathway=StudyCandidate(CalendarCandidate(OriginalCandidate(predictor,**cfg),old),model)
  rank=pathway.predict(strings,progress=progress)
  np.testing.assert_array_equal(legacy.ids,rank.legacy)
  np.testing.assert_array_equal(reviewed.ids,rank.review)
  np.testing.assert_array_equal(rank.packed,ex['packed'])
  probes=dict(upstream=tests,legacy=agreement(ex['legacy'],rank.legacy),review=agreement(ex['review'],rank.review))
  for key,j in [('singleton',np.array([0])),('reverse',np.arange(len(strings))[::-1])]:
   control=pathway.predict([strings[p]for p in j],progress=progress)
   probes[key]={name:agreement(rank.orders[name][j],control.orders[name])for name in axis.ROLES}
   probes[key]['native']=agreement(rank.original_slots[j],control.original_slots)
  probes['peak_device']=torch.cuda.max_memory_allocated()
 else:
  ctx,g,l,vote=controls(ex)
  predecessor=CalendarStage(Candidate(fold=0,device='cpu',**cfg),old)
  engine=StudyStage(predecessor,model)
  rank=engine.apply(strings,ctx,g,l,vote,progress=progress)
  probes=dict(upstream='original archived 72 and upstream feature packets')
  # Check the same molecular batch in different orders
  # down the new stage. The historical worker separately checks its replay.
  from types import SimpleNamespace
  for label,j in [('singleton',np.array([0])),('reversed',np.arange(len(strings))[::-1])]:
   fields={name:ctx.slate.field(name)[j]for name in model.native}
   slate=SimpleNamespace(ids=ctx.slate.ids[j],field=fields.__getitem__)
   independent=model.slate(slate)
   np.testing.assert_array_equal(rank.response.signal[j],independent.signal)
   probes[label]=True
 return ex,rank,probes,model.identity
def run(live):
 assert ON_CX3
 start=time.time();torch.set_num_threads(THREADS)
 ex,out,probes,identity=forecast(live)
 q=ex['rows'];assert len(q)==24
 original=compare(ex,out.baseline.baseline)
 checked(REPORT/'observed_replay.json',REFERENCE)
 x=read(checked(axis.OBSERVED,axis.OLD['observed']),*[axis.LEADERS['observed']+r for r in axis.ROLES])
 p=read(checked(axis.CALENDAR,axis.OLD['calendar']),*[axis.LEADERS['calendar']+r for r in axis.ROLES])
 tests={}
 for tag in axis.ROLES:
  truth=x[axis.LEADERS['observed']+tag][q];old=p[axis.LEADERS['calendar']+tag][q]
  tests[tag]=dict(previous=agreement(out.previous[tag],old),current=agreement(out.orders[tag],truth),
        shifted=int((out.orders[tag]!=out.previous[tag]).any(1).sum()))
 prior=REPORT/'calendar_cpu_v2.json'
 if not live and prior.is_file():
  path=OUT/'series/original/service_v2/calendar_cpu_v2.npz';certificate=json.loads(prior.read_text())
  assert sha(path)==certificate['files'][path.name]and certificate['service']==fix.MANIFEST
  ref=read(path,'q',*axis.ROLES)
  np.testing.assert_array_equal(q,ref['q'])
  for tag in axis.ROLES:np.testing.assert_array_equal(out.previous[tag],ref[tag])
  probes['calendar_identity']=sha(prior)
 exact=REPORT/'observation_verify.json'
 if not live and exact.is_file():
  path=OUT/'observed/service/validated.npz';confirm=json.loads(exact.read_text())
  assert sha(path)==confirm['files'][path.name]and confirm['package']==identity
  signal=read(path,'signal')['signal']
  np.testing.assert_array_equal(out.response.signal,signal[q])
  probes['new_signal']=sha(exact)
 name='observation_gpu'if live else'observation_cpu'
 file=compressed(OUT/'observed/service'/(name+'.npz'),q=q,signal=out.response.signal,admitted=out.admitted,
       prepared=out.before_review,reviewed=out.reviewed,**out.orders,**{'old_'+tag:v for tag,v in out.previous.items()})
 done(name,[file],queries=len(q),reference=REFERENCE,package=identity,service=sha(NOTE),calendar=fix.MANIFEST,case=CASE,
   comparisons=tests,geometry=original,probes=probes,nonzero=int((out.response.signal!=0).sum()),
   integration=sha(HERE/'observation_live18.py'),code=sha(Path(__file__)),seconds=time.time()-start,
   note='Software validation on 24 predefined development molecules, no biological outcomes. CPU starts from archived upstream native packets.'if not live else'Live molecular software validation on 24 predefined development molecules.')
 log('new control',tests)
 if live:
  for k in ('singleton','reverse'):
   for name in axis.ROLES:assert probes[k][name]['positions']==probes[k][name]['entries']
if __name__=='__main__':run('--live'in sys.argv)
