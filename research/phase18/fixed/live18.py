"""Read-only live extension of the fitted supported Stage 4–5 predictor.

No archived development score rows or query outcomes appear in this module.
The unmodified primary and two-bank predictor supply each query's evidence.
"""
from __future__ import annotations
import copy,dataclasses,os,argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from live_inputs18 import Library,trained_models,make_batch,PANEL0_SHA,WEIGHTS_SHA,REFERENCE_SHA,sha
from policy18 import predict as decide,RETAINED
from aigis.phase17 import competition
from aigis.phase17.stacked import _review
from aigis.phase17.panel_review import _Columns,_restore
from aigis.phase17.calibration import select
from aigis.phase15.molecular import dose
L,R=np.triu_indices(10,1)
def solve(priority,signal,slots,weight):
 gaps=np.ascontiguousarray(priority[:,L]-priority[:,R]+4.5*signal*weight,'f')
 return np.take_along_axis(slots,dose.solve(gaps),axis=1)
class Capture:
 """Collect exactly the evidence produced within this predictor invocation."""
 def __init__(self,review):
  if review is None or review.rerank is not True:raise ValueError('enable both-bank independent review with reranking')
  self.review=review
 def predict(self,batch,graph,language,*,supply,dose_solver,source):
  review=self.review;primary=review.primary
  if primary.transfer.challenge.cost!=.46:raise ValueError('unexpected competition gate')
  first=_Columns(review.models.names,primary.transfer.challenge)
  slate,heads=primary._panel(batch,graph,language,supply=supply)
  entry,priority,utility=dataclasses.replace(primary.transfer,challenge=first).compute(
   slate,batch,graph,language,heads,source=source)
  original=_review(slate,entry,priority,dose_solver,utility,primary.transfer.challenge)
  second=review.secondary;alternate=_Columns(review.models.names)
  other,heads=second._panel(batch,graph,language,supply=supply)
  dataclasses.replace(second.transfer,challenge=alternate).compute(other,batch,graph,language,heads,source=source)
  evidence=review.models.score(ids=first.ids,full_ids=alternate.ids,adapted=first.fields,full=alternate.fields,
   packed=batch.fp,eligible=primary.history.eligible)
  revised=_restore(slate,evidence.independent(original.ids,rerank=True),original.before,entry,priority)
  self.result=SimpleNamespace(batch=batch,slate=slate,entry=entry,priority=priority,challenge=utility,
    original=original,reviewed=revised,evidence=evidence)
  return revised
class LiveExperiment:
 def __init__(self,predictor,folder,measured,broad):
  self.predictor=predictor
  self.folder=Path(folder)
  self.fold=int(json.loads(Path(predictor.manifest).read_text('utf8'))['excluded'])
  self.models=trained_models(self.folder,self.fold)
  self.reference=Library(self.folder,measured,broad_path=broad,search=True)
  self.eligible=predictor.model.history.eligible
  if predictor._refinement is None:raise ValueError('two-bank calibration is required')
 def predict(self,smiles,*,verify_fingerprints=None):
  if isinstance(smiles,str):smiles=[smiles]
  smiles=list(smiles)
  if not smiles or any(not isinstance(s,str)or not s.strip()for s in smiles):raise ValueError('nonempty molecule strings required')
  # Use a shallow call-local wrapper so the original predictor stays untouched.
  wrapper=copy.copy(self.predictor)
  collector=Capture(self.predictor._refinement);wrapper._refinement=collector
  rank=wrapper._score(smiles);ctx=collector.result
  if not np.array_equal(rank.ids,ctx.reviewed.ids):raise ValueError('unexpected review result')
  fp=ctx.batch.fp
  if verify_fingerprints is not None and not np.array_equal(fp,verify_fingerprints):
   raise ValueError('live packed views differ from the locked panel')
  ids,_,_=select(ctx.slate.ids,ctx.entry,ctx.priority)
  if not np.array_equal(ids,ctx.original.before):raise ValueError('upstream dose order')
  effects=dose.votes(self.predictor.root,fp,ids,variant='count')
  nearest=self.reference.search(fp,device=self.predictor.device)
  meta,x,src=self.reference.features(ctx.batch,ctx.slate,self.eligible,smiles,nearest)
  scored=make_batch(self.models,meta,x,src,ids,ctx.reviewed.ids,ctx.entry,ctx.priority,ctx.challenge,effects)
  out=decide(scored,evidence=ctx.evidence,select=select,solve=solve,exchange=competition.exchange,return_intermediate=True)
  if not np.array_equal(out['incumbent'],ctx.original.ids)or not np.array_equal(out['review'],ctx.reviewed.ids):
   raise ValueError('reference replay changed the primary or review output')
  for key,order in out.items():
   if order.shape!=(len(smiles),10)or not self.eligible[order].all():raise ValueError('invalid target axis for '+key)
   if np.any(np.diff(np.sort(order,1),axis=1)<=0):raise ValueError('duplicate target')
  return SimpleNamespace(orders=out,nominees=scored.nominees,source=scored.source,active=scored.roles['active'],
    measured=scored.roles['measured'],conditional=scored.roles['confirmed'],weak=scored.roles['weak'],
    ids=scored.ids,dose_ids=ids,entry=ctx.entry,priority=ctx.priority,observed_bits=fp)
def collect():
 from paths18 import I,O,F,W,SLOT,TH,stamp,read,save,load,write,done
 from frozen18 import predictor_init,replay
 import torch
 ap=argparse.ArgumentParser()
 ap.add_argument('--smoke',action='store_true')
 ap.add_argument('--take',type=int,default=16)
 ap.add_argument('--block',type=int,default=16)
 ap.add_argument('--offset',type=int,default=0)
 args=ap.parse_args()
 if not (0<args.block<=128 and 0<args.take<=45119 and args.offset>=0):raise ValueError('batch configuration')
 stamp('live stage',args,torch.__version__,np.__version__)
 torch.set_num_threads(TH)
 source=I/'evaluation'/'supported_late.npz'
 data=read(source,'five','smiles','panel','frozen','axis_sha256')
 if len(data['smiles'])!=45119 or not bool(data['frozen']):raise ValueError('locked supported development fixture')
 if str(data['panel'])!='supported_late':raise ValueError('unapproved development panel')
 start=args.offset+(SLOT-1)*args.take;stop=min(len(data['smiles']),start+args.take)
 if start>=stop:raise ValueError('empty request')
 perm=np.random.default_rng(181226).permutation(len(data['smiles']))
 requested=perm[start:stop]
 mode='smoke'if args.smoke else 'supported_late'
 out=O/'fixed'/'live'/mode
 item=F/'fixed'/'live'/f'{mode}_{start:05d}_{stop:05d}.json'
 reference=Path(os.environ['LAST'])/'checkpoint/fold0/panels.json'
 if sha(reference)!=PANEL0_SHA:raise ValueError('review index mismatch')
 resources=W/'phase17/input'
 setup=time.time()
 pred=predictor_init()
 first=requested[:args.block];probe=data['smiles'][first].tolist()
 checks=[]
 if args.smoke:
  checks=replay(pred)
  assert checks and all(v['identical_ids']and v['identical_dose']for v in checks)
  original=pred._score(probe)
  stamp('verified native predictor',len(checks))
 pred.with_refinement(reference,resources/'development.npz',resources/'measured.npy',rerank=True)
 if args.smoke:
  reviewed=pred._score(probe)
  stamp('official review',len(probe))
 engine=LiveExperiment(pred,I/'fixed',resources/'measured.npy',resources/'broad.npy')
 stamp('verified weights and donor banks',round(time.time()-setup,3))
 evidence={'selection':'default_rng(181226).permutation(45119)','rows':len(requested),'offset':start,'stop':stop,'reference':PANEL0_SHA,
  'source_sha':sha(source),'archive_sha':WEIGHTS_SHA,'donor_sha':REFERENCE_SHA,'fold':engine.fold,
  'retained':list(RETAINED),'previous_checks':checks,'setup_seconds':round(time.time()-setup,3)}
 paths=[];times=[]
 for index in range(0,len(requested),args.block):
  ix=requested[index:index+args.block]
  p=out/f'batch_{start+index:05d}_{start+index+len(ix):05d}.npz'
  if p.exists()and not args.smoke:
   cached=read(p,'rows','source_sha','archive_sha','donor_sha','reference','seconds','implementation')
   if (np.array_equal(cached['rows'],ix)and all(str(cached[k])==evidence[k]for k in ['source_sha','archive_sha','donor_sha','reference'])
       and str(cached['implementation'])==sha(Path(__file__))):
    paths.append(p);times.append(float(cached['seconds']));continue
  t0=time.time()
  x=engine.predict(data['smiles'][ix].tolist(),verify_fingerprints=data['five'][ix])
  seconds=round(time.time()-t0,4)
  if args.smoke and index==0:
   assert np.array_equal(original.ids,x.orders['incumbent'])and np.array_equal(original.before,x.dose_ids)
   assert np.array_equal(reviewed.ids,x.orders['review'])
   solo=engine.predict(probe[:1],verify_fingerprints=data['five'][first[:1]])
   translated=engine.predict(probe[::-1],verify_fingerprints=data['five'][first[::-1]])
   mono={k:bool(np.array_equal(solo.orders[k],v[:1]))for k,v in x.orders.items()}
   reverse={k:bool(np.array_equal(translated.orders[k][::-1],v))for k,v in x.orders.items()}
   evidence.update(frozen_exact=True,review_exact=True,singleton=mono,reversed_batch=reverse)
   stamp('query independence',mono,reverse)
   if not all(mono.values())or not all(reverse.values()):
    write(item,evidence)
    raise ValueError('batch-size or batch-order disagreement')
  save(p,rows=ix,**x.orders,nominees=x.nominees,source=x.source,active=x.active,conditional=x.conditional,
       weak=x.weak,measured=x.measured,dose_ids=x.dose_ids,entry=x.entry,priority=x.priority,native=x.ids,
       seconds=seconds,source_sha=evidence['source_sha'],archive_sha=WEIGHTS_SHA,donor_sha=REFERENCE_SHA,
       reference=PANEL0_SHA,implementation=sha(Path(__file__)),axis_sha256=data['axis_sha256'])
  paths.append(p);times.append(seconds)
  stamp('live delivered',index+len(ix),'of',len(requested),'block seconds',seconds,'peak GB',round(torch.cuda.max_memory_allocated()/2**30,3))
 evidence.update(throughput=len(requested)/sum(times),seconds=sum(times),communication='none',peak_gib=torch.cuda.max_memory_allocated()/2**30)
 write(item,evidence)
 done('fixed_live_'+mode+'_'+str(start),[*paths,item],**evidence)
if __name__=='__main__':collect()

