"""Private, query-local full-chemistry Stage 4–5 experiment.

This model is fitted for the original 2,117-eligible retrospective benchmark.
No embargoed, expanded or publication-screened panels belong in this route.
"""
from pathlib import Path
import argparse,copy,hashlib,json,os,time
from types import SimpleNamespace
import numpy as np
import torch
from recognition18 import Chemistry,Search,Neighbours,VIEWS,require,sha
from recognition_search18 import Donors

def start_search(path,digest,assets,device):
 folder=Path(assets)/'phase11/2026-12-12/pursuit/molecules'
 return Donors(path,digest=digest,device=device,graph_file=folder/'CheMeleon/encoded/layer6.npy',
   text_file=folder/'MoLFormer/extension/layer11.npy',chunk_root=Path(assets)/'phase12_expansion_2026-12-16/represent/vectors')

class Recognition:
 def __init__(self,predictor,*,model,digest,assets,threads):
  require(predictor._refinement is not None,'enable the frozen two-bank Independent Prediction review')
  fold=int(json.loads(Path(predictor.manifest).read_text())['excluded'])
  self.model=Chemistry(model,digest=digest,fold=fold,threads=threads)
  require(np.array_equal(self.model.eligible,predictor.model.history.eligible),'incompatible frozen axis')
  self.donors=start_search(model,digest,assets,predictor.device)
  require(self.model.roster==self.donors.roster,'incompatible donors')
  self.frozen=predictor
 def predict(self,smiles):
  from live18 import Capture,solve
  from aigis.phase17 import competition
  from aigis.phase17.calibration import select
  from aigis.phase15.molecular import dose
  if isinstance(smiles,str):smiles=[smiles]
  smiles=list(smiles)
  require(smiles and all(isinstance(x,str)and x.strip()for x in smiles),'empty input')
  class Local(Capture):
   def predict(self,batch,graph,language,*,supply,dose_solver,source):
    self.graph=graph;self.language=language
    return super().predict(batch,graph,language,supply=supply,dose_solver=dose_solver,source=source)
  view=copy.copy(self.frozen)
  capture=Local(view._refinement);view._refinement=capture
  archived=view._score(smiles);ctx=capture.result
  require(np.array_equal(archived.ids,ctx.reviewed.ids),'upstream result mismatch')
  lookup=self.donors(capture.graph,capture.language)
  order=self.model.slate(ctx.slate,lookup,entry=ctx.entry,priority=ctx.priority,challenge=ctx.challenge)
  def fresh(ids):return dose.votes(view.root,ctx.batch.fp,ids,variant='count')
  result=order.finish(select=select,pairwise=fresh,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
  return SimpleNamespace(legacy=ctx.original.ids,review=archived.ids,packed=ctx.batch.fp,native=ctx.slate.ids,
    decision=order,lookup=lookup,**result)

def verify_live(args):
 from paths18 import I,O,F,W,SLOT,TH,stamp,read,save,load,write,done,SCOPE
 from frozen18 import predictor_init,replay
 from live_inputs18 import PANEL0_SHA
 assert SCOPE=='frozen'
 model=I/'fixed/recognition18.npz';sample=I/'fixed/recognition_cases.npz'
 assert sha(model)==args.model and sha(sample)==args.fixture
 # Only the strings and original query identifiers enter this invocation.
 info=read(sample,'smiles','rows','scope')
 assert str(info['scope'])=='original_cp_fold0_replay'and SLOT==1
 strings=info['smiles'].tolist();n=len(strings)
 stamp('verified original development smoke sample',n)
 assert n>=8 and n<=64
 index=Path(os.environ['LAST'])/'checkpoint/fold0/panels.json'
 assert sha(index)==PANEL0_SHA
 resources=W/'phase17/input'
 torch.set_num_threads(TH)
 initial=time.time();pred=predictor_init()
 old=replay(pred)
 assert old and all(item['identical_ids']and item['identical_dose']for item in old)
 primary=pred._score(strings)
 pred.with_refinement(index,resources/'development.npz',resources/'measured.npy',rerank=True)
 review=pred._score(strings)
 stamp('original and reviewed predictors complete',round(time.time()-initial,2))
 run=Recognition(pred,model=model,digest=args.model,assets=W/'resources',threads=TH)
 start=time.time()
 res=run.predict(strings);duration=time.time()-start
 np.testing.assert_array_equal(primary.ids,res.legacy)
 np.testing.assert_array_equal(review.ids,res.review)
 state=read(sample)
 np.testing.assert_array_equal(res.packed,state['packed'])
 stamp('fresh upstream parity passed',n,round(duration,2))
 consistency={}
 for kind,idx in [('singleton',np.array([0])),('reverse',np.arange(n)[::-1])]:
  check=run.predict([strings[i]for i in idx])
  for field in ('legacy','review','native','admitted','before_review','reviewed'):
   np.testing.assert_array_equal(getattr(check,field),getattr(res,field)[idx])
  consistency[kind]=dict(molecules=int(len(idx)),output_identity=True,
    targets_with_same_order={view:int(np.sum(np.all(check.lookup.banks[view].ids==res.lookup.banks[view].ids[idx],axis=1)))for view in VIEWS},
    agreement_max_abs=float(np.max(abs(check.decision.agreement-res.decision.agreement[idx]))))
  stamp('query-local parity',kind,consistency[kind])
 comparison={}
 for label,raw in [('legacy',res.legacy),('review',res.review),('native',res.native),('corrected',res.reviewed)]:
  m=raw==state[label]
  comparison[label]=dict(equal_rows=int(m.all(1).sum()),equal_positions=int(m.sum()),positions=int(m.size))
 # Historical encoders and current raw inference can differ numerically.
 # In every case compare against direct inference on the same input first.
 summary=dict(rows=n,panel='original_cp_fold0_replay',archive_comparison=comparison,
  donor_checksum=run.donors.roster,fold=run.model.fold,legacy_fixtures=old,
  live_legacy_equal=True,live_review_equal=True,query_consistency=consistency,
  changed_vs_live_review=int((res.reviewed!=res.review).any(1).sum()),seconds=duration,
  total_seconds=time.time()-initial,peak_cuda=int(torch.cuda.max_memory_allocated()),model=args.model,fixture=args.fixture,
  note='Selected development fixtures for software verification only. Absolute predictions compared separately with old archived pipelines.')
 file=O/'fixed/live/recognition_fold0.npz';report=F/'fixed/live/recognition_fold0.json'
 save(file,rows=info['rows'],native=res.native,legacy=res.legacy,review=res.review,
   admitted=res.admitted,before_review=res.before_review,corrected=res.reviewed,agreement=res.decision.agreement)
 write(report,summary)
 done('recognition_live',[file,report],roster=run.donors.roster,molecules=n,live_parity=True)
 stamp('recognition comparison',comparison)

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--model',required=True)
 ap.add_argument('--fixture',required=True)
 verify_live(ap.parse_args())

