"""Matched original-axis Independent Prediction with three operating points.

This module uses raw strings and donor-only packages. It has no access to
evaluation scores, order archives or measured outcomes for a query.
"""
from __future__ import annotations
import copy,os,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from bench import sha,validate
from recognition18 import Chemistry,require
from recognition_live18 import start_search
from spatial_role18 import Geometry,corrected
from live_inputs18 import Library
from live18 import Capture,solve
from position_memory18 import Memory,ROLES
from aigis.phase17.calibration import select
from aigis.phase15.molecular import dose
from aigis.phase17 import competition
CHEMISTRY='633f6341a7e5ee5cb33bd80c613a2a9cb80a84a8f336c5d3137af6b205ab6a41'
class Candidate:
 """A private extension of the fitted retrospective 72-slot model.

 Geometry changes only the primary scores for existing candidates. The
 memory instance uses an explicitly excluded fold. It may add candidates
 afterwards using frozen rules. All variants run the official challenge
 and two-bank Independent Prediction review before this optional step.
 """
 def __init__(self,*,inputs,assets,resources,spatial,spatial_digest,memory,memory_digest,fold,device,threads=4):
  self.fold=fold;self.device=device
  folder=Path(inputs);history=Path(resources)
  chemical=folder/'recognition18.npz'
  self.chemistry=Chemistry(chemical,digest=CHEMISTRY,fold=fold,threads=threads)
  self.reference=start_search(chemical,CHEMISTRY,assets,device)
  self.structure=Geometry(spatial,digest=spatial_digest,fold=fold,threads=threads)
  self.library=Library(folder,history/'measured.npy',broad_path=history/'broad.npy',search=True)
  self.memory=Memory(folder,directory=memory,identity=memory_digest,weights=history/'views_6523.pt',
      library=self.library,fold=fold,threads=threads)
  require(self.chemistry.roster==self.reference.roster,'reference vectors')
  self.eligible=self.chemistry.eligible
  for x in (self.memory,self.structure):require(np.array_equal(x.eligible,self.eligible),'catalogue mismatch')
 def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
  def mark(step):
   if progress is not None:progress(step)
  n=len(strings)
  require(n==len(ctx.slate.ids)==len(text)==len(graph) and 0<n<=160,'query batch')
  require(np.array_equal(ctx.evidence.eligible,self.eligible),'frozen eligible targets')
  spatial=self.structure.slate(strings,ctx.slate)
  mark('conformer witnesses')
  roles=self.memory.score(strings,ctx.batch,ctx.slate,graph,text,device=self.device)
  mark('donor features')
  neighbours=self.reference(graph,text)
  chemistry=self.chemistry.slate(ctx.slate,neighbours,entry=ctx.entry,priority=ctx.priority,challenge=ctx.challenge)
  mark('chemical recognition')
  def finish(estimate):
   return estimate.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
  decision=corrected(chemistry,spatial)
  consensus=finish(decision)
  top=self.memory.apply(roles,consensus['reviewed'])
  top['consensus']=consensus['reviewed']
  if include_control:
   top['chemistry']=finish(chemistry)['reviewed']
   top['ordering']=finish(corrected(chemistry,spatial,order_only=True))['reviewed']
  for order in top.values():
   require(order.shape==(n,10),'unexpected target budget')
   validate(order,self.eligible)
  mark('dose, challenge, independent review and operating points')
  return SimpleNamespace(orders=top,original_slots=ctx.slate.ids,admitted=consensus['admitted'],
      before_review=consensus['before_review'],chemical_signal=chemistry.agreement,
      structural_signal=spatial.agreement,status=spatial.status,memory=roles)
class OriginalCandidate:
 """Read-only, query-local integration. A matched 72-slot predictor is required."""
 def __init__(self,predictor,**kwargs):
  require(predictor._refinement is not None,'enable the registered two-bank review')
  fold=int(json.loads(Path(predictor.manifest).read_text('utf8'))['excluded'])
  self.predictor=predictor
  self.engine=Candidate(fold=fold,device=predictor.device,**kwargs)
  require(np.array_equal(self.engine.eligible,predictor.model.history.eligible),'eligible axis')
 def predict(self,smiles,*,include_control=True,progress=None):
  strings=[smiles]if isinstance(smiles,str)else list(smiles)
  require(0<len(strings)<=160 and all(isinstance(s,str) and s.strip()for s in strings),'molecule list')
  view=copy.copy(self.predictor)
  class Local(Capture):
   def predict(self,batch,graph,language,*,supply,dose_solver,source):
    self.graph=graph;self.text=language
    return super().predict(batch,graph,language,supply=supply,dose_solver=dose_solver,source=source)
  capture=Local(self.predictor._refinement)
  view._refinement=capture;rank=view._score(strings);ctx=capture.result
  require(np.array_equal(rank.ids,ctx.reviewed.ids),'unexpected refinement')
  if progress is not None:progress('native and refined scores')
  def votes(ids):return dose.votes(view.root,ctx.batch.fp,ids,variant='count')
  result=self.engine.apply(strings,ctx,capture.graph,capture.text,votes,
    include_control=include_control,progress=progress)
  result.legacy=ctx.original.ids;result.review=ctx.reviewed.ids;result.packed=ctx.batch.fp
  return result
