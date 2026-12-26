"""Add the optional study correction to a prepared original CalendarCandidate.

Example
    from observation_service18 import Response
    from observation_live18 import StudyCandidate
    model = Response(path, receipt=expected, fold=0, threads=4)
    experiment = StudyCandidate(previous, model)
    result = experiment.predict(smiles)
    top = result.orders["balanced"]

The caller supplies raw molecules. The original prediction instance and
the historical wrapper are not changed. Experimental use only.
"""
from types import SimpleNamespace
import copy
import numpy as np
from recognition18 import require,Decision,finite
from live18 import solve
from aigis.phase17.calibration import select
from aigis.phase17 import competition
from bench import validate
def finish(ctx,chemistry,geometry,history,offset,votes):
 ids=ctx.slate.ids
 for x in (chemistry,geometry,history,offset):finite(x,ids.shape,'context or role signal')
 scores=Decision(ids,ctx.entry+.31*chemistry+.36*offset,
               ctx.priority+.16*chemistry+.28*geometry+.28*history+.26*offset,
               ctx.challenge+.12*chemistry+.14*offset,offset,{})
 return scores.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
class StudyStage:
 def __init__(self,calendar,model):
  require(calendar.stage.fold==model.fold,'historical and response exclusions')
  require(np.array_equal(calendar.eligible,model.eligible),'catalogue')
  require(calendar.model.native==model.native,'historical feature order')
  self.previous=calendar;self.model=model;self.eligible=model.eligible
 def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
  base=self.previous.apply(strings,ctx,graph,text,votes,include_control=True,progress=progress)
  response=self.model.slate(ctx.slate)
  if progress is not None:progress('study and receptor reporting support')
  legacy=base.baseline
  decision=finish(ctx,legacy.chemical_signal,legacy.structural_signal,base.pretraining.agreement,response.signal,votes)
  orders=self.previous.stage.memory.apply(legacy.memory,decision['reviewed'])
  require(set(orders)==set(base.orders)=={'enter','screen','balanced'},'operating points')
  for tag,out in orders.items():
   validate(out,self.eligible)
   np.testing.assert_array_equal(out[:,:5],decision['reviewed'][:,:5])
   if not response.signal.any():np.testing.assert_array_equal(out,base.orders[tag])
  if progress is not None:progress('resolved active and weak prior')
  return SimpleNamespace(orders=orders,admitted=decision['admitted'],before_review=decision['before_review'],
      reviewed=decision['reviewed'],previous=base.orders,baseline=base if include_control else None,
      original_slots=ctx.slate.ids,response=response,repeated=base.pretraining.identity_match)
class StudyCandidate:
 def __init__(self,calendar,model):
  self.candidate=copy.copy(calendar.candidate)
  self.candidate.engine=StudyStage(calendar.candidate.engine,model)
 def predict(self,smiles,*,include_control=True,progress=None):
  return self.candidate.predict(smiles,include_control=include_control,progress=progress)
