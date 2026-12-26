"""Original-benchmark experimental candidate with C/P23 historical ordering.

Create a CalendarCandidate around the matched position_live18.OriginalCandidate
and a calendar_service18.Calendar object for the same excluded fold. Keep
the original six stages and predictor intact. Neither this wrapper nor the
service loads evaluation orders, caches or outcomes.
"""
from types import SimpleNamespace
import copy
import numpy as np
from recognition18 import Decision,require,finite
from live18 import solve
from aigis.phase17.calibration import select
from aigis.phase17 import competition
from bench import validate
def complete(ctx,chemistry,spatial,learned,votes):
 ids=ctx.slate.ids
 for values in (chemistry,spatial,learned):finite(values,ids.shape,'ordered residual')
 decision=Decision(ids,ctx.entry+.31*chemistry,
    ctx.priority+.16*chemistry+.28*spatial+.28*learned,
    ctx.challenge+.12*chemistry,learned,{})
 return decision.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
class CalendarStage:
 """All three operating points share one call to each historical model."""
 def __init__(self,stage,model):
  require(stage.fold==model.fold,'historical exclusion')
  require(np.array_equal(stage.eligible,model.eligible),'historical catalogue')
  self.stage=stage;self.model=model;self.eligible=stage.eligible
 def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
  base=self.stage.apply(strings,ctx,graph,text,votes,include_control=True,progress=progress)
  history=self.model.slate(strings,ctx.batch.fp,ctx.slate)
  if progress is not None:progress('historical reporting and response calibration')
  prior=complete(ctx,base.chemical_signal,base.structural_signal,np.zeros_like(history.agreement),votes)
  np.testing.assert_array_equal(prior['reviewed'],base.orders['ordering'])
  current=complete(ctx,base.chemical_signal,base.structural_signal,history.agreement,votes)
  orders=self.stage.memory.apply(base.memory,current['reviewed'])
  before=self.stage.memory.apply(base.memory,prior['reviewed'])
  require(set(orders)==set(before)=={'enter','balanced','screen'},'operating points')
  for tag,v in orders.items():
   validate(v,self.eligible);np.testing.assert_array_equal(v[:,:5],current['reviewed'][:,:5])
  if progress is not None:progress('candidate ordering and donor memory')
  return SimpleNamespace(orders=orders,previous=before,pretraining=history,
       baseline=base if include_control else None,original_slots=ctx.slate.ids,
       admitted=current['admitted'],before_review=current['before_review'],reviewed=current['reviewed'])
class CalendarCandidate:
 def __init__(self,original,calendar):
  self.candidate=copy.copy(original)
  self.candidate.engine=CalendarStage(original.engine,calendar)
 def predict(self,smiles,*,include_control=True,progress=None):
  # The copied integration still calls the caller's unchanged predictor
  # and recomputes its complete donor evidence and query-local panel.
  return self.candidate.predict(smiles,include_control=include_control,progress=progress)

