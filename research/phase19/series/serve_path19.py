"""Single-pass, multiple policy pre-review intervention for the original catalogue.

All six policies start at the same current upstream output. Earlier
responses and peer predictions are unnecessary. The caller must prepare
the signed base predictor once. A Joint consumer may use the packet and
aligned Independent orders only after the per-molecule pass is complete.
"""
from pathlib import Path
import copy,os,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/n)for n in ('independent','joint','integration')]
from ordered_service19 import StudyPolicy,load,SERVICE
import cx_live19 as bridge
import active_launch19 as act
from active_library19 import _Tap,packet
from library_router19 import merge
from signed_service19 import verify
class CombinedStep(bridge._Step):
 def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
  from recognition18 import Decision
  from live18 import solve
  from aigis.phase17.calibration import select
  from aigis.phase17 import competition
  from bench import validate
  # A single predictor and a single historical search. Re-run only decision stages.
  answer=super().apply(strings,ctx,graph,text,votes,include_control=True,progress=progress)
  prev=answer.predecessor
  state=answer.state
  data=state.detail
  verify(data['policy']=='average_ordering','Need the order-only path')
  eligible=state.eligible
  answer.orders['average_ordering']=answer.orders['molecule']
  memory=self.previous.previous.stage.memory
  operating=memory.apply(prev.baseline.baseline.memory,answer.reviewed)
  np.testing.assert_array_equal(operating['enter'],answer.orders['after_memory'])
  for key in ('balanced','screen'):
   alt=operating[key]
   order,_=self.compact.finish(ctx.batch.fp,ctx.slate.ids,state.priority,alt,eligible,held_fold=self.fold)
   validate(order,self.previous.eligible)
   np.testing.assert_array_equal(np.sort(order,1),np.sort(alt,1))
   order[~eligible]=answer.orders['molecule'][~eligible]
   np.testing.assert_array_equal(order[~eligible],prev.orders['enter'][~eligible])
   answer.orders['average_ordering_'+key]=order
  for name,shift in [('high',data['previous_delta']),('average_full',data['total'])]:
   a=state.entry+data['graph']+shift
   u=state.utility+shift
   decision=Decision(ctx.slate.ids,a,u,state.challenge,prev.response.signal,{})
   outcome=decision.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
   actions=memory.apply(prev.baseline.baseline.memory,outcome['reviewed'])
   for key in (['enter','screen']if name=='average_full'else ['enter']):
    alt=actions[key]
    order,_=self.compact.finish(ctx.batch.fp,ctx.slate.ids,u,alt,eligible,held_fold=self.fold)
    validate(order,self.previous.eligible)
    np.testing.assert_array_equal(np.sort(order,1),np.sort(alt,1))
    if key!='enter':order[~eligible]=answer.orders['molecule'][~eligible]
    np.testing.assert_array_equal(order[~eligible],prev.orders['enter'][~eligible])
    answer.orders[name if key=='enter'else name+'_'+key]=order
  return answer
def pair(stage,source,service,fold,threads):
 tap=_Tap(source)
 verify(np.array_equal(stage.eligible,service.model.codes[:-1]>=0),'receptor axis')
 verify(fold is None or stage.model.fold==stage.previous.stage.fold==fold,'group mismatch')
 return CombinedStep(stage,tap,StudyPolicy(service),fold,threads,None),tap
def unpack(z,tap,bits):
 pkt=packet(z,tap,bits)
 pkt.primary=z.orders['high']
 selections={k:z.orders[k]for k in ('high','average_ordering','average_full','average_full_screen','average_ordering_balanced','average_ordering_screen')}
 return pkt,selections
class Fresh:
 def __init__(self,base,service,threads=3):
  self.base=base;self.service=service;self.threads=threads
 def one(self,smiles,fold=None):
  inner=copy.copy(self.base)
  calibrator=inner.predictor._refinement.primary.calibrator
  inner.engine,tap=pair(inner.engine,calibrator,self.service,fold,self.threads)
  z=inner.predict(smiles,include_control=True)
  return unpack(z,tap,z.packed)
 def independent(self,strings,batch=16):
  verify(isinstance(strings,list)and strings and all(isinstance(x,str)and x.strip()for x in strings),'SMILES list')
  verify(1<=batch<=128,'batch size')
  outputs=[self.one(strings[i:i+batch])for i in range(0,len(strings),batch)]
  return merge([p for p,v in outputs]),{k:np.vstack([v[k]for p,v in outputs])for k in outputs[0][1]}
def activation(raw,fixture,service,threads):
 from aigis.phase17.slates import Slate
 q=fixture['rows'];strings=fixture['smiles'].tolist()
 ctx,graph,txt,votes=raw.controls(fixture)
 # The old fixture kept a named subset of the 204 columns. Verify the join
 # against every one before restoring the full, non-outcome feature tensor.
 net=Path(os.environ['BIO'])/'inputs/native_group6_fold0.npz'
 z=raw.read(raw.checked(net,act.HISTORY),'query','x','ids','names')
 loc=np.searchsorted(z['query'],q)
 np.testing.assert_array_equal(z['query'][loc],q)
 np.testing.assert_array_equal(z['ids'][loc],ctx.slate.ids)
 slate=Slate(ctx.slate.ids,tuple(z['names']),z['x'][:,loc].transpose(1,2,0))
 for k in z['names']:np.testing.assert_array_equal(slate.field(k),ctx.slate.field(k))
 ctx.slate=slate
 bank=Path(os.environ['BEN'])/'inputs/bank_later.npz'
 previous=raw.read(raw.checked(bank,act.LATER),'sim','fold')
 assert not previous['fold'][q].any()
 # Only the maximum of the four similarities is used, for the existing .50 test.
 ctx.batch.distance={'dist'+key:previous['sim'][q]for key in ('B','C','P23','W')}
 calendar,head=act.prior(raw)
 stage=raw.StudyStage(raw.CalendarStage(raw.Candidate(fold=0,device='cpu',**raw.arguments()),calendar),head)
 engine,tap=pair(stage,act.calibrated_heads(raw),service,0,threads)
 result=engine.apply(strings,ctx,graph,txt,votes,include_control=True)
 return unpack(result,tap,ctx.batch.fp)
def initialize(raw,service,threads,forest):
 # The upstream factory already calls the locked Phase XVII reference and checks it.
 live,axis=act.init(raw,StudyPolicy(service),forest,threads)
 return Fresh(live.base,service,threads),axis
