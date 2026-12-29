"""Apply the historical forecast inside the ordered and admission policies."""
from serve_path19 import *
from active_library19 import _Tap
from compact_service19 import centre
import torch
import serve_path19 as stable
def attach(service,clock):
 verify(clock.service is service,'Historical service mismatch')
 service.temporal=clock
 return service
class ChronologicalStep(CombinedStep):
 @torch.inference_mode()
 def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
  from recognition18 import Decision
  from live18 import solve
  from aigis.phase17.calibration import select
  from aigis.phase17 import competition
  from bench import validate
  answer=super().apply(strings,ctx,graph,text,votes,include_control=True,progress=progress)
  state=answer.state;details=state.detail;old=answer.predecessor
  service=self.compact.service
  native=ctx.slate.ids;eligible=state.eligible
  raw=service.temporal.forecast(ctx.batch.fp,native,ctx.slate.x.transpose(2,0,1),ctx.slate.names,self.fold)
  center=state.entry+details['graph']+(details['previous_delta']-details['additional'])
  shift=.4*centre(native,center,raw)
  shift[~eligible]=0.
  assert not shift[native<0].any()
  adjustment=details['previous_delta']+(details['study']+shift)
  new_priority=state.utility+adjustment
  memory=self.previous.previous.stage.memory
  for key,a in [('minor_impact_aligned',details['previous_delta']),('admit_true',details['previous_delta']+shift)]:
   decision=Decision(native,state.entry+details['graph']+a,new_priority,state.challenge,old.response.signal,{})
   outcome=decision.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
   actions=memory.apply(old.baseline.baseline.memory,outcome['reviewed'])
   for name in ('enter','balanced','screen'):
    entered=actions[name]
    order,_=self.compact.finish(ctx.batch.fp,native,new_priority,entered,eligible,held_fold=self.fold)
    validate(order,self.previous.eligible)
    np.testing.assert_array_equal(np.sort(entered,1),np.sort(order,1))
    order[~eligible]=old.orders['enter'][~eligible]
    answer.orders[key+(''if name=='enter'else '_'+name)]=order
  answer.time_scores=raw;answer.time_slates=native.copy()
  return answer
def pair(stage,source,service,fold,threads):
 verify(np.array_equal(stage.eligible,service.model.codes[:-1]>=0),'receptor axis')
 verify(fold is None or stage.model.fold==stage.previous.stage.fold==fold,'group mismatch')
 tap=_Tap(source)
 return ChronologicalStep(stage,tap,StudyPolicy(service),fold,threads,None),tap
def unpack(z,tap,bits):
 pkt,orders=stable.unpack(z,tap,bits)
 pkt.distant=z.state.detail["protected_chemistry"].copy()
 selected={k:v for k,v in z.orders.items()if k.startswith(('minor_impact_aligned','admit_true'))}
 assert len(selected)==6
 return pkt,{**orders,**selected}
class Temporal(stable.Fresh):
 def independent(self,strings,batch=16):
  verify(isinstance(strings,list)and strings and all(isinstance(x,str)and x.strip()for x in strings),'SMILES list')
  verify(1<=batch<=128,'batch size')
  pieces=[self.one(strings[i:i+batch])for i in range(0,len(strings),batch)]
  packet=merge([p for p,v in pieces])
  packet.distant=np.concatenate([p.distant for p,v in pieces])
  return packet,{k:np.vstack([v[k]for p,v in pieces])for k in pieces[0][1]}
 def one(self,smiles,fold=None):
  inner=copy.copy(self.base)
  calibrator=inner.predictor._refinement.primary.calibrator
  inner.engine,tap=pair(inner.engine,calibrator,self.service,fold,self.threads)
  z=inner.predict(smiles,include_control=True)
  return unpack(z,tap,z.packed)
def initialize(raw,service,threads,forest):
 live,axis=act.init(raw,StudyPolicy(service),forest,threads)
 return Temporal(live.base,service,threads),axis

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
 return unpack(result,tap,ctx.batch.fp),result.time_scores,result.time_slates
