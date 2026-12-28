"""Historical W reporting operating points over the paired Independent Prediction service."""
import numpy as np
import torch,copy,os
from pathlib import Path
import equivalence_path19 as paired
from equivalence_path19 import check,previous,_Tap,centre
import widereg_guard19 as guard
from widereg_runtime19 import Runtime
from widereg_expected19 import SERVICE

PLANS={'registered':('paired','typed'),'neutral':('paired','anonymous'),
       'permuted':('paired','typed_null'),'alternative':('permuted','typed')}

def attach(service,home,signature,temp,threads):
    folder=Path(home)/'results/independent'
    check(getattr(service,'temporal',None)is not None,'Missing chronology')
    service.skeleton=Runtime(folder/'skeleton/service',folder/'summary/skeleton/service.json',
       signature,service,temp,threads,
       checkpoints=Path(home)/'workstation/independent/equivalence/conditional_v1',
       coefficients=folder/'equivalence/fit',receipt=folder/'summary/equivalence/fit',
       wide_model=folder/'widereg/service',wide_receipt=folder/'summary/widereg/service.json',
       signed=SERVICE)
    return service

class Step(paired.TopologyStep):
    @torch.inference_mode()
    def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
        from recognition18 import Decision
        from live18 import solve
        from aigis.phase17.calibration import select
        from aigis.phase17 import competition
        from bench import validate
        answer=super().apply(strings,ctx,graph,text,votes,include_control=True,progress=progress)
        state=answer.state;old=answer.predecessor;d=state.detail
        native=ctx.slate.ids;approved=state.eligible
        center=state.entry+d['graph']+(d['previous_delta']-d['additional'])
        temporal=.4*centre(native,center,answer.time_scores)
        temporal[~approved]=0.
        period=d['previous_delta']+temporal
        priority=d['previous_delta']+(d['study']+temporal)
        motion=answer.skeleton
        memory=self.previous.previous.stage.memory
        for label,(neural,exposure)in PLANS.items():
            filtered=np.where(d['protected_chemistry'][:,None],.4*motion['neural_'+neural],0.)
            entry=(period+.4*motion['anonymous'])+filtered
            rank=(priority+.4*motion['anonymous'])+filtered
            high=state.utility+(rank+.4*motion['w_'+exposure])
            decision=Decision(native,state.entry+d['graph']+entry,high,state.challenge,old.response.signal,{})
            outcome=decision.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,
                                    evidence=ctx.evidence)
            assigned=memory.apply(old.baseline.baseline.memory,outcome['reviewed'])['enter']
            order,_=self.compact.finish(ctx.batch.fp,native,high,assigned,approved,held_fold=self.fold)
            validate(order,self.previous.eligible)
            np.testing.assert_array_equal(np.sort(assigned,1),np.sort(order,1))
            order[~approved]=old.orders['enter'][~approved]
            key='wide_'+label
            check(key not in answer.orders,'Exposure name conflict')
            answer.orders[key]=order
        return answer

def pair(stage,source,service,fold,threads):
    check(np.array_equal(stage.eligible,service.model.codes[:-1]>=0),'Receptor axis')
    check(fold is None or stage.model.fold==stage.previous.stage.fold==fold,'Group mismatch')
    tap=_Tap(source)
    return Step(stage,tap,previous.StudyPolicy(service),fold,threads,None),tap

def unpack(result,tap,packed):
    packet,menus=paired.unpack(result,tap,packed)
    for label in PLANS:
        armed=guard.apply(packet,menus,menus['graph'],result.orders['wide_'+label])
        for name,order in armed.items():
            key=label+'_'+name
            check(key not in menus,'Unexpected exposure overlap')
            menus[key]=order
    return packet,menus

class HistoricalGraph(paired.HistoricalGraph):
    def one(self,smiles,fold=None):
        inner=copy.copy(self.base)
        calibrator=inner.predictor._refinement.primary.calibrator
        inner.engine,tap=pair(inner.engine,calibrator,self.service,fold,self.threads)
        z=inner.predict(smiles,include_control=True)
        return unpack(z,tap,z.packed)

def initialize(raw,service,threads,forest):
    live,axis=previous.initialize(raw,service,threads,forest)
    return HistoricalGraph(live.base,service,threads),axis


def activation(raw,fixture,service,threads):
 from aigis.phase17.slates import Slate
 q=fixture['rows'];strings=fixture['smiles'].tolist()
 ctx,graph,txt,votes=raw.controls(fixture)
 # The old fixture kept a named subset of the 204 columns. Verify the join
 # against every one before restoring the full, non-outcome feature tensor.
 net=Path(os.environ['BIO'])/'inputs/native_group6_fold0.npz'
 z=raw.read(raw.checked(net,previous.act.HISTORY),'query','x','ids','names')
 loc=np.searchsorted(z['query'],q)
 np.testing.assert_array_equal(z['query'][loc],q)
 np.testing.assert_array_equal(z['ids'][loc],ctx.slate.ids)
 slate=Slate(ctx.slate.ids,tuple(z['names']),z['x'][:,loc].transpose(1,2,0))
 for k in z['names']:np.testing.assert_array_equal(slate.field(k),ctx.slate.field(k))
 ctx.slate=slate
 bank=Path(os.environ['BEN'])/'inputs/bank_later.npz'
 original=raw.read(raw.checked(bank,previous.act.LATER),'sim','fold')
 assert not original['fold'][q].any()
 # Only the maximum of the four similarities is used, for the existing .50 test.
 ctx.batch.distance={'dist'+key:original['sim'][q]for key in ('B','C','P23','W')}
 calendar,head=previous.act.prior(raw)
 stage=raw.StudyStage(raw.CalendarStage(raw.Candidate(fold=0,device='cpu',**raw.arguments()),calendar),head)
 engine,tap=pair(stage,previous.act.calibrated_heads(raw),service,0,threads)
 result=engine.apply(strings,ctx,graph,txt,votes,include_control=True)
 return unpack(result,tap,ctx.batch.fp),result.graph_inputs
