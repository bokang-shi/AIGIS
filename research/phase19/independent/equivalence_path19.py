"""The historical-only graph step extends the immutable Temporal inference path."""
import os,copy
from pathlib import Path
import numpy as np
import torch
import clock_path19 as previous
from active_library19 import _Tap
from compact_service19 import centre
from skeleton_guard19 import options
from skeleton_runtime19 import check
from equivalence_runtime19 import Runtime, ARMS
import equivalence_guard19 as guard

MODES=(('graph','anonymous',True,False),('shape_order','anonymous',False,False),
       ('typed','typed',True,False),('omit','exclude_anonymous',True,False),
       ('far','anonymous',True,True))

def attach(service,home,signature,temp,threads):
    folder=Path(home)/'results/independent'
    check(getattr(service,'temporal',None)is not None,'Historical study model must be initialized')
    service.skeleton=Runtime(folder/'skeleton/service',folder/'summary/skeleton/service.json',
                               signature,service,temp,threads,
                               checkpoints=Path(home)/'workstation/independent/equivalence/conditional_v1',
                               coefficients=folder/'equivalence/fit',
                               receipt=folder/'summary/equivalence/fit')
    return service

class TopologyStep(previous.ChronologicalStep):
    @torch.inference_mode()
    def apply(self,strings,ctx,graph,text,votes,*,include_control=True,progress=None):
        from recognition18 import Decision
        from live18 import solve
        from aigis.phase17.calibration import select
        from aigis.phase17 import competition
        from bench import validate
        answer=super().apply(strings,ctx,graph,text,votes,include_control=True,progress=progress)
        state=answer.state;old=answer.predecessor;d=state.detail;svc=self.compact.service
        native=ctx.slate.ids;approved=state.eligible
        center=state.entry+d['graph']+(d['previous_delta']-d['additional'])
        temporal=.4*centre(native,center,answer.time_scores)
        temporal[~approved]=0.
        period=d['previous_delta']+temporal
        priority=d['previous_delta']+(d['study']+temporal)
        motion=svc.skeleton.forecast(strings,ctx.batch.fp,native,ctx.slate.x.transpose(2,0,1),
                                     ctx.slate.names,self.fold)
        changes={}
        for k,v in motion.items():
            delta=centre(native,center,v)
            delta[~approved]=0.
            check(not delta[native<0].any()and np.isfinite(delta).all(),'Failed calibration')
            changes[k]=delta
        memory=self.previous.previous.stage.memory
        # Compute both the original topological and the additional paired
        # forecasts with the same response memory and fixed first-ten width.
        full=MODES+tuple((a+'_candidate','neural_'+a,True,False)for a in ARMS)
        for mode,arm,admit,far in full:
            extra=.4*changes[arm]
            if far:extra=np.where(d['protected_chemistry'][:,None],extra,0.)
            if arm.startswith('neural_'):
                # Center each source independently using the original score basis.
                # Match the development intervention before memory placement.
                entry=(period+.4*changes['anonymous'])+extra
                high=state.utility+((priority+.4*changes['anonymous'])+extra)
            else:
                entry=period+extra if admit else period
                high=state.utility+(priority+extra)
            decision=Decision(native,state.entry+d['graph']+entry,high,state.challenge,old.response.signal,{})
            outcome=decision.finish(select=select,pairwise=votes,solve=solve,exchange=competition.exchange,evidence=ctx.evidence)
            assigned=memory.apply(old.baseline.baseline.memory,outcome['reviewed'])['enter']
            order,_=self.compact.finish(ctx.batch.fp,native,high,assigned,approved,held_fold=self.fold)
            validate(order,self.previous.eligible)
            np.testing.assert_array_equal(np.sort(assigned,1),np.sort(order,1))
            order[~approved]=old.orders['enter'][~approved]
            if far:
                omitted=~d['protected_chemistry']
                np.testing.assert_array_equal(order[omitted],answer.orders['admit_true'][omitted])
            check(mode not in answer.orders,'Output name collision')
            answer.orders[mode]=order
        answer.skeleton=changes
        answer.graph_inputs=(ctx.batch.fp,native,ctx.slate.x.transpose(2,0,1),ctx.slate.names,center,approved)
        return answer

def pair(stage,source,service,fold,threads):
    check(np.array_equal(stage.eligible,service.model.codes[:-1]>=0),'receptor axis')
    check(fold is None or stage.model.fold==stage.previous.stage.fold==fold,'group mismatch')
    tap=_Tap(source)
    return TopologyStep(stage,tap,previous.StudyPolicy(service),fold,threads,None),tap

def unpack(result,tap,packed):
    pkt,menus=previous.unpack(result,tap,packed)
    for label,_,__,___ in MODES:menus[label]=result.orders[label]
    choices=options(pkt,menus,menus['graph'])
    menus.update({'graph_'+k:v for k,v in choices.items()})
    for arm in ARMS:
        proposal=result.orders[arm+'_candidate']
        choices=guard.choices(pkt,menus,menus['graph'],proposal,pkt.distant)
        for key,v in choices.items():
            label=arm+'_'+key
            check(label not in menus,'Paired name conflict')
            np.testing.assert_array_equal(v[pkt.blocked],menus['graph'][pkt.blocked])
            if key.endswith(('_admitted','_native')):
                np.testing.assert_array_equal(v[:,:5],choices[key.split('_')[0]][:,:5])
            menus[label]=v
    pkt.skeleton=result.skeleton
    return pkt,menus

class HistoricalGraph(previous.Temporal):
    def one(self,smiles,fold=None):
        inner=copy.copy(self.base)
        calibrator=inner.predictor._refinement.primary.calibrator
        inner.engine,tap=pair(inner.engine,calibrator,self.service,fold,self.threads)
        z=inner.predict(smiles,include_control=True)
        return unpack(z,tap,z.packed)
    def independent(self,strings,batch=16):
        check(isinstance(strings,list)and strings and all(isinstance(x,str)and x.strip()for x in strings),'SMILES list')
        check(1<=batch<=128,'batch size')
        parts=[self.one(strings[i:i+batch])for i in range(0,len(strings),batch)]
        packet=previous.merge([p for p,v in parts])
        packet.distant=np.concatenate([p.distant for p,v in parts])
        packet.skeleton={k:np.vstack([p.skeleton[k]for p,v in parts])for k in parts[0][0].skeleton}
        return packet,{k:np.vstack([v[k]for p,v in parts])for k in parts[0][1]}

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
