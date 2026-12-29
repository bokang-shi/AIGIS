"""Compose registered support agreement and the neural reporting score on fresh molecules."""
from types import SimpleNamespace as NS
import numpy as np
import torch
import expert_live20
import expert_orders20 as rules
import wave_consensus20 as consensus
import admit20 as c
class Agreement(expert_live20.Expert):
    @torch.inference_mode()
    def predict(self,fp,clear,native,x,names,entry,utility,current,*,role='mean',mode='fused',
                batch=24,rule='probability_strict'):
        if rule not in ('probability_strict','positive_strict','gate_strict','fused_strict'):
            raise ValueError('Unrecognized reporting control')
        if not 1<=batch<=64:raise ValueError('batch')
        d=self.checked(fp,clear,native,x,names,current,role)
        if entry.shape!=native.shape or utility.shape!=native.shape:raise ValueError('Native score shapes')
        plan=rules.plans()[rule]
        out=current.copy()
        leader=current.copy()
        use=np.zeros(len(out),bool)
        for j in range(0,len(d.address),batch):
            sl=slice(j,j+batch)
            row=d.address[sl]
            z=self.g.offer(fp[row],clear[row],native=native[row],rank=True,batch=batch,role=role)
            assert z.use.all()
            c.eq(d.ids[sl],z.ids)
            leader[row]=consensus.apply(self.g,z,native[row],utility[row],current[row])
            values=self.forecasts(d.ids[sl],x[row],z.context,d.folds,mode)
            base=rules.base(native[row],utility[row],entry[row],leader[row])
            v=rules.gate(values)
            score=dict(probability=v.mark,positive=v.positive,gate=v.gate,fused=v.raw)
            out[row]=rules.generate(base,{'fused':v},score,plan)
            use[row]=True
        c.eq(out[~use],current[~use]);c.eq(out[:,:3],leader[:,:3])
        return NS(order=out,use=use,leader=leader)

