"""Opt-in experimental Independent Prediction on the original human catalogue.

This module accepts the *outputs* of one native Independent session. It does
not select a legacy policy, construct a molecular graph, read evaluations or
use other requests as evidence. Call Session once and reuse it.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import admit20 as c
from wave_live20 import Gallery
from combine_live20 import Agreement
import wave_consensus20 as wave
import expert_orders20 as decisions

CHEMISTRY='ee24bdd56652e2d8ea2f79a7f4859572fc878153acc282be56a490945304d311'
REPORTS='285d118fa44606be65c07ee1d0af4d215e0f3e247267d64b4250bdbeec8f72ed'

class Session:
    """A private CPU implementation that always preserves explicit identity alerts."""
    def __init__(self,threads=1,*,gallery=None,weights=None):
        self.gallery=Gallery(CHEMISTRY,threads=threads)if gallery is None else gallery
        root=Path(weights)if weights is not None else c.XX/'workstation/admission/expert_A/trained'
        self.reports=Agreement(self.gallery,root,REPORTS)
        self.layout=decisions.plans()['probability_strict']
    @torch.inference_mode()
    def predict(self,packet,orders,*,role='mean',batch=24):
        """Compute reporting, consensus and the combined alternative.

        Use role='mean' for a new query and a numeric held role only for
        authorized engineering replay. Each returned array has ten master
        receptor addresses per row. The inputs are left unchanged.
        """
        entry,utility=packet.components['registered']
        return self.apply(fp=packet.fp,blocked=packet.blocked,native=packet.native,
                x=packet.x,names=packet.names,entry=entry,utility=utility,
                current=orders['registered_dominance'],role=role,batch=batch)
    @torch.inference_mode()
    def apply(self,*,fp,blocked,native,x,names,entry,utility,current,role='mean',batch=24):
        if not isinstance(batch,int)or not 1<=batch<=48:raise ValueError('batch must be in 1..48')
        if blocked.dtype!=np.bool_ or blocked.shape!=(len(fp),):
            raise ValueError('one Boolean alias alert for each query is required')
        if native.shape!=entry.shape or entry.shape!=utility.shape:raise ValueError('misaligned scores')
        d=self.reports.checked(fp,~blocked,native,x,names,current,role)
        ans=NS(initial=current.copy(),reporting=current.copy(),consensus=current.copy(),
               combined=current.copy(),use=np.zeros(len(current),bool))
        if not len(d.address):return ans
        with threadpool_limits(limits=1,user_api='blas'):
            for j in range(0,len(d.address),batch):
                sl=slice(j,j+batch);r=d.address[sl]
                ids=native[r];util=utility[r];initial=current[r];logit=entry[r]
                if not np.isfinite(logit[ids>=0]).all()or not np.isfinite(util[ids>=0]).all():
                    raise ValueError('invalid scores for an offered protein')
                z=self.gallery.offer(fp[r],~blocked[r],native=ids,rank=True,batch=batch,role=role)
                c.eq(z.positions,np.arange(len(r)));c.eq(z.ids,d.ids[sl])
                leader=wave.apply(self.gallery,z,ids,util,initial)
                pred=self.reports.forecasts(d.ids[sl],x[r],z.context,d.folds,'fused')
                gate=decisions.gate(pred)
                for old,dest in ((initial,ans.reporting),(leader,ans.combined)):
                    state=decisions.base(ids,util,logit,old)
                    placed=decisions.generate(state,dict(fused=gate),dict(probability=gate.mark),self.layout)
                    c.eq(placed[:,:3],old[:,:3])
                    dest[r]=placed
                ans.consensus[r]=leader;ans.use[r]=True
        for order in (ans.reporting,ans.consensus,ans.combined):
            c.eq(order[~ans.use],current[~ans.use])
            if np.any(np.diff(np.sort(order,axis=1),axis=1)==0):raise ValueError('duplicate target')
        return ans
